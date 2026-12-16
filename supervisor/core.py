"""Supervisor core: owned processes, the relaunch policy, and the token-guarded HTTP API.

Stdlib only: it runs on system Python 3.12 outside the app's venv, so a broken
venv or a bad dependency upgrade cannot take the supervisor down with the app.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import secrets
import shlex
import subprocess
import sys
import threading
import time
import tomllib
import urllib.request
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

DEFAULT_CONFIG = Path(__file__).with_name("supervisor.toml")
ACTIONS = ("start", "stop", "restart")
MAX_BODY_BYTES = 4096
RING_LINES = 200
LOG_ROTATE_BYTES = 5 * 1024 * 1024
RESTART_DELAY_SECONDS = 10.0
STOP_GRACE_SECONDS = 5.0
SETTLE_SECONDS = 2.0
SETTLE_TIMEOUT_SECONDS = 10.0
POLL_STEP_SECONDS = 0.5
_IS_WINDOWS = os.name == "nt"


@dataclass(frozen=True)
class ProcessSpec:
    name: str
    cmd: str
    cwd: Path
    autostart: bool = True
    health_url: str | None = None

    def argv(self) -> list[str]:
        """Split cmd into an argv (never a shell); a relative program path is taken from cwd."""
        argv = shlex.split(self.cmd)
        program = argv[0]
        # CreateProcess resolves a relative program against the supervisor's own
        # cwd, not the child's, so anchor it to the configured cwd ourselves.
        if not Path(program).is_absolute() and ("/" in program or "\\" in program):
            argv[0] = str(self.cwd / program)
        return argv


def load_config(path: Path) -> list[ProcessSpec]:
    """Parse supervisor.toml: one [process.<name>] table per owned process."""
    path = Path(path)
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    blocks = data.get("process")
    if not isinstance(blocks, dict) or not blocks:
        raise ValueError(f"{path}: no [process.<name>] blocks")
    specs: list[ProcessSpec] = []
    for name, block in blocks.items():
        if not isinstance(block, dict):
            raise ValueError(f"{path}: [process.{name}] must be a table")
        cmd = block.get("cmd")
        if not isinstance(cmd, str) or not cmd.strip():
            raise ValueError(f"{path}: [process.{name}] needs a non-empty cmd string")
        cwd_raw = block.get("cwd", ".")
        if not isinstance(cwd_raw, str):
            raise ValueError(f"{path}: [process.{name}] cwd must be a string")
        cwd = Path(cwd_raw)
        if not cwd.is_absolute():
            cwd = (path.parent / cwd).resolve()
        autostart = block.get("autostart", True)
        if not isinstance(autostart, bool):
            raise ValueError(f"{path}: [process.{name}] autostart must be true or false")
        health_url = block.get("health_url") or None
        if health_url is not None and not isinstance(health_url, str):
            raise ValueError(f"{path}: [process.{name}] health_url must be a string")
        specs.append(ProcessSpec(name, cmd, cwd, autostart, health_url))
    return specs


class _ServiceLog:
    """Appends to <cwd>/data/service.log, moved to service.log.1 past the size cap."""

    def __init__(self, path: Path, max_bytes: int) -> None:
        self.path = path
        self.max_bytes = max_bytes
        self._lock = threading.Lock()

    def write(self, line: str) -> None:
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                if self.path.exists() and self.path.stat().st_size > self.max_bytes:
                    os.replace(self.path, self.path.with_name(self.path.name + ".1"))
                with open(self.path, "a", encoding="utf-8", errors="replace") as fh:
                    fh.write(line + "\n")
            except OSError:
                pass  # a locked or full log must never take the supervisor down


class _KillOnCloseJob:
    """Windows job object that kills its members when the supervisor exits, however it exits.

    Without it a killed supervisor leaves the app orphaned on its port and the next
    supervisor's child crash-loops on the bind.
    """

    def __init__(self) -> None:
        self._handle = None
        if not _IS_WINDOWS:
            return
        try:
            import ctypes
            from ctypes import wintypes

            class _Basic(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class _Io(ctypes.Structure):
                _fields_ = [
                    (n, ctypes.c_uint64)
                    for n in ("Read", "Write", "Other", "ReadBytes", "WriteBytes", "OtherBytes")
                ]

            class _Extended(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _Basic),
                    ("IoInfo", _Io),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CreateJobObjectW.restype = wintypes.HANDLE
            kernel32.SetInformationJobObject.argtypes = [
                wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD
            ]
            kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            handle = kernel32.CreateJobObjectW(None, None)
            if not handle:
                return
            info = _Extended()
            info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if kernel32.SetInformationJobObject(handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
                self._kernel32 = kernel32
                self._handle = handle
        except Exception:
            self._handle = None

    def adopt(self, proc: subprocess.Popen) -> None:
        if self._handle is None:
            return
        try:
            self._kernel32.AssignProcessToJobObject(self._handle, int(proc._handle))  # type: ignore[attr-defined]
        except Exception:
            pass


_JOB: _KillOnCloseJob | None = None


def _job() -> _KillOnCloseJob:
    global _JOB
    if _JOB is None:
        _JOB = _KillOnCloseJob()
    return _JOB


class ManagedProcess:
    """One owned child: launch, output capture, exit bookkeeping, and the relaunch timer."""

    def __init__(
        self,
        spec: ProcessSpec,
        *,
        restart_delay: float = RESTART_DELAY_SECONDS,
        stop_grace: float = STOP_GRACE_SECONDS,
        ring_lines: int = RING_LINES,
        log_max_bytes: int = LOG_ROTATE_BYTES,
        echo: bool = True,
    ) -> None:
        self.spec = spec
        self.name = spec.name
        self.restart_delay = restart_delay
        self.stop_grace = stop_grace
        self.echo = echo
        self.action_lock = threading.Lock()  # held while an API action runs; a second one gets 409
        self._lock = threading.RLock()
        self._proc: subprocess.Popen | None = None
        self._ring: deque[str] = deque(maxlen=ring_lines)
        self._log = _ServiceLog(spec.cwd / "data" / "service.log", log_max_bytes)
        self.wanted = False
        self.since: float | None = None
        self.restarts = 0
        self.exit_code: int | None = None
        self._relaunch_at: float | None = None

    # --- state ---

    @property
    def running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def snapshot(self) -> dict[str, Any]:
        self.reap()
        with self._lock:
            proc = self._proc
            return {
                "name": self.name,
                "running": proc is not None and proc.poll() is None,
                "pid": proc.pid if proc is not None else None,
                "since": self.since,
                "restarts": self.restarts,
                "exit_code": self.exit_code,
            }

    def tail(self, n: int) -> list[str]:
        with self._lock:
            return list(self._ring)[-n:] if n > 0 else []

    def note(self, message: str) -> None:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{stamp}] supervisor: {message}"
        self._append(line)
        if self.echo:
            print(line, flush=True)

    def _append(self, line: str) -> None:
        with self._lock:
            self._ring.append(line)
        self._log.write(line)

    # --- lifecycle ---

    def start(self, *, counted: bool = False) -> None:
        """Launch the child if it isn't running; counted marks a relaunch for the restarts tally."""
        with self._lock:
            self.wanted = True
            self._relaunch_at = None
            if self._proc is not None and self._proc.poll() is None:
                return
            if counted:
                self.restarts += 1
            env = {k: v for k, v in os.environ.items() if k.upper() != "SUPERVISOR_TOKEN"}
            env["PYTHONUNBUFFERED"] = "1"
            env.setdefault("PYTHONIOENCODING", "utf-8")
            try:
                proc = subprocess.Popen(
                    self.spec.argv(),
                    cwd=str(self.spec.cwd),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if _IS_WINDOWS else 0,
                )
            except (OSError, ValueError) as exc:
                self._proc = None
                self.since = time.time()
                self._relaunch_at = time.monotonic() + self.restart_delay
                self.note(f"{self.name} failed to launch ({exc}), retrying in {self.restart_delay:g}s")
                return
            _job().adopt(proc)
            self._proc = proc
            self.since = time.time()
            self.exit_code = None
            self.note(f"started {self.name} (pid {proc.pid})")
        threading.Thread(target=self._pump, args=(proc,), name=f"pump-{self.name}", daemon=True).start()

    def _pump(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        try:
            for raw in iter(proc.stdout.readline, b""):
                self._append(raw.decode("utf-8", "replace").rstrip("\r\n"))
        except (OSError, ValueError):
            pass
        finally:
            try:
                proc.stdout.close()
            except OSError:
                pass

    def stop(self) -> None:
        """Stop and keep stopped: terminate, then kill after the grace period."""
        with self._lock:
            self.wanted = False
            self._relaunch_at = None
            proc = self._proc
        if proc is not None and proc.poll() is None:
            self.note(f"stopping {self.name} (pid {proc.pid})")
            if os.name == "nt":
                # TerminateProcess reaches only the direct child; the app's own
                # children (ffmpeg recorder, venv-stub grandchildren) would survive
                # and keep their camera RTSP sessions. Kill the whole tree.
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    capture_output=True,
                )
            else:
                proc.terminate()
            try:
                proc.wait(timeout=self.stop_grace)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
        self.reap()

    def reap(self) -> bool:
        """Record an exited child and, if it is still wanted, schedule its relaunch."""
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is None:
                return False
            self._proc = None
            self.exit_code = proc.returncode
            self.since = time.time()
            if self.wanted:
                self._relaunch_at = time.monotonic() + self.restart_delay
                self.note(
                    f"{self.name} exited (code {proc.returncode}), restarting in {self.restart_delay:g}s"
                )
            else:
                self.note(f"{self.name} stopped (code {proc.returncode})")
            return True

    def tick(self) -> None:
        """Supervision step: reap an exit, relaunch when the delay has passed."""
        self.reap()
        with self._lock:
            due = (
                self._proc is None
                and self.wanted
                and self._relaunch_at is not None
                and time.monotonic() >= self._relaunch_at
            )
            if due:
                self.start(counted=True)

    def healthy(self) -> bool:
        if not self.spec.health_url:
            return True
        try:
            with urllib.request.urlopen(self.spec.health_url, timeout=2.0) as resp:
                return 200 <= resp.status < 300
        except Exception:
            return False


class Supervisor:
    """Owns the configured processes and runs the supervision tick."""

    def __init__(
        self,
        specs: list[ProcessSpec],
        *,
        token: str,
        settle_seconds: float = SETTLE_SECONDS,
        settle_timeout: float = SETTLE_TIMEOUT_SECONDS,
        poll_step: float = POLL_STEP_SECONDS,
        tick_seconds: float = 0.5,
        **process_kwargs: Any,
    ) -> None:
        self.token = token
        self.settle_seconds = settle_seconds
        self.settle_timeout = settle_timeout
        self.poll_step = poll_step
        self.tick_seconds = tick_seconds
        self.processes: dict[str, ManagedProcess] = {
            spec.name: ManagedProcess(spec, **process_kwargs) for spec in specs
        }
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        for proc in self.processes.values():
            if proc.spec.autostart:
                proc.start()
        self._thread = threading.Thread(target=self._run, name="supervisor-tick", daemon=True)
        self._thread.start()

    def shutdown(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        for proc in self.processes.values():
            proc.stop()

    def _run(self) -> None:
        while not self._stop_event.wait(self.tick_seconds):
            for proc in self.processes.values():
                try:
                    proc.tick()
                except Exception as exc:  # keep supervising the others
                    proc.note(f"tick error: {type(exc).__name__}: {exc}")

    def status(self) -> dict[str, Any]:
        # The wire contract carries `since` as ISO 8601 UTC (what the Pi collector
        # and /os/ expect); snapshots keep the float epoch for internal math.
        out = []
        for p in self.processes.values():
            snap = p.snapshot()
            if snap["since"] is not None:
                snap["since"] = datetime.fromtimestamp(
                    snap["since"], tz=timezone.utc
                ).isoformat()
            out.append(snap)
        return {"processes": out}

    def control(self, proc: ManagedProcess, action: str) -> dict[str, Any]:
        """Run an action and report the settled state. Caller holds proc.action_lock."""
        if action == "stop":
            proc.stop()
        elif action == "restart":
            proc.stop()
            proc.start(counted=True)
        else:
            proc.start()
        state = self._settle(proc, want_running=action != "stop")
        return {"name": proc.name, "state": state, "log": proc.tail(10)}

    def _settle(self, proc: ManagedProcess, *, want_running: bool) -> str:
        """Poll until the process is up for settle_seconds (and healthy), or has stopped."""
        deadline = time.monotonic() + self.settle_timeout
        while True:
            if want_running:
                snap = proc.snapshot()
                if not snap["running"]:
                    return "failed"
                up_for = time.time() - (snap["since"] or time.time())
                if up_for >= self.settle_seconds and proc.healthy():
                    return "active"
            elif not proc.running:
                return "stopped"
            if time.monotonic() >= deadline:
                return "failed"
            time.sleep(self.poll_step)


_CORS_HEADERS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Authorization, Content-Type",
    "Access-Control-Allow-Private-Network": "true",
    "Access-Control-Max-Age": "600",
}


class _Handler(BaseHTTPRequestHandler):
    server: "SupervisorHTTPServer"

    def log_message(self, format: str, *args: Any) -> None:
        if self.server.quiet:
            return
        super().log_message(format, *args)

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        for key, value in _CORS_HEADERS.items():
            self.send_header(key, value)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code: int, payload: dict[str, Any]) -> None:
        self._send(code, json.dumps(payload).encode("utf-8"), "application/json")

    def _authorized(self) -> bool:
        token = self.server.supervisor.token
        if not token:
            self._json(503, {"error": "no token configured"})
            return False
        header = self.headers.get("Authorization", "")
        presented = header[7:].strip() if header[:7].lower() == "bearer " else ""
        if not presented or not secrets.compare_digest(presented.encode(), token.encode()):
            self._json(401, {"error": "unauthorized"})
            return False
        return True

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send(204, b"", "text/plain")

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path == "/":
            page = render_status_page(self.server.supervisor.status())
            self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/status":
            if self._authorized():
                self._json(200, self.server.supervisor.status())
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if urlsplit(self.path).path != "/control":
            self._json(404, {"error": "not found"})
            return
        if not self._authorized():
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0:
            self._json(400, {"error": "bad Content-Length"})
            return
        if length > MAX_BODY_BYTES:
            self.close_connection = True
            self._json(413, {"error": f"body over {MAX_BODY_BYTES} bytes"})
            return
        try:
            body = json.loads(self.rfile.read(length) or b"null")
        except (ValueError, UnicodeDecodeError):
            body = None
        if not isinstance(body, dict):
            self._json(400, {"error": "body must be a JSON object {name, action}"})
            return
        name = body.get("name")
        action = body.get("action")
        supervisor = self.server.supervisor
        if not isinstance(name, str) or name not in supervisor.processes:
            self._json(400, {"error": f"unknown process {name!r}"})
            return
        if action not in ACTIONS:
            self._json(400, {"error": f"action must be one of {', '.join(ACTIONS)}, got {action!r}"})
            return
        proc = supervisor.processes[name]
        if not proc.action_lock.acquire(blocking=False):
            self._json(409, {"error": f"an action on {name} is already running"})
            return
        try:
            result = supervisor.control(proc, action)
        finally:
            proc.action_lock.release()
        self._json(200, result)


class SupervisorHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], supervisor: Supervisor, *, quiet: bool = False) -> None:
        self.supervisor = supervisor
        self.quiet = quiet
        super().__init__(address, _Handler)


def _fmt_since(since_iso: str | None) -> str:
    if not since_iso:
        return "-"
    try:
        return datetime.fromisoformat(since_iso).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return "-"


def render_status_page(status: dict[str, Any]) -> str:
    """Read-only status page; its buttons need the token the user pastes (kept in localStorage)."""
    rows = []
    for p in status["processes"]:
        name = html.escape(p["name"])
        state = "running" if p["running"] else "stopped"
        rows.append(
            f'<tr><td>{name}</td><td class="{state}">{state}</td>'
            f"<td>{_fmt_since(p['since'])}</td><td>{p['restarts']}</td>"
            f'<td><button data-name="{name}" data-action="start">START</button> '
            f'<button data-name="{name}" data-action="stop">STOP</button> '
            f'<button data-name="{name}" data-action="restart">RESTART</button></td></tr>'
        )
    return _PAGE.replace("{rows}", "\n".join(rows))


_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Supervisor</title>
<style>
  body { font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 24px; }
  table { border-collapse: collapse; margin-bottom: 16px; }
  th, td { border-bottom: 1px solid #334155; padding: 6px 12px; text-align: left; }
  .running { color: #34d399; } .stopped { color: #f87171; }
  button { background: #1e293b; color: #e2e8f0; border: 1px solid #475569; border-radius: 6px; padding: 4px 10px; cursor: pointer; }
  input { background: #020617; color: #e2e8f0; border: 1px solid #475569; border-radius: 6px; padding: 4px 8px; }
  pre { background: #020617; border: 1px solid #334155; padding: 8px; white-space: pre-wrap; max-width: 960px; }
</style>
</head>
<body>
<h1>Supervisor</h1>
<table>
<tr><th>Process</th><th>State</th><th>Since</th><th>Restarts</th><th></th></tr>
{rows}
</table>
<p><input id="token" type="password" placeholder="Supervisor token" autocomplete="off">
<button id="saveToken">Save token</button> <span id="tokenNote"></span></p>
<pre id="out">Actions need the supervisor token (stored in this browser only).</pre>
<script>
  const KEY = "supervisorToken";
  const note = document.getElementById("tokenNote");
  const out = document.getElementById("out");
  function showNote() { note.textContent = localStorage.getItem(KEY) ? "token saved" : "no token saved"; }
  showNote();
  document.getElementById("saveToken").addEventListener("click", () => {
    const v = document.getElementById("token").value.trim();
    if (v) localStorage.setItem(KEY, v); else localStorage.removeItem(KEY);
    document.getElementById("token").value = "";
    showNote();
  });
  document.querySelectorAll("button[data-action]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const token = localStorage.getItem(KEY);
      if (!token) { out.textContent = "Save the supervisor token first."; return; }
      out.textContent = `${btn.dataset.action} ${btn.dataset.name}...`;
      try {
        const res = await fetch("/control", {
          method: "POST",
          headers: { "Authorization": `Bearer ${token}`, "Content-Type": "application/json" },
          body: JSON.stringify({ name: btn.dataset.name, action: btn.dataset.action }),
        });
        const data = await res.json();
        out.textContent = res.ok
          ? `${data.name}: ${data.state.toUpperCase()}\\n\\n${(data.log || []).join("\\n")}`
          : `HTTP ${res.status}: ${data.error || ""}`;
        if (res.ok) setTimeout(() => location.reload(), 3000);
      } catch (err) {
        out.textContent = `Request failed: ${err}`;
      }
    });
  });
</script>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="supervisor", description="Start, watch, and relaunch owned processes.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(os.environ.get("SUPERVISOR_CONFIG") or DEFAULT_CONFIG),
        help="Path to supervisor.toml",
    )
    args = parser.parse_args(argv)

    specs = load_config(args.config)
    token = os.environ.get("SUPERVISOR_TOKEN", "").strip()
    host = os.environ.get("SUPERVISOR_HOST", "127.0.0.1").strip() or "127.0.0.1"
    port = int(os.environ.get("SUPERVISOR_PORT", "8766"))

    supervisor = Supervisor(specs, token=token)
    # Bind before launching anything: a second supervisor must fail here, not spawn duplicates.
    httpd = SupervisorHTTPServer((host, port), supervisor)
    print(
        f"supervisor listening on http://{host}:{port} "
        f"({len(specs)} process(es); token {'set' if token else 'NOT set: authed endpoints answer 503'})",
        flush=True,
    )
    supervisor.start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        supervisor.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
