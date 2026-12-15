"""Supervisor tests: config parsing, token guard, control flow, relaunch policy, and logging.

Every server binds 127.0.0.1 on an ephemeral port; children are tiny sleeper scripts
running in temp dirs, so nothing here touches the real app, data/, or supervisor.toml.
"""

from __future__ import annotations

import datetime
import json
import shlex
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from supervisor.core import (
    ProcessSpec,
    Supervisor,
    SupervisorHTTPServer,
    load_config,
    render_status_page,
)

TOKEN = "unit-test-token"
PY = shlex.quote(Path(sys.executable).as_posix())
SLEEPER = f"{PY} -c \"import time; print('child up', flush=True); time.sleep(600)\""
CRASHER = f"{PY} -c \"raise SystemExit(3)\""


def _wait_until(predicate, timeout: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


class TestLoadConfig(unittest.TestCase):
    def test_parses_blocks_and_resolves_relative_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "supervisor.toml"
            cfg.write_text(
                '[process.app]\ncmd = "bin/app.exe --flag"\ncwd = ".."\nautostart = false\n'
                'health_url = "http://127.0.0.1:1/x"\n',
                encoding="utf-8",
            )
            (spec,) = load_config(cfg)
            self.assertEqual(spec.name, "app")
            self.assertEqual(spec.cwd, Path(tmp).resolve().parent)
            self.assertFalse(spec.autostart)
            self.assertEqual(spec.health_url, "http://127.0.0.1:1/x")
            argv = spec.argv()
            self.assertEqual(Path(argv[0]), spec.cwd / "bin" / "app.exe")
            self.assertEqual(argv[1:], ["--flag"])

    def test_rejects_bad_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "supervisor.toml"
            for body in (
                "",
                '[process.app]\ncwd = "."\n',
                '[process.app]\ncmd = "x"\nautostart = "yes"\n',
            ):
                cfg.write_text(body, encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_config(cfg)

    def test_shipped_config_owns_scribewatcher(self) -> None:
        shipped = Path(__file__).resolve().parent.parent / "supervisor" / "supervisor.toml"
        (spec,) = load_config(shipped)
        self.assertEqual(spec.name, "scribewatcher")
        self.assertTrue(spec.autostart)
        self.assertEqual(spec.cwd, shipped.parent.parent)
        self.assertEqual(spec.argv()[1:], ["-m", "scribewatcher"])
        self.assertEqual(spec.health_url, "http://127.0.0.1:8765/api/status")


class _SupervisorCase(unittest.TestCase):
    token = TOKEN
    specs_cmds = {"sleeper": SLEEPER}

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.cwd = Path(self._tmp.name)
        specs = [
            ProcessSpec(name, cmd, self.cwd, autostart=(name == "sleeper"))
            for name, cmd in self.specs_cmds.items()
        ]
        self.sup = Supervisor(
            specs,
            token=self.token,
            settle_seconds=0.3,
            settle_timeout=5.0,
            poll_step=0.1,
            tick_seconds=0.1,
            restart_delay=0.5,
            stop_grace=3.0,
            echo=False,
        )
        self.httpd = SupervisorHTTPServer(("127.0.0.1", 0), self.sup, quiet=True)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self._serve = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._serve.start()
        self.sup.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.sup.shutdown()
        self._tmp.cleanup()

    def request(self, method: str, path: str, body=None, token: str | None = TOKEN, raw: bytes | None = None):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        req = urllib.request.Request(self.base + path, data=data, method=method)
        if token is not None:
            req.add_header("Authorization", f"Bearer {token}")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                payload = resp.read()
                return resp.status, resp.headers, payload
        except urllib.error.HTTPError as err:
            return err.code, err.headers, err.read()

    def control(self, name: str, action: str, token: str | None = TOKEN):
        code, _, payload = self.request("POST", "/control", {"name": name, "action": action}, token=token)
        return code, json.loads(payload)

    def proc_status(self, name: str = "sleeper") -> dict:
        return next(p for p in self.sup.status()["processes"] if p["name"] == name)


class TestSupervisorAPI(_SupervisorCase):
    def test_status_requires_token(self) -> None:
        self.assertEqual(self.request("GET", "/status", token=None)[0], 401)
        self.assertEqual(self.request("GET", "/status", token="wrong")[0], 401)
        code, headers, payload = self.request("GET", "/status")
        self.assertEqual(code, 200)
        self.assertEqual(headers["Access-Control-Allow-Origin"], "*")
        (proc,) = json.loads(payload)["processes"]
        self.assertEqual(
            set(proc), {"name", "running", "pid", "since", "restarts", "exit_code"}
        )
        self.assertTrue(proc["running"])
        self.assertIsInstance(proc["pid"], int)
        # The wire contract: `since` is ISO 8601 (the Pi collector nulls non-strings).
        self.assertIsInstance(proc["since"], str)
        datetime.datetime.fromisoformat(proc["since"])

    def test_open_page_and_404_and_preflight(self) -> None:
        code, headers, payload = self.request("GET", "/", token=None)
        self.assertEqual(code, 200)
        self.assertIn("text/html", headers["Content-Type"])
        page = payload.decode()
        self.assertIn("sleeper", page)
        self.assertNotIn(TOKEN, page)
        self.assertEqual(self.request("GET", "/nope")[0], 404)
        self.assertEqual(self.request("POST", "/nope", {})[0], 404)
        code, headers, _ = self.request("OPTIONS", "/control", token=None)
        self.assertEqual(code, 204)
        self.assertIn("POST", headers["Access-Control-Allow-Methods"])
        self.assertIn("Authorization", headers["Access-Control-Allow-Headers"])

    def test_control_validation(self) -> None:
        code, body = self.control("ghost", "restart")
        self.assertEqual(code, 400)
        self.assertIn("ghost", body["error"])
        code, body = self.control("sleeper", "explode")
        self.assertEqual(code, 400)
        self.assertEqual(self.control("sleeper", "stop", token="wrong")[0], 401)
        self.assertEqual(self.control("sleeper", "stop", token=None)[0], 401)
        self.assertEqual(self.request("POST", "/control", raw=b"not json")[0], 400)
        big = json.dumps({"name": "sleeper", "action": "stop", "pad": "x" * 5000}).encode()
        self.assertEqual(self.request("POST", "/control", raw=big)[0], 413)
        self.assertTrue(self.proc_status()["running"], "rejected requests must not act")

    def test_second_action_while_one_runs_is_409(self) -> None:
        lock = self.sup.processes["sleeper"].action_lock
        lock.acquire()
        try:
            code, body = self.control("sleeper", "restart")
        finally:
            lock.release()
        self.assertEqual(code, 409)
        self.assertIn("sleeper", body["error"])

    def test_stop_start_restart_flow(self) -> None:
        self.assertTrue(_wait_until(lambda: "child up" in self.sup.processes["sleeper"].tail(200)))
        first_pid = self.proc_status()["pid"]

        code, body = self.control("sleeper", "stop")
        self.assertEqual(code, 200)
        self.assertEqual(body["name"], "sleeper")
        self.assertEqual(body["state"], "stopped")
        self.assertLessEqual(len(body["log"]), 10)
        self.assertFalse(self.proc_status()["running"])

        # Explicitly stopped: no relaunch even after the restart delay has passed.
        time.sleep(1.0)
        self.assertFalse(self.proc_status()["running"])

        code, body = self.control("sleeper", "start")
        self.assertEqual((code, body["state"]), (200, "active"))
        second_pid = self.proc_status()["pid"]
        self.assertNotEqual(first_pid, second_pid)
        self.assertEqual(self.proc_status()["restarts"], 0)

        code, body = self.control("sleeper", "restart")
        self.assertEqual((code, body["state"]), (200, "active"))
        status = self.proc_status()
        self.assertTrue(status["running"])
        self.assertNotEqual(status["pid"], second_pid)
        self.assertEqual(status["restarts"], 1)
        self.assertTrue(any("child up" in line for line in body["log"]))

        log_file = self.cwd / "data" / "service.log"
        self.assertTrue(log_file.is_file())
        self.assertIn("child up", log_file.read_text(encoding="utf-8"))

    def test_unexpected_exit_is_relaunched(self) -> None:
        mp = self.sup.processes["sleeper"]
        self.assertTrue(_wait_until(lambda: mp.running))
        old_pid = self.proc_status()["pid"]
        mp._proc.kill()  # simulate a crash
        self.assertTrue(
            _wait_until(lambda: self.proc_status()["running"] and self.proc_status()["pid"] != old_pid)
        )
        status = self.proc_status()
        self.assertEqual(status["restarts"], 1)
        self.assertTrue(any("restarting in" in line for line in mp.tail(200)))

    def test_status_page_renders_escaped(self) -> None:
        page = render_status_page(
            {"processes": [{"name": "<x>", "running": False, "since": None, "restarts": 2}]}
        )
        self.assertIn("&lt;x&gt;", page)
        self.assertNotIn("<x>", page)


class TestStartThatDies(_SupervisorCase):
    specs_cmds = {"sleeper": SLEEPER, "crasher": CRASHER}

    def test_start_reports_failed_and_exit_code(self) -> None:
        code, body = self.control("crasher", "start")
        self.assertEqual((code, body["state"]), (200, "failed"))
        self.assertEqual(self.proc_status("crasher")["exit_code"], 3)
        self.assertEqual(self.control("crasher", "stop")[1]["state"], "stopped")


class TestNoTokenConfigured(_SupervisorCase):
    token = ""

    def test_authed_endpoints_answer_503(self) -> None:
        code, _, payload = self.request("GET", "/status", token="anything")
        self.assertEqual(code, 503)
        self.assertEqual(json.loads(payload)["error"], "no token configured")
        code, body = self.control("sleeper", "stop", token="anything")
        self.assertEqual(code, 503)
        self.assertTrue(self.proc_status()["running"])
        self.assertEqual(self.request("GET", "/", token=None)[0], 200)


class TestServiceLogRotation(unittest.TestCase):
    def test_rotates_past_cap(self) -> None:
        from supervisor.core import _ServiceLog

        with tempfile.TemporaryDirectory() as tmp:
            log = _ServiceLog(Path(tmp) / "data" / "service.log", max_bytes=100)
            for i in range(20):
                log.write(f"line {i:02d} " + "x" * 10)
            self.assertTrue((Path(tmp) / "data" / "service.log.1").is_file())
            self.assertLessEqual((Path(tmp) / "data" / "service.log").stat().st_size, 100 + 25)


if __name__ == "__main__":
    unittest.main()
