"""Optional tuning-phase RTSP video recorder (ffmpeg stream-copy, no audio),
annotated debug snapshot saver, and rolling retention pruner.

When RECORDING_ENABLED=false and SAVE_DEBUG_SNAPSHOTS=false, nothing in this
module writes frames or video to disk.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from scribewatcher.config import Settings, redact_url
from scribewatcher.db import to_utc_iso, utc_now

logger = logging.getLogger("scribewatcher.recorder")


def save_debug_snapshot(
    recording_dir: Path,
    *,
    source: str,
    activity: str,
    annotated_bgr: np.ndarray,
    ts: datetime | None = None,
    jpeg_quality: int = 82,
) -> str:
    """Save an annotated debug JPEG under <recording_dir>/snapshots/YYYY-MM-DD/ and return rel path."""
    dt = ts.astimezone() if ts is not None else datetime.now().astimezone()
    day_dir = recording_dir / "snapshots" / dt.strftime("%Y-%m-%d")
    day_dir.mkdir(parents=True, exist_ok=True)
    safe_act = "".join(c if c.isalnum() or c in "-_" else "_" for c in activity.lower())
    safe_src = "".join(c if c.isalnum() or c in "-_" else "_" for c in source.lower())
    filename = f"{dt.strftime('%H-%M-%S')}_{safe_src}_{safe_act}.jpg"
    out_path = day_dir / filename
    ok = cv2.imwrite(str(out_path), annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        raise RuntimeError(f"Failed to write debug snapshot to {out_path}")
    return out_path.relative_to(recording_dir).as_posix()


def prune_old_recordings(
    recording_dir: Path,
    retention_days: float,
    *,
    max_gb: float = 0.0,
    max_snapshots: int = 0,
    now_epoch: float | None = None,
) -> dict[str, Any]:
    """Delete recordings older than retention_days, cap snapshot count, then enforce max_gb."""
    if not recording_dir.exists():
        return {"deleted_files": 0, "freed_mb": 0.0}

    now = now_epoch if now_epoch is not None else time.time()
    cutoff = now - (retention_days * 86400.0) if retention_days > 0 else None
    deleted_files = 0
    freed_bytes = 0
    remaining_snaps: list[tuple[float, int, Path]] = []
    remaining_vids: list[tuple[float, int, Path]] = []

    for sub, bucket in (("video", remaining_vids), ("snapshots", remaining_snaps)):
        root = recording_dir / sub
        if not root.exists():
            continue
        for path in list(root.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in {".mp4", ".mkv", ".jpg", ".jpeg"}:
                continue
            try:
                st = path.stat()
                if cutoff is not None and st.st_mtime < cutoff:
                    size = st.st_size
                    path.unlink()
                    deleted_files += 1
                    freed_bytes += size
                else:
                    bucket.append((st.st_mtime, st.st_size, path))
            except OSError as exc:
                logger.warning("Failed to prune %s: %s", path.name, exc)

    # Enforce rolling snapshot count cap (oldest snapshots first)
    if max_snapshots > 0 and len(remaining_snaps) > max_snapshots:
        remaining_snaps.sort(key=lambda item: item[0])
        overflow = len(remaining_snaps) - max_snapshots
        kept_snaps: list[tuple[float, int, Path]] = []
        for idx, item in enumerate(remaining_snaps):
            mtime, size, path = item
            if idx < overflow:
                try:
                    path.unlink()
                    deleted_files += 1
                    freed_bytes += size
                except OSError as exc:
                    logger.warning("Failed to count-prune %s: %s", path.name, exc)
                    kept_snaps.append(item)
            else:
                kept_snaps.append(item)
        remaining_snaps = kept_snaps

    # Enforce optional total storage cap (skip very recently written active file within last 30s)
    remaining = remaining_vids + remaining_snaps
    if max_gb > 0:
        max_bytes = int(max_gb * (1024 ** 3))
        total_bytes = sum(size for _, size, _ in remaining)
        if total_bytes > max_bytes:
            remaining.sort(key=lambda item: item[0])  # oldest first
            for mtime, size, path in remaining:
                if total_bytes <= max_bytes:
                    break
                if (now - mtime) < 30.0:
                    continue
                try:
                    path.unlink()
                    deleted_files += 1
                    freed_bytes += size
                    total_bytes -= size
                except OSError as exc:
                    logger.warning("Failed to cap-prune %s: %s", path.name, exc)

    # Clean up empty date folders under snapshots/
    for sub in ("video", "snapshots"):
        root = recording_dir / sub
        if not root.exists():
            continue
        for folder in sorted(root.rglob("*"), reverse=True):
            if folder.is_dir():
                try:
                    folder.rmdir()
                except OSError:
                    pass

    return {
        "deleted_files": deleted_files,
        "freed_mb": round(freed_bytes / (1024 * 1024), 2),
    }


_compress_encoder_cache: str | None = None


def _pick_hevc_encoder(ffmpeg_path: str) -> str:
    """Prefer the GPU encoder (hevc_amf on this box); fall back to libx265."""
    global _compress_encoder_cache
    if _compress_encoder_cache is None:
        try:
            out = subprocess.run(
                [ffmpeg_path, "-hide_banner", "-encoders"],
                capture_output=True, text=True, timeout=20,
            ).stdout
            _compress_encoder_cache = "hevc_amf" if "hevc_amf" in out else "libx265"
        except Exception:
            _compress_encoder_cache = "libx265"
    return _compress_encoder_cache


def _clip_width(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    finally:
        cap.release()


def compress_old_recordings(
    recording_dir: Path,
    *,
    after_hours: float,
    target_width: int,
    ffmpeg_path: str = "ffmpeg",
    max_files: int = 20,
    now_epoch: float | None = None,
    stop_event: threading.Event | None = None,
    transcode=None,
) -> dict[str, Any]:
    """Re-encode finished clips older than after_hours to target_width HEVC in place.

    The clip keeps its name and mtime (so retention pruning is unaffected); a clip
    whose width is already <= target_width is left alone, which also makes the pass
    idempotent. Output replaces the original only when the transcode succeeded and
    actually shrank the file.
    """
    result = {"compressed": 0, "freed_mb": 0.0, "failed": 0}
    video_dir = recording_dir / "video"
    if after_hours <= 0 or not video_dir.exists():
        return result

    now = now_epoch if now_epoch is not None else time.time()
    cutoff = now - after_hours * 3600.0
    candidates = []
    for path in video_dir.rglob("*.mp4"):
        try:
            st = path.stat()
        except OSError:
            continue
        if st.st_mtime < cutoff:
            candidates.append((st.st_mtime, st.st_size, path))
    candidates.sort()  # oldest first

    done = 0
    for mtime, size, path in candidates:
        if done >= max_files or (stop_event is not None and stop_event.is_set()):
            break
        try:
            if _clip_width(path) <= target_width:
                continue
            if transcode is not None:
                ok, new_size = transcode(path, target_width)
            else:
                ok, new_size = _transcode_clip(path, target_width, ffmpeg_path)
            if ok and new_size < size:
                try:
                    import os
                    os.utime(path, (mtime, mtime))
                except OSError:
                    pass
                result["compressed"] += 1
                result["freed_mb"] += (size - new_size) / (1024 * 1024)
            done += 1
        except Exception as exc:
            result["failed"] += 1
            done += 1
            logger.warning("Compression failed for %s: %s", path.name, exc)
    result["freed_mb"] = round(result["freed_mb"], 2)
    return result


def _transcode_clip(path: Path, target_width: int, ffmpeg_path: str) -> tuple[bool, int]:
    """Transcode one clip next to itself and atomically replace it. Returns (ok, new_size)."""
    import os

    encoder = _pick_hevc_encoder(ffmpeg_path)
    tmp = path.with_name(path.stem + ".compress_tmp.mp4")
    base = [
        ffmpeg_path, "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(path),
        "-vf", f"scale={target_width}:-2",
        "-an", "-sn",
        "-movflags", "+faststart",
    ]
    attempts = []
    if encoder == "hevc_amf":
        attempts.append(base + ["-c:v", "hevc_amf", "-rc", "cqp", "-qp_i", "26", "-qp_p", "28", str(tmp)])
    attempts.append(base + ["-c:v", "libx265", "-preset", "fast", "-crf", "28", "-tag:v", "hvc1", str(tmp)])
    for cmd in attempts:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if proc.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
                new_size = tmp.stat().st_size
                os.replace(tmp, path)
                return True, new_size
        except Exception:
            pass
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
    return False, 0


def purge_all_recordings(recording_dir: Path) -> dict[str, Any]:
    """Immediately delete all tuning video chunks and debug snapshots inside recording_dir."""
    deleted_files = 0
    freed_bytes = 0
    for sub in ("video", "snapshots"):
        root = recording_dir / sub
        if not root.exists():
            continue
        for path in list(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".mp4", ".mkv", ".jpg", ".jpeg"}:
                try:
                    size = path.stat().st_size
                    path.unlink()
                    deleted_files += 1
                    freed_bytes += size
                except OSError:
                    pass
        for folder in sorted(root.rglob("*"), reverse=True):
            if folder.is_dir():
                try:
                    folder.rmdir()
                except OSError:
                    pass
    return {
        "deleted_files": deleted_files,
        "freed_mb": round(freed_bytes / (1024 * 1024), 2),
    }


def list_recordings(
    recording_dir: Path,
    *,
    video_limit: int = 30,
    snapshot_limit: int = 40,
) -> dict[str, Any]:
    """List recent video chunks and annotated snapshots plus total storage used."""
    videos: list[dict[str, Any]] = []
    snapshots: list[dict[str, Any]] = []
    total_bytes = 0

    video_root = recording_dir / "video"
    now_epoch = time.time()
    total_video_count = 0
    if video_root.exists():
        all_vids = [p for p in video_root.rglob("*.mp4") if p.is_file()]
        total_video_count = len(all_vids)
        all_vids.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for p in all_vids:
            st = p.stat()
            total_bytes += st.st_size
            if len(videos) < video_limit:
                rel = p.relative_to(recording_dir).as_posix()
                videos.append(
                    {
                        "name": p.name,
                        "rel_path": rel,
                        "url": f"/media/{rel}",
                        "size_mb": round(st.st_size / (1024 * 1024), 2),
                        "mtime_ts": to_utc_iso(datetime.fromtimestamp(st.st_mtime, tz=timezone.utc)),
                        "active": (now_epoch - st.st_mtime) < 15.0,
                    }
                )

    snap_root = recording_dir / "snapshots"
    total_snap_count = 0
    if snap_root.exists():
        all_snaps = [p for p in snap_root.rglob("*.jpg") if p.is_file()]
        total_snap_count = len(all_snaps)
        all_snaps.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for p in all_snaps:
            st = p.stat()
            total_bytes += st.st_size
            if len(snapshots) < snapshot_limit:
                rel = p.relative_to(recording_dir).as_posix()
                snapshots.append(
                    {
                        "name": p.name,
                        "rel_path": rel,
                        "url": f"/media/{rel}",
                        "size_kb": round(st.st_size / 1024, 1),
                        "mtime_ts": to_utc_iso(datetime.fromtimestamp(st.st_mtime, tz=timezone.utc)),
                    }
                )

    return {
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "video_count": total_video_count,
        "snapshot_count": total_snap_count,
        "videos": videos,
        "snapshots": snapshots,
    }


class RTSPRecorder:
    """Supervises a zero-reencode, audio-free ffmpeg RTSP segment recorder + periodic pruner."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._prune_thread: threading.Thread | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {
            "recording_enabled": settings.recording_enabled,
            "save_debug_snapshots": settings.save_debug_snapshots,
            "running": False,
            "retention_days": settings.recording_retention_days,
            "max_gb": settings.recording_max_gb,
            "segment_seconds": settings.recording_segment_seconds,
            "restarts": 0,
            "last_error": None,
            "last_prune_ts": None,
            "pruned_files_total": 0,
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            st = dict(self._state)
        summary = list_recordings(self.settings.recording_dir, video_limit=0, snapshot_limit=0)
        st["total_mb"] = summary["total_mb"]
        return st

    def start(self) -> None:
        self._stop_event.clear()
        # Always run retention pruner if either recording or debug snapshots is active
        if self.settings.recording_enabled or self.settings.save_debug_snapshots:
            self._prune_thread = threading.Thread(
                target=self._prune_loop,
                name="scribewatcher-pruner",
                daemon=True,
            )
            self._prune_thread.start()

        if self.settings.recording_enabled and self.settings.analyzer_mode != "mock":
            self._thread = threading.Thread(
                target=self._ffmpeg_loop,
                name="scribewatcher-rtsp-recorder",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        self._stop_ffmpeg_gracefully()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        if self._prune_thread and self._prune_thread.is_alive():
            self._prune_thread.join(timeout=2.0)
        with self._lock:
            self._state["running"] = False

    def _stop_ffmpeg_gracefully(self) -> None:
        with self._lock:
            proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.write(b"q\n")
                proc.stdin.flush()
            proc.wait(timeout=4.0)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                proc.kill()

    def _prune_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                res = prune_old_recordings(
                    self.settings.recording_dir,
                    self.settings.recording_retention_days,
                    max_gb=self.settings.recording_max_gb,
                    max_snapshots=self.settings.snapshot_max_count,
                )
                with self._lock:
                    self._state["last_prune_ts"] = to_utc_iso(utc_now())
                    self._state["pruned_files_total"] += res["deleted_files"]
                if res["deleted_files"] > 0:
                    logger.info(
                        "Pruned %d tuning recording file(s) (freed %.2f MB, retention=%.1fd)",
                        res["deleted_files"],
                        res["freed_mb"],
                        self.settings.recording_retention_days,
                    )
            except Exception as exc:
                logger.warning("Recording retention prune error: %s", exc)
            try:
                if self.settings.recording_compress_after_hours > 0:
                    cres = compress_old_recordings(
                        self.settings.recording_dir,
                        after_hours=self.settings.recording_compress_after_hours,
                        target_width=self.settings.recording_compress_width,
                        ffmpeg_path=self.settings.ffmpeg_path,
                        stop_event=self._stop_event,
                    )
                    if cres["compressed"] or cres["failed"]:
                        with self._lock:
                            self._state["compressed_files_total"] = (
                                self._state.get("compressed_files_total", 0) + cres["compressed"]
                            )
                        logger.info(
                            "Compressed %d clip(s) to %dpx HEVC (freed %.1f MB, failed=%d)",
                            cres["compressed"],
                            self.settings.recording_compress_width,
                            cres["freed_mb"],
                            cres["failed"],
                        )
            except Exception as exc:
                logger.warning("Recording compression error: %s", exc)
            # Re-check every 15 minutes
            self._stop_event.wait(timeout=900.0)

    def _build_ffmpeg_cmd(self, rtsp_url: str, output_pattern: Path) -> list[str]:
        return [
            self.settings.ffmpeg_path,
            "-hide_banner",
            "-loglevel",
            "warning",
            "-rtsp_transport",
            "tcp",
            "-timeout",
            "10000000",  # 10s RTSP socket I/O timeout so dropped streams exit & restart
            "-i",
            rtsp_url,
            "-c:v",
            "copy",
            "-an",  # Strictly no audio recorded
            "-f",
            "segment",
            "-segment_time",
            str(self.settings.recording_segment_seconds),
            "-segment_format",
            "mp4",
            "-segment_format_options",
            "movflags=+frag_keyframe+empty_moov+default_base_moof",
            "-reset_timestamps",
            "1",
            "-strftime",
            "1",
            str(output_pattern),
        ]

    @staticmethod
    def _latest_video_watermark(video_dir: Path) -> tuple[float, int]:
        """Return (max_mtime, size_of_newest_file) for stall detection."""
        newest_mtime = 0.0
        newest_size = 0
        try:
            for p in video_dir.glob("*.mp4"):
                st = p.stat()
                if st.st_mtime >= newest_mtime:
                    newest_mtime = st.st_mtime
                    newest_size = st.st_size
        except OSError:
            pass
        return newest_mtime, newest_size

    def _ffmpeg_loop(self) -> None:
        ffmpeg_bin = shutil.which(self.settings.ffmpeg_path)
        if not ffmpeg_bin and not Path(self.settings.ffmpeg_path).exists():
            msg = f"ffmpeg not found at '{self.settings.ffmpeg_path}'"
            logger.error("RTSP recorder disabled: %s", msg)
            with self._lock:
                self._state["last_error"] = msg
            return

        video_dir = self.settings.recording_dir / "video"
        video_dir.mkdir(parents=True, exist_ok=True)
        safe_src = "".join(c if c.isalnum() or c in "-_" else "_" for c in self.settings.source_name.lower())
        output_pattern = video_dir / f"{safe_src}_%Y-%m-%d_%H-%M-%S.mp4"

        try:
            rtsp_url = self.settings.build_rtsp_url()
        except ValueError as exc:
            with self._lock:
                self._state["last_error"] = str(exc)
            logger.error("RTSP recorder error: %s", exc)
            return

        logger.info(
            "RTSP tuning recorder started (target=%s, segment=%ds, retention=%.1fd, audio=disabled)",
            redact_url(rtsp_url),
            self.settings.recording_segment_seconds,
            self.settings.recording_retention_days,
        )

        stall_timeout_sec = 30.0

        while not self._stop_event.is_set():
            cmd = self._build_ffmpeg_cmd(rtsp_url, output_pattern)
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
            except OSError as exc:
                msg = f"Failed to launch ffmpeg: {exc}"
                logger.error("%s", msg)
                with self._lock:
                    self._state["running"] = False
                    self._state["last_error"] = msg
                self._stop_event.wait(timeout=10.0)
                continue

            stderr_tail: deque[str] = deque(maxlen=20)

            def _drain_stderr(pipe: Any) -> None:
                try:
                    for raw_line in iter(pipe.readline, b""):
                        line = redact_url(raw_line.decode("utf-8", errors="replace").strip())
                        if line:
                            stderr_tail.append(line)
                except Exception:
                    pass
                finally:
                    try:
                        pipe.close()
                    except Exception:
                        pass

            drain_thread = threading.Thread(
                target=_drain_stderr,
                args=(proc.stderr,),
                name="scribewatcher-ffmpeg-stderr",
                daemon=True,
            )
            drain_thread.start()

            with self._lock:
                self._proc = proc
                self._state["running"] = True
                self._state["last_error"] = None

            last_mark = self._latest_video_watermark(video_dir)
            last_progress_mono = time.monotonic()
            stalled = False

            while not self._stop_event.is_set():
                if proc.poll() is not None:
                    break
                self._stop_event.wait(timeout=3.0)
                if self._stop_event.is_set() or proc.poll() is not None:
                    break
                cur_mark = self._latest_video_watermark(video_dir)
                if cur_mark != last_mark:
                    last_mark = cur_mark
                    last_progress_mono = time.monotonic()
                elif (time.monotonic() - last_progress_mono) >= stall_timeout_sec:
                    stalled = True
                    logger.warning(
                        "ffmpeg RTSP recorder stalled for %.0fs with no chunk progress; restarting...",
                        stall_timeout_sec,
                    )
                    self._stop_ffmpeg_gracefully()
                    break

            drain_thread.join(timeout=2.0)

            with self._lock:
                self._proc = None
                self._state["running"] = False

            if self._stop_event.is_set():
                break

            if stalled:
                tail = f"stalled >{int(stall_timeout_sec)}s (auto-restarted)"
            else:
                tail = stderr_tail[-1] if stderr_tail else f"exit code {proc.returncode}"
                logger.warning("ffmpeg RTSP recorder exited (%s); restarting in 5s...", tail)
            with self._lock:
                self._state["restarts"] += 1
                self._state["last_error"] = tail
            self._stop_event.wait(timeout=5.0)
