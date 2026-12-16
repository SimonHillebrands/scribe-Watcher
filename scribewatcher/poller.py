"""Background RAM-only polling loop with talking-streak smoothing and optional hybrid VLM."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from statistics import median
from typing import Any

import httpx

from scribewatcher.analyzers import FrameAnalyzer, ObservationResult, build_analyzer
from scribewatcher.analyzers.cv import classify_activity, stamp_debug_hud
from scribewatcher.analyzers.vlm import VLMAnalyzer
from scribewatcher.camera import SnapshotError, decode_jpeg_in_ram, fetch_snapshot_bytes
from scribewatcher.config import Settings, redact_url
from scribewatcher.db import Database, to_utc_iso, utc_now
from scribewatcher.recorder import prune_old_recordings, save_debug_snapshot
from scribewatcher.runtime import RuntimeSettings

logger = logging.getLogger("scribewatcher.poller")


class TrackerPoller:
    """Polls the camera into RAM, extracts metadata, stores only structured rows in SQLite."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        *,
        analyzer: FrameAnalyzer | None = None,
        vlm_analyzer: VLMAnalyzer | None = None,
        runtime: RuntimeSettings | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.runtime = runtime
        self._snapshots_since_prune = 0
        self._analyzer = analyzer
        self._vlm_analyzer = vlm_analyzer
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._http: httpx.Client | None = None
        self._rtsp_grabber: Any = None
        self._rtsp_seq: int = 0

        self._talking_window: deque[bool] = deque(maxlen=max(1, settings.talking_window_size))
        self._posture_window: deque[float] = deque(maxlen=3)
        self._prev_small_gray: Any = None  # 160x90 grayscale of the previous poll frame (RAM only)
        self._last_vlm_monotonic: float = 0.0
        self._prev_activity: str | None = None
        self._prev_cup_detected: bool = False

        self._status_lock = threading.Lock()
        self._status: dict[str, Any] = {
            "running": False,
            "mode": settings.analyzer_mode,
            "source": settings.source_name,
            "frame_source": settings.poll_source,
            "poll_interval_seconds": settings.poll_interval_seconds,
            "vlm_enabled": settings.vlm_enabled,
            "polls_completed": 0,
            "consecutive_errors": 0,
            "last_poll_ts": None,
            "last_error": None,
            "last_observation": None,
            "ram_only": settings.is_ram_only,
            "frames_saved_to_disk": 0,
        }

    def status(self) -> dict[str, Any]:
        with self._status_lock:
            return dict(self._status)

    def current_interval(self) -> float:
        """Effective poll interval: a panel override if set, else the configured value."""
        if self.runtime is not None:
            return float(self.runtime.get("poll_interval_seconds"))
        return self.settings.poll_interval_seconds

    def _apply_runtime(self) -> None:
        """Copy the effective runtime switches onto Settings, which the analyzer reads per frame."""
        if self.runtime is None:
            return
        self.settings.save_debug_snapshots = bool(self.runtime.get("tuning"))
        self.settings.poll_interval_seconds = self.current_interval()
        with self._status_lock:
            self._status["poll_interval_seconds"] = self.settings.poll_interval_seconds
            self._status["ram_only"] = self.settings.is_ram_only

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="scribewatcher-poller",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._cleanup()

    def _cleanup(self) -> None:
        with self._status_lock:
            self._status["running"] = False
        if self._http is not None:
            self._http.close()
            self._http = None
        if self._rtsp_grabber is not None:
            try:
                self._rtsp_grabber.stop()
            except Exception:
                pass
            self._rtsp_grabber = None
        if self._analyzer is not None:
            try:
                self._analyzer.close()
            except Exception:
                pass
        if self._vlm_analyzer is not None:
            try:
                self._vlm_analyzer.close()
            except Exception:
                pass

    def _ensure_initialized(self) -> None:
        if self._analyzer is None:
            self._analyzer = build_analyzer(self.settings)
        if (
            self.settings.analyzer_mode == "hybrid"
            and self.settings.vlm_enabled
            and self._vlm_analyzer is None
        ):
            self._vlm_analyzer = VLMAnalyzer(self.settings)
        if self._http is None and self.settings.analyzer_mode != "mock":
            self._http = httpx.Client(timeout=10.0, follow_redirects=False)

    def _prune_snapshots_periodically(self) -> None:
        """Enforce the snapshot caps every 50 saves.

        Tuning can be switched on from the panel in a process that started RAM-only,
        where no recorder (and so no pruner thread) exists.
        """
        self._snapshots_since_prune += 1
        if self._snapshots_since_prune < 50:
            return
        self._snapshots_since_prune = 0
        try:
            prune_old_recordings(
                self.settings.recording_dir,
                self.settings.recording_retention_days,
                max_gb=self.settings.recording_max_gb,
                max_snapshots=self.settings.snapshot_max_count,
            )
        except Exception as exc:
            logger.warning("Debug snapshot prune error: %s", exc)

    def _fetch_frame_rtsp(self) -> tuple[Any, bytes]:
        """Grab the newest frame from the RTSP sub-stream and JPEG-encode it in RAM.

        Used when POLL_SOURCE=rtsp (e.g. firmware whose Snap CGI hangs). A grabber that
        yields nothing within the wait is torn down so the next poll reconnects fresh.
        """
        import cv2

        from scribewatcher.live import _LatestFrameGrabber

        if self._rtsp_grabber is None:
            self._rtsp_grabber = _LatestFrameGrabber(self.settings.build_poll_rtsp_url())
            self._rtsp_grabber.start()
            self._rtsp_seq = 0

        frame = None
        err: str | None = None
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            frame, seq, err = self._rtsp_grabber.get_latest(self._rtsp_seq)
            if frame is not None:
                self._rtsp_seq = seq
                break
            if self._stop_event.wait(timeout=0.2):
                break
        if frame is None:
            self._rtsp_grabber.stop()
            self._rtsp_grabber = None
            raise SnapshotError(f"RTSP poll frame unavailable: {err or 'no new frame within 8s'}")

        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            raise SnapshotError("RTSP frame JPEG encode failed")
        return frame, buf.tobytes()

    def _compute_scene_delta(self, frame_bgr: Any) -> float | None:
        """Mean absolute pixel difference vs the previous poll frame, normalized to 0..1.

        Computed on a 160x90 grayscale thumbnail held in RAM; a scene change such as
        the laptop lid opening or closing spikes this while ordinary sitting stays low.
        Returns None on the first frame after startup.
        """
        import cv2
        import numpy as np

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA).astype(np.int16)
        prev = self._prev_small_gray
        self._prev_small_gray = small
        if prev is None:
            return None
        return round(float(np.abs(small - prev).mean()) / 255.0, 4)

    def poll_once(self) -> ObservationResult:
        """Execute one strict RAM-only poll cycle and persist structured metadata."""
        self._apply_runtime()
        self._ensure_initialized()
        assert self._analyzer is not None

        jpeg_bytes: bytes | None = None
        frame_bgr = None
        try:
            if self.settings.analyzer_mode != "mock":
                if self.settings.poll_source == "rtsp":
                    frame_bgr, jpeg_bytes = self._fetch_frame_rtsp()
                else:
                    url = self.settings.build_snapshot_url()
                    jpeg_bytes = fetch_snapshot_bytes(url, client=self._http, timeout=10.0)
                    if self.settings.analyzer_mode != "vlm":
                        frame_bgr = decode_jpeg_in_ram(jpeg_bytes)

            obs = self._analyzer.analyze(frame_bgr, jpeg_bytes)

            if frame_bgr is not None:
                obs.scene_delta = self._compute_scene_delta(frame_bgr)

            # 3-frame rolling median on posture_score to suppress single-frame Pose jitter.
            # The raw score stays in the stored row (the sink re-derives above raw data);
            # the smoothed value is used for activity classification and live status only.
            smoothed_posture = obs.posture_score
            if not obs.presence:
                self._posture_window.clear()
            elif obs.posture_score is not None:
                self._posture_window.append(float(obs.posture_score))
                smoothed_posture = round(float(median(self._posture_window)), 1)
                obs.meta["smoothed_posture_score"] = smoothed_posture

            # Apply rolling talking-streak smoothing for CV analyzer
            if obs.analyzer == "cv":
                self._talking_window.append(bool(obs.talking_proxy and obs.presence))
                talking_sustained = (
                    sum(1 for hit in self._talking_window if hit) >= self.settings.talking_min_hits
                )
                obs.activity = classify_activity(
                    presence=obs.presence,
                    phone_detected=obs.phone_detected,
                    talking_sustained=talking_sustained,
                    posture_score=smoothed_posture,
                    head_yaw=obs.head_yaw,
                    head_pitch=obs.head_pitch,
                )

            # Optional Hybrid VLM enrichment (runs on interval OR key CV transitions while present)
            now_mono = time.monotonic()
            since_vlm = now_mono - self._last_vlm_monotonic
            is_transition = (
                (self._prev_activity is not None and obs.activity != self._prev_activity)
                or obs.drinking_detected
                or (obs.cup_detected and not self._prev_cup_detected)
            )
            should_run_vlm = (
                self._vlm_analyzer is not None
                and obs.presence
                and (
                    since_vlm >= self.settings.vlm_interval_seconds
                    or (is_transition and since_vlm >= self.settings.vlm_min_cooldown_seconds)
                )
            )
            if should_run_vlm:
                assert self._vlm_analyzer is not None
                try:
                    hint = f"cv_activity={obs.activity}, phone={obs.phone_detected}, drink_near={obs.cup_detected}"
                    vlm_json, vlm_ms = self._vlm_analyzer.query_semantic_json(
                        frame_bgr,
                        jpeg_bytes,
                        prompt_hint=hint,
                    )
                    obs.vlm_data = vlm_json
                    obs.analyzer = "hybrid"
                    obs.meta["vlm_ms"] = vlm_ms
                    obs.meta["vlm_trigger"] = "transition" if (is_transition and since_vlm < self.settings.vlm_interval_seconds) else "interval"
                    drink_type = vlm_json.get("drink_type")
                    if drink_type and drink_type not in {"none", "unknown"}:
                        obs.meta["drink_type"] = drink_type
                    if vlm_json.get("drinking_now"):
                        obs.drinking_detected = True
                    self._last_vlm_monotonic = now_mono
                except Exception as exc:
                    logger.warning("Hybrid VLM enrichment skipped: %s", exc)
                    obs.meta["vlm_error"] = str(exc)

            self._prev_activity = obs.activity
            self._prev_cup_detected = obs.cup_detected

            # Optional tuning-phase annotated debug snapshot
            saved_snapshot_rel: str | None = None
            if self.settings.save_debug_snapshots and obs.debug_frame is not None:
                try:
                    stamped = stamp_debug_hud(
                        obs.debug_frame,
                        activity=obs.activity,
                        confidence=obs.confidence,
                        posture_score=smoothed_posture,
                        slouch_angle=obs.slouch_angle,
                        mouth_open_ratio=obs.mouth_open_ratio,
                        phone_detected=obs.phone_detected,
                        cup_detected=obs.cup_detected,
                        drinking_detected=obs.drinking_detected,
                        inference_ms=obs.inference_ms,
                    )
                    saved_snapshot_rel = save_debug_snapshot(
                        self.settings.recording_dir,
                        source=self.settings.source_name,
                        activity=obs.activity,
                        annotated_bgr=stamped,
                    )
                    obs.meta["debug_snapshot"] = saved_snapshot_rel
                    del stamped
                    self._prune_snapshots_periodically()
                except Exception as exc:
                    logger.warning("Failed to save debug snapshot: %s", exc)
                finally:
                    obs.debug_frame = None

        finally:
            # Explicitly drop frame buffers from memory immediately
            del frame_bgr
            del jpeg_bytes

        now_ts = to_utc_iso(utc_now())
        row_id = self.db.insert_observation(obs, source=self.settings.source_name, ts=now_ts)

        with self._status_lock:
            self._status["polls_completed"] += 1
            self._status["consecutive_errors"] = 0
            self._status["last_poll_ts"] = now_ts
            self._status["last_error"] = None
            if saved_snapshot_rel is not None:
                self._status["frames_saved_to_disk"] += 1
            self._status["last_observation"] = {
                "id": row_id,
                "ts": now_ts,
                "presence": obs.presence,
                "activity": obs.activity,
                "posture_score": obs.meta.get("smoothed_posture_score", obs.posture_score),
                "phone_detected": obs.phone_detected,
                "cup_detected": obs.cup_detected,
                "drinking_detected": obs.drinking_detected,
                "talking_proxy": obs.talking_proxy,
                "inference_ms": obs.inference_ms,
                "analyzer": obs.analyzer,
                "vlm": obs.vlm_data,
                "debug_snapshot": saved_snapshot_rel,
            }

        return obs

    def _run_loop(self) -> None:
        self._apply_runtime()
        with self._status_lock:
            self._status["running"] = True

        if self.settings.analyzer_mode != "mock":
            try:
                if self.settings.poll_source == "rtsp":
                    safe_url = redact_url(self.settings.build_poll_rtsp_url())
                else:
                    safe_url = redact_url(self.settings.build_snapshot_url())
                mode_note = "RAM-only" if self.settings.is_ram_only else "TUNING (debug snapshots/recording enabled)"
                logger.info(
                    "Poller started (mode=%s, interval=%.1fs, target=%s, %s)",
                    self.settings.analyzer_mode,
                    self.settings.poll_interval_seconds,
                    safe_url,
                    mode_note,
                )
            except ValueError as exc:
                logger.error("%s", exc)
        else:
            logger.info(
                "Poller started in MOCK mode (interval=%.1fs, RAM-only)",
                self.settings.poll_interval_seconds,
            )

        while not self._stop_event.is_set():
            cycle_start = time.monotonic()
            try:
                self.poll_once()
            except Exception as exc:
                err_msg = str(exc)
                logger.warning("Poll error: %s", err_msg)
                with self._status_lock:
                    self._status["consecutive_errors"] += 1
                    self._status["last_error"] = err_msg

            # Sleep in short steps, re-reading the interval, so a panel change
            # shortens or lengthens the wait already in progress.
            min_rest_until = time.monotonic() + 0.2
            while not self._stop_event.is_set():
                now = time.monotonic()
                wake_at = max(cycle_start + self.current_interval(), min_rest_until)
                if now >= wake_at:
                    break
                self._stop_event.wait(timeout=min(wake_at - now, 1.0))

        self._cleanup()
