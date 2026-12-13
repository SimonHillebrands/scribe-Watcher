"""On-demand RAM-only MJPEG live detector stream (live RTSP camera or recorded MP4 replay).

Only runs while a client is actively viewing the stream; stops and frees all resources
immediately on disconnect. Never writes frames to disk or inserts rows into SQLite.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import os
import threading
import time
from pathlib import Path
from typing import AsyncIterator

import cv2
import numpy as np

from scribewatcher.analyzers import FrameAnalyzer, build_analyzer
from scribewatcher.analyzers.cv import stamp_debug_hud
from scribewatcher.config import Settings, redact_url

logger = logging.getLogger("scribewatcher.live")


class _LatestFrameGrabber:
    """Drains RTSP packets with low-CPU cap.grab() and only decodes BGR when requested."""

    def __init__(self, source: str) -> None:
        self.source = source
        self._lock = threading.Lock()
        self._cap: cv2.VideoCapture | None = None
        self._has_frame = False
        self._seq = 0
        self._stop = threading.Event()
        self._error: str | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._loop,
            name="scribewatcher-rtsp-grabber",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def get_latest(self, last_seq: int) -> tuple[np.ndarray | None, int, str | None]:
        with self._lock:
            if not self._has_frame or self._seq == last_seq or self._cap is None:
                return None, self._seq, self._error
            ok, frame = self._cap.retrieve()
            if not ok or frame is None:
                return None, self._seq, self._error
            return frame, self._seq, self._error

    def _loop(self) -> None:
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay")
        cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            with self._lock:
                self._error = f"Could not open RTSP stream ({redact_url(self.source)})"
            cap.release()
            return

        with self._lock:
            self._cap = cap

        try:
            while not self._stop.is_set():
                with self._lock:
                    ok = cap.grab()
                    if ok:
                        self._has_frame = True
                        self._seq += 1
                        self._error = None
                if not ok:
                    time.sleep(0.03)
                else:
                    # Yield lock briefly so get_latest() can retrieve immediately without starving
                    time.sleep(0.005)
        finally:
            with self._lock:
                self._cap = None
                self._has_frame = False
            cap.release()


def _render_status_frame(message: str, width: int = 960, height: int = 540) -> bytes:
    """Create a dark informational JPEG frame (used while connecting or on stream errors)."""
    canvas = np.full((height, width, 3), (20, 17, 11), dtype=np.uint8)
    cv2.putText(
        canvas,
        "ScribeWatcher Live Detector",
        (36, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (248, 189, 56),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        message[:95],
        (36, 125),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (226, 232, 240),
        1,
        cv2.LINE_AA,
    )
    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return buf.tobytes() if ok else b""


def _stamp_live_badge(img: np.ndarray, fps: float, source_label: str) -> np.ndarray:
    h, w = img.shape[:2]
    tag = f"{source_label} | {fps:.1f} FPS"
    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    x1 = max(8, w - tw - 24)
    y1 = h - th - 22
    cv2.rectangle(img, (x1, y1), (w - 8, h - 8), (15, 23, 42), -1)
    cv2.putText(
        img,
        tag,
        (x1 + 8, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (110, 231, 183),
        1,
        cv2.LINE_AA,
    )
    return img


def _encode_mjpeg_part(jpeg_bytes: bytes) -> bytes:
    return (
        b"--frame\r\n"
        b"Content-Type: image/jpeg\r\n"
        + f"Content-Length: {len(jpeg_bytes)}\r\n\r\n".encode("ascii")
        + jpeg_bytes
        + b"\r\n"
    )


def _process_single_frame(
    analyzer: FrameAnalyzer,
    frame_bgr: np.ndarray,
    *,
    fps: float,
    source_label: str,
    max_infer_width: int = 1280,
    jpeg_quality: int = 80,
) -> bytes:
    # Resize 4MP frames to 1280px wide before live inference (~4x faster Pose/copy, crisp in fullscreen)
    work_frame = frame_bgr
    if max_infer_width > 0 and frame_bgr.shape[1] > max_infer_width:
        scale = max_infer_width / float(frame_bgr.shape[1])
        work_frame = cv2.resize(
            frame_bgr,
            (max_infer_width, int(round(frame_bgr.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )

    obs = analyzer.analyze(work_frame, None)
    base_img = obs.debug_frame if obs.debug_frame is not None else work_frame
    obs.debug_frame = None
    if base_img.shape[1] > 1280:
        scale = 1280.0 / float(base_img.shape[1])
        base_img = cv2.resize(
            base_img,
            (1280, int(round(base_img.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
    annotated = stamp_debug_hud(
        base_img,
        activity=obs.activity,
        confidence=obs.confidence,
        posture_score=obs.posture_score,
        slouch_angle=obs.slouch_angle,
        mouth_open_ratio=obs.mouth_open_ratio,
        phone_detected=obs.phone_detected,
        cup_detected=obs.cup_detected,
        drinking_detected=obs.drinking_detected,
        inference_ms=obs.inference_ms,
    )
    _stamp_live_badge(annotated, fps=fps, source_label=source_label)
    ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    del annotated
    return buf.tobytes() if ok else b""


async def live_mjpeg_generator(
    settings: Settings,
    *,
    stream: str = "main",
    clip_path: Path | None = None,
    max_fps: float = 6.0,
    max_frames: int | None = None,
    min_conf: float | None = None,
    all_classes: bool = True,
) -> AsyncIterator[bytes]:
    """Yield multipart MJPEG frames with live YOLO + MediaPipe bounding boxes & HUD."""
    live_settings = copy.deepcopy(settings)
    # Force full debug annotations in RAM (never saves files because poller isn't involved)
    live_settings.save_debug_snapshots = True
    if min_conf is not None:
        live_settings.debug_min_confidence = max(0.05, min(0.95, min_conf))
    if stream == "sub":
        live_settings.camera_rtsp_stream = "h264Preview_01_sub"
    elif stream == "main":
        live_settings.camera_rtsp_stream = "h264Preview_01_main"

    analyzer: FrameAnalyzer | None = None
    grabber: _LatestFrameGrabber | None = None
    clip_cap: cv2.VideoCapture | None = None

    def _build_live_analyzer() -> FrameAnalyzer:
        if live_settings.analyzer_mode in {"cv", "hybrid"}:
            from scribewatcher.analyzers.cv import CVAnalyzer

            return CVAnalyzer(live_settings, show_other_classes=all_classes)
        return build_analyzer(live_settings)

    try:
        yield _encode_mjpeg_part(_render_status_frame("Loading CV detector & connecting..."))
        analyzer = await asyncio.to_thread(_build_live_analyzer)

        # Mock mode (for tests or offline preview)
        if live_settings.analyzer_mode == "mock" and clip_path is None:
            sent = 0
            while max_frames is None or sent < max_frames:
                synthetic = np.full((360, 640, 3), (28, 24, 18), dtype=np.uint8)
                cv2.putText(
                    synthetic,
                    f"MOCK LIVE FRAME #{sent + 1}",
                    (170, 190),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    (110, 231, 183),
                    2,
                    cv2.LINE_AA,
                )
                jpg = await asyncio.to_thread(
                    _process_single_frame,
                    analyzer,
                    synthetic,
                    fps=max_fps,
                    source_label="MOCK",
                )
                yield _encode_mjpeg_part(jpg)
                sent += 1
                await asyncio.sleep(1.0 / max(1.0, max_fps))
            return

        # Mode A: Replay a recorded MP4 clip through the live detector
        if clip_path is not None:
            clip_cap = cv2.VideoCapture(str(clip_path))
            if not clip_cap.isOpened():
                yield _encode_mjpeg_part(_render_status_frame(f"Could not open clip: {clip_path.name}"))
                return

            native_fps = clip_cap.get(cv2.CAP_PROP_FPS) or 15.0
            if native_fps <= 0 or native_fps > 120:
                native_fps = 15.0
            # Sample clip roughly at target max_fps so playback stays near real-time
            stride = max(1, int(round(native_fps / max(1.0, max_fps))))
            frame_idx = 0
            sent = 0
            ema_fps = max_fps

            while max_frames is None or sent < max_frames:
                t0 = time.perf_counter()
                ok, frame = await asyncio.to_thread(clip_cap.read)
                if not ok or frame is None:
                    # Loop clip gently from start
                    clip_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    frame_idx = 0
                    await asyncio.sleep(0.25)
                    continue

                frame_idx += 1
                if (frame_idx - 1) % stride != 0:
                    continue

                jpg = await asyncio.to_thread(
                    _process_single_frame,
                    analyzer,
                    frame,
                    fps=ema_fps,
                    source_label=f"CLIP: {clip_path.name}",
                )
                del frame
                if jpg:
                    yield _encode_mjpeg_part(jpg)
                    sent += 1

                dt = max(1e-3, time.perf_counter() - t0)
                ema_fps = 0.7 * ema_fps + 0.3 * (1.0 / dt)
                sleep_for = max(0.0, (1.0 / max(1.0, max_fps)) - dt)
                if sleep_for > 0:
                    await asyncio.sleep(sleep_for)
            return

        # Mode B: Live RTSP camera stream (zero-lag latest frame)
        rtsp_url = live_settings.build_rtsp_url()
        grabber = _LatestFrameGrabber(rtsp_url)
        grabber.start()
        source_label = f"LIVE RTSP ({stream.upper()})"
        last_seq = -1
        ema_fps = 3.0
        sent = 0
        wait_started = time.monotonic()

        while max_frames is None or sent < max_frames:
            frame, seq, err = grabber.get_latest(last_seq)
            if err:
                yield _encode_mjpeg_part(_render_status_frame(err))
                await asyncio.sleep(1.0)
                continue
            if frame is None:
                if (time.monotonic() - wait_started) > 8.0 and sent == 0:
                    yield _encode_mjpeg_part(
                        _render_status_frame("Waiting for RTSP video frames... Check camera RTSP setting.")
                    )
                    wait_started = time.monotonic()
                await asyncio.sleep(0.05)
                continue

            last_seq = seq
            t0 = time.perf_counter()
            jpg = await asyncio.to_thread(
                _process_single_frame,
                analyzer,
                frame,
                fps=ema_fps,
                source_label=source_label,
            )
            del frame
            if jpg:
                yield _encode_mjpeg_part(jpg)
                sent += 1

            dt = max(1e-3, time.perf_counter() - t0)
            ema_fps = 0.7 * ema_fps + 0.3 * (1.0 / dt)
            sleep_for = max(0.0, (1.0 / max(1.0, max_fps)) - dt)
            if sleep_for > 0:
                await asyncio.sleep(sleep_for)

    except asyncio.CancelledError:
        logger.info("Live detector stream disconnected by client")
        raise
    except Exception as exc:
        logger.warning("Live detector stream error: %s", exc)
        try:
            yield _encode_mjpeg_part(_render_status_frame(f"Error: {exc}"))
        except Exception:
            pass
    finally:
        if grabber is not None:
            grabber.stop()
        if clip_cap is not None:
            clip_cap.release()
        if analyzer is not None:
            try:
                analyzer.close()
            except Exception:
                pass
