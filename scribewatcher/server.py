"""Starlette ASGI server providing /event (NFC webhook), analytics API, and timeline dashboard."""

from __future__ import annotations

import asyncio
import copy
import csv
import io
import json
import secrets
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from starlette.routing import Route

from scribewatcher.analyzers.vlm import VLMAnalyzer
from scribewatcher.camera import fetch_snapshot_bytes
from scribewatcher.config import Settings
from scribewatcher.db import Database, local_day_bounds_utc, utc_now
from scribewatcher.live import live_mjpeg_generator
from scribewatcher.poller import TrackerPoller
from scribewatcher.recorder import RTSPRecorder, list_recordings, purge_all_recordings
from scribewatcher.runtime import RuntimeSettings, SettingError
from scribewatcher.sink import SinkPusher

_STATIC_DIR = Path(__file__).parent / "static"
_SETTINGS_MAX_BODY_BYTES = 4096


def _default_local_date(tz_offset_minutes: int) -> str:
    local_now = utc_now() + timedelta(minutes=tz_offset_minutes)
    return local_now.strftime("%Y-%m-%d")


def _parse_tz_offset(raw: str | None) -> int:
    if not raw:
        return 0
    try:
        val = int(raw)
        return max(-720, min(840, val))
    except ValueError:
        return 0


def _validate_date(date_str: str) -> str:
    datetime.strptime(date_str, "%Y-%m-%d")
    return date_str


def _check_api_token(request: Request, settings: Settings) -> JSONResponse | None:
    if not settings.api_token:
        return None
    header_key = request.headers.get("x-api-key", "").strip()
    auth = request.headers.get("authorization", "").strip()
    bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    query_token = request.query_params.get("token", "").strip()
    for candidate in (header_key, bearer, query_token):
        if candidate and secrets.compare_digest(candidate, settings.api_token):
            return None
    return JSONResponse({"error": "Unauthorized"}, status_code=401)


def _require_bearer(request: Request, settings: Settings) -> JSONResponse | None:
    """Strict guard for settings writes: Bearer API_TOKEN only, and never open when unset."""
    if not settings.api_token:
        return JSONResponse({"error": "no token configured"}, status_code=503)
    auth = request.headers.get("authorization", "").strip()
    bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    if bearer and secrets.compare_digest(bearer.encode(), settings.api_token.encode()):
        return None
    return JSONResponse({"error": "Unauthorized"}, status_code=401)


def _infer_category(name: str, explicit: str | None) -> str:
    if explicit and explicit.strip():
        return explicit.strip().lower()
    lower = name.lower()
    if any(k in lower for k in ("melatonin", "creatine", "vitamin", "magnesium", "omega")):
        return "supplement"
    return "med"


def create_app(
    settings: Settings,
    db: Database,
    *,
    poller: TrackerPoller | None = None,
    recorder: RTSPRecorder | None = None,
    sink_pusher: SinkPusher | None = None,
    runtime: RuntimeSettings | None = None,
    auto_start_poller: bool = False,
) -> Starlette:
    """Create the ASGI app wired to the shared SQLite DB, optional poller, and optional recorder.

    Pass the same RuntimeSettings the poller and sink pusher read, so panel writes reach them.
    """
    if runtime is None:
        runtime = RuntimeSettings(settings, settings.settings_overrides_path)

    @asynccontextmanager
    async def lifespan(_app: Starlette):
        if recorder is not None and auto_start_poller:
            recorder.start()
        if poller is not None and auto_start_poller:
            poller.start()
        if sink_pusher is not None and auto_start_poller:
            sink_pusher.start()
        try:
            yield
        finally:
            if sink_pusher is not None and auto_start_poller:
                sink_pusher.stop()
            if poller is not None and auto_start_poller:
                poller.stop()
            if recorder is not None and auto_start_poller:
                recorder.stop()

    async def dashboard(_request: Request) -> Response:
        index_path = _STATIC_DIR / "index.html"
        return HTMLResponse(index_path.read_text(encoding="utf-8"))

    async def health(_request: Request) -> JSONResponse:
        frames_saved = poller.status()["frames_saved_to_disk"] if poller is not None else 0
        return JSONResponse(
            {
                "ok": True,
                "ram_only": settings.is_ram_only,
                "recording_enabled": settings.recording_enabled,
                "save_debug_snapshots": settings.save_debug_snapshots,
                "frames_saved_to_disk": frames_saved,
            }
        )

    async def api_status(_request: Request) -> JSONResponse:
        poller_state = (
            poller.status()
            if poller is not None
            else {
                "running": False,
                "mode": settings.analyzer_mode,
                "source": settings.source_name,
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
        )
        recorder_state = (
            recorder.status()
            if recorder is not None
            else {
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
                "total_mb": list_recordings(settings.recording_dir, video_limit=0, snapshot_limit=0)[
                    "total_mb"
                ],
            }
        )
        latest_db = db.get_latest_observation()
        sink_state = (
            sink_pusher.status()
            if sink_pusher is not None
            else {"enabled": bool(settings.sink_url and settings.sink_token), "running": False}
        )
        return JSONResponse(
            {
                "ram_only": settings.is_ram_only,
                "poller": poller_state,
                "recorder": recorder_state,
                "sink": sink_state,
                "latest_observation": latest_db,
                "known_meds": settings.known_meds,
                "event_debounce_seconds": settings.event_debounce_seconds,
                "source_name": settings.source_name,
                "vlm": {
                    "enabled": settings.vlm_enabled,
                    "provider": settings.vlm_provider,
                    "base_url": settings.vlm_base_url,
                    "model": settings.vlm_model,
                },
            }
        )

    async def get_settings(_request: Request) -> JSONResponse:
        return JSONResponse({"switches": runtime.switches()})

    async def post_settings(request: Request) -> JSONResponse:
        auth_err = _require_bearer(request, settings)
        if auth_err is not None:
            return auth_err
        raw = await request.body()
        if len(raw) > _SETTINGS_MAX_BODY_BYTES:
            return JSONResponse({"error": "Request body too large"}, status_code=413)
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "Body must be a JSON object"}, status_code=400)
        action = body.get("action")
        key = body.get("key")
        try:
            if action == "set":
                await asyncio.to_thread(runtime.set, key, body.get("value"))
            elif action == "reset":
                await asyncio.to_thread(runtime.reset, key)
            else:
                return JSONResponse(
                    {"error": "action must be 'set' or 'reset'"}, status_code=400
                )
        except SettingError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except OSError:
            return JSONResponse({"error": "Could not save settings overrides"}, status_code=500)
        return JSONResponse({"switches": runtime.switches()})

    async def post_event(request: Request) -> JSONResponse:
        auth_err = _check_api_token(request, settings)
        if auth_err is not None:
            return auth_err

        payload: dict[str, Any] = {}
        content_type = request.headers.get("content-type", "").lower()
        if "application/json" in content_type:
            try:
                body = await request.json()
                if isinstance(body, dict):
                    payload = body
            except Exception:
                return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
        elif "application/x-www-form-urlencoded" in content_type or "multipart/form-data" in content_type:
            form = await request.form()
            payload = dict(form)
        else:
            # Allow empty-content-type JSON or query params for simple MacroDroid/Tasker requests
            raw = await request.body()
            if raw.strip():
                try:
                    import json

                    parsed = json.loads(raw.decode("utf-8"))
                    if isinstance(parsed, dict):
                        payload = parsed
                except Exception:
                    return JSONResponse({"error": "Invalid request payload"}, status_code=400)

        name = (
            payload.get("name")
            or payload.get("med")
            or payload.get("item")
            or request.query_params.get("name")
            or request.query_params.get("med")
            or ""
        )
        name = str(name).strip()
        if not name:
            return JSONResponse(
                {"error": "Missing required field 'name' (e.g. '5mg pill')"},
                status_code=400,
            )

        category = _infer_category(
            name,
            payload.get("category") or request.query_params.get("category"),
        )
        source = str(payload.get("source") or request.query_params.get("source") or "nfc")
        notes = str(payload.get("notes") or request.query_params.get("notes") or "")
        force_raw = payload.get("force", request.query_params.get("force", False))
        force = str(force_raw).lower() in {"1", "true", "yes"} if not isinstance(force_raw, bool) else force_raw

        debounce_raw = payload.get("debounce_seconds")
        if debounce_raw is not None and str(debounce_raw).strip() != "":
            try:
                debounce_sec = int(debounce_raw)
            except (TypeError, ValueError):
                return JSONResponse(
                    {"error": "Field 'debounce_seconds' must be an integer"},
                    status_code=400,
                )
        else:
            debounce_sec = settings.event_debounce_seconds
        meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else None

        result = db.record_event(
            name=name,
            category=category,
            source=source,
            notes=notes,
            meta=meta,
            debounce_seconds=max(0, debounce_sec),
            force=force,
        )
        status_code = 200 if result["duplicate"] else 201
        return JSONResponse(result, status_code=status_code)

    async def list_events(request: Request) -> JSONResponse:
        tz_offset = _parse_tz_offset(request.query_params.get("tz_offset"))
        date_raw = request.query_params.get("date") or _default_local_date(tz_offset)
        try:
            date_str = _validate_date(date_raw)
        except ValueError:
            return JSONResponse({"error": "Invalid date format; expected YYYY-MM-DD"}, status_code=400)
        start_utc, end_utc = local_day_bounds_utc(date_str, tz_offset)
        category = request.query_params.get("category")
        events = db.get_events_range(start_utc, end_utc, category=category)
        return JSONResponse({"date": date_str, "events": events})

    async def delete_event(request: Request) -> JSONResponse:
        auth_err = _check_api_token(request, settings)
        if auth_err is not None:
            return auth_err
        event_id = int(request.path_params["event_id"])
        deleted = db.delete_event(event_id)
        if not deleted:
            return JSONResponse({"error": "Event not found"}, status_code=404)
        return JSONResponse({"deleted": True, "id": event_id})

    async def api_timeline(request: Request) -> JSONResponse:
        tz_offset = _parse_tz_offset(request.query_params.get("tz_offset"))
        date_raw = request.query_params.get("date") or _default_local_date(tz_offset)
        try:
            date_str = _validate_date(date_raw)
        except ValueError:
            return JSONResponse({"error": "Invalid date format; expected YYYY-MM-DD"}, status_code=400)
        source = request.query_params.get("source") or None
        timeline = db.get_day_timeline(
            date_str,
            tz_offset_minutes=tz_offset,
            source=source,
            default_step_seconds=settings.poll_interval_seconds,
            max_gap_seconds=max(60.0, settings.poll_interval_seconds * 4.0),
        )
        return JSONResponse(timeline)

    async def api_export(request: Request) -> Response:
        tz_offset = _parse_tz_offset(request.query_params.get("tz_offset"))
        date_raw = request.query_params.get("date") or _default_local_date(tz_offset)
        try:
            date_str = _validate_date(date_raw)
        except ValueError:
            return JSONResponse({"error": "Invalid date format; expected YYYY-MM-DD"}, status_code=400)
        fmt = (request.query_params.get("format") or "json").lower()
        start_utc, end_utc = local_day_bounds_utc(date_str, tz_offset)
        observations = db.get_observations_range(start_utc, end_utc)
        events = db.get_events_range(start_utc, end_utc)

        if fmt == "csv":
            buf = io.StringIO()
            fieldnames = [
                "ts",
                "source",
                "presence",
                "activity",
                "confidence",
                "posture_score",
                "slouch_angle",
                "head_yaw",
                "head_pitch",
                "phone_detected",
                "cup_detected",
                "drinking_detected",
                "talking_proxy",
                "mouth_open_ratio",
                "person_count",
                "inference_ms",
                "analyzer",
            ]
            writer = csv.DictWriter(buf, fieldnames=fieldnames)
            writer.writeheader()
            for obs in observations:
                writer.writerow({k: obs.get(k) for k in fieldnames})
            return PlainTextResponse(
                buf.getvalue(),
                media_type="text/csv",
                headers={"Content-Disposition": f'attachment; filename="scribewatcher-{date_str}.csv"'},
            )

        return JSONResponse({"date": date_str, "observations": observations, "events": events})

    async def api_recordings(request: Request) -> JSONResponse:
        try:
            v_limit = min(200, max(1, int(request.query_params.get("video_limit", "30"))))
            s_limit = min(200, max(1, int(request.query_params.get("snapshot_limit", "40"))))
        except ValueError:
            return JSONResponse(
                {"error": "video_limit and snapshot_limit must be integers"},
                status_code=400,
            )
        listing = list_recordings(
            settings.recording_dir,
            video_limit=v_limit,
            snapshot_limit=s_limit,
        )
        listing["recording_enabled"] = settings.recording_enabled
        listing["save_debug_snapshots"] = settings.save_debug_snapshots
        listing["retention_days"] = settings.recording_retention_days
        listing["max_gb"] = settings.recording_max_gb
        listing["snapshot_max_count"] = settings.snapshot_max_count
        listing["segment_seconds"] = settings.recording_segment_seconds
        return JSONResponse(listing)

    async def api_purge_recordings(request: Request) -> JSONResponse:
        auth_err = _check_api_token(request, settings)
        if auth_err is not None:
            return auth_err
        res = purge_all_recordings(settings.recording_dir)
        return JSONResponse({"purged": True, **res})

    async def serve_media(request: Request) -> Response:
        rel_path = request.path_params["rel_path"]
        base_dir = settings.recording_dir.resolve()
        candidate = (base_dir / rel_path).resolve()
        try:
            candidate.relative_to(base_dir)
        except ValueError:
            return JSONResponse({"error": "Forbidden path"}, status_code=403)
        if not candidate.is_file():
            return JSONResponse({"error": "Media file not found"}, status_code=404)
        if candidate.suffix.lower() not in {".mp4", ".mkv", ".jpg", ".jpeg"}:
            return JSONResponse({"error": "Unsupported media type"}, status_code=403)
        return FileResponse(str(candidate))

    async def api_live_mjpeg(request: Request) -> Response:
        stream = (request.query_params.get("stream") or "main").strip().lower()
        if stream not in {"main", "sub"}:
            stream = "main"

        try:
            max_fps = float(request.query_params.get("fps", "5.0" if stream == "main" else "8.0"))
        except ValueError:
            max_fps = 5.0
        max_fps = max(1.0, min(15.0, max_fps))

        max_frames_raw = request.query_params.get("max_frames")
        max_frames = int(max_frames_raw) if (max_frames_raw and max_frames_raw.isdigit()) else None

        min_conf_raw = request.query_params.get("min_conf")
        min_conf: float | None = None
        if min_conf_raw is not None and min_conf_raw.strip() != "":
            try:
                min_conf = max(0.05, min(0.95, float(min_conf_raw)))
            except ValueError:
                min_conf = None

        all_classes_raw = (request.query_params.get("all_classes") or "1").strip().lower()
        all_classes = all_classes_raw not in {"0", "false", "no", "off"}

        clip_rel = (request.query_params.get("clip") or "").strip()
        clip_path: Path | None = None
        if clip_rel:
            base_dir = settings.recording_dir.resolve()
            candidate = (base_dir / clip_rel).resolve()
            try:
                candidate.relative_to(base_dir)
            except ValueError:
                return JSONResponse({"error": "Forbidden clip path"}, status_code=403)
            if not candidate.is_file() or candidate.suffix.lower() not in {".mp4", ".mkv"}:
                return JSONResponse({"error": "Clip not found"}, status_code=404)
            clip_path = candidate

        return StreamingResponse(
            live_mjpeg_generator(
                settings,
                stream=stream,
                clip_path=clip_path,
                max_fps=max_fps,
                max_frames=max_frames,
                min_conf=min_conf,
                all_classes=all_classes,
            ),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    async def api_vlm_test(request: Request) -> JSONResponse:
        """Run a one-shot plug-and-play VLM test on a fresh RAM snapshot or a saved snapshot."""
        auth_err = _check_api_token(request, settings)
        if auth_err is not None:
            return auth_err

        body: dict[str, Any] = {}
        try:
            raw = await request.body()
            if raw.strip():
                import json

                parsed_body = json.loads(raw.decode("utf-8"))
                if isinstance(parsed_body, dict):
                    body = parsed_body
        except Exception:
            return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

        test_settings = copy.deepcopy(settings)
        if body.get("provider"):
            test_settings.vlm_provider = str(body["provider"]).strip().lower()
        if body.get("base_url"):
            test_settings.vlm_base_url = str(body["base_url"]).strip().rstrip("/")
        if body.get("model"):
            test_settings.vlm_model = str(body["model"]).strip()
        if body.get("api_key"):
            test_settings.vlm_api_key = str(body["api_key"]).strip()
        if body.get("drink_guide") is not None:
            test_settings.vlm_drink_guide = str(body["drink_guide"]).strip()

        source_mode = str(body.get("source") or "live").strip().lower()
        snapshot_rel = str(body.get("snapshot_rel") or "").strip()

        def _run_test() -> dict[str, Any]:
            jpeg_bytes: bytes | None = None
            used_source = ""
            if snapshot_rel:
                base_dir = settings.recording_dir.resolve()
                cand = (base_dir / snapshot_rel).resolve()
                cand.relative_to(base_dir)
                if not cand.is_file():
                    raise FileNotFoundError(f"Snapshot not found: {snapshot_rel}")
                jpeg_bytes = cand.read_bytes()
                used_source = snapshot_rel
            elif source_mode == "latest_snapshot":
                listing = list_recordings(settings.recording_dir, video_limit=0, snapshot_limit=1)
                if not listing["snapshots"]:
                    raise FileNotFoundError("No saved snapshots found yet")
                rel = listing["snapshots"][0]["rel_path"]
                jpeg_bytes = (settings.recording_dir / rel).read_bytes()
                used_source = rel
            else:
                if test_settings.poll_source == "rtsp":
                    import cv2
                    import time as _time
                    from scribewatcher.live import _LatestFrameGrabber

                    grabber = _LatestFrameGrabber(test_settings.build_poll_rtsp_url())
                    grabber.start()
                    frame = None
                    try:
                        deadline = _time.monotonic() + 8.0
                        while _time.monotonic() < deadline:
                            frame, _, err = grabber.get_latest(0)
                            if frame is not None:
                                break
                            if err:
                                raise RuntimeError(err)
                            _time.sleep(0.15)
                    finally:
                        grabber.stop()
                    if frame is None:
                        raise RuntimeError("RTSP live frame unavailable within 8s")
                    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                    del frame
                    if not ok:
                        raise RuntimeError("Failed to encode RTSP frame for VLM test")
                    jpeg_bytes = buf.tobytes()
                    used_source = "live_rtsp_ram"
                else:
                    url = test_settings.build_snapshot_url()
                    jpeg_bytes = fetch_snapshot_bytes(url, timeout=10.0)
                    used_source = "live_camera_ram"

            analyzer = VLMAnalyzer(test_settings)
            try:
                result, elapsed_ms = analyzer.query_semantic_json(jpeg_bytes=jpeg_bytes)
                return {
                    "ok": True,
                    "source": used_source,
                    "latency_ms": elapsed_ms,
                    "provider": test_settings.vlm_provider,
                    "base_url": test_settings.vlm_base_url,
                    "model": result.get("_model", test_settings.vlm_model),
                    "result": result,
                }
            finally:
                del jpeg_bytes
                analyzer.close()

        try:
            out = await asyncio.to_thread(_run_test)
            return JSONResponse(out)
        except FileNotFoundError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        except Exception as exc:
            return JSONResponse(
                {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "base_url": test_settings.vlm_base_url,
                    "provider": test_settings.vlm_provider,
                },
                status_code=502,
            )

    routes = [
        Route("/", dashboard, methods=["GET"]),
        Route("/api/health", health, methods=["GET"]),
        Route("/api/status", api_status, methods=["GET"]),
        Route("/api/settings", get_settings, methods=["GET"]),
        Route("/api/settings", post_settings, methods=["POST"]),
        Route("/event", post_event, methods=["POST"]),
        Route("/api/events", list_events, methods=["GET"]),
        Route("/api/events/{event_id:int}", delete_event, methods=["DELETE"]),
        Route("/api/timeline", api_timeline, methods=["GET"]),
        Route("/api/export", api_export, methods=["GET"]),
        Route("/api/recordings", api_recordings, methods=["GET"]),
        Route("/api/recordings/purge", api_purge_recordings, methods=["POST"]),
        Route("/api/live.mjpeg", api_live_mjpeg, methods=["GET"]),
        Route("/api/vlm/test", api_vlm_test, methods=["POST"]),
        Route("/media/{rel_path:path}", serve_media, methods=["GET"]),
    ]

    return Starlette(routes=routes, lifespan=lifespan)
