"""CLI entrypoint for ScribeWatcher."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import uvicorn

from scribewatcher.analyzers.vlm import VLMAnalyzer
from scribewatcher.backfill import BackfillEngine, ReolinkAPIError
from scribewatcher.camera import fetch_snapshot_bytes
from scribewatcher.config import Settings
from scribewatcher.db import Database, local_day_bounds_utc, parse_utc_iso, seed_demo_day
from scribewatcher.poller import TrackerPoller
from scribewatcher.recorder import RTSPRecorder, list_recordings, purge_all_recordings
from scribewatcher.runtime import RuntimeSettings
from scribewatcher.server import create_app
from scribewatcher.sink import SinkPusher


def _run_vlm_benchmark(settings: Settings, args: argparse.Namespace) -> int:
    """Run a generic plug-and-play VLM test on live camera or saved snapshots."""
    if args.vlm_provider:
        settings.vlm_provider = args.vlm_provider.strip().lower()
    if args.vlm_url:
        settings.vlm_base_url = args.vlm_url.strip().rstrip("/")
    if args.vlm_model:
        settings.vlm_model = args.vlm_model.strip()
    if args.vlm_key:
        settings.vlm_api_key = args.vlm_key.strip()

    analyzer = VLMAnalyzer(settings)
    results_out: list[dict] = []
    try:
        model_id = analyzer.resolve_model()
        print(
            f"Testing VLM | provider={settings.vlm_provider} | url={settings.vlm_base_url} | model={model_id}"
        )

        targets: list[tuple[str, bytes]] = []
        if args.vlm_live:
            url = settings.build_snapshot_url()
            targets.append(("live_camera_ram", fetch_snapshot_bytes(url, timeout=10.0)))
        elif args.vlm_image:
            target_path = Path(args.vlm_image)
            if target_path.is_dir():
                imgs = sorted(
                    [p for p in target_path.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}],
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )[: args.limit]
                for p in imgs:
                    targets.append((p.name, p.read_bytes()))
            elif target_path.is_file():
                targets.append((target_path.name, target_path.read_bytes()))
            else:
                print(f"Error: path not found: {target_path}", file=sys.stderr)
                return 2
        else:
            listing = list_recordings(settings.recording_dir, video_limit=0, snapshot_limit=args.limit)
            for s in listing["snapshots"]:
                p = settings.recording_dir / s["rel_path"]
                if p.is_file():
                    targets.append((s["name"], p.read_bytes()))
            if not targets:
                print("No saved snapshots found; grabbing 1 live camera snapshot in RAM...")
                url = settings.build_snapshot_url()
                targets.append(("live_camera_ram", fetch_snapshot_bytes(url, timeout=10.0)))

        for label, jpg in targets:
            try:
                parsed, ms = analyzer.query_semantic_json(jpeg_bytes=jpg)
                row = {
                    "target": label,
                    "latency_ms": ms,
                    "provider": settings.vlm_provider,
                    "model": parsed.get("_model", model_id),
                    "result": parsed,
                }
                results_out.append(row)
                print(
                    f"  [{ms:6.0f}ms] {label} -> act={parsed['activity']} | "
                    f"posture={parsed['posture']} | phone={parsed['phone_detected']} | "
                    f"drink={parsed['drink_type']} (sip={parsed['drinking_now']}) | "
                    f"\"{parsed['summary']}\""
                )
            except Exception as exc:
                print(f"  [ERROR] {label}: {type(exc).__name__}: {exc}", file=sys.stderr)
                results_out.append({"target": label, "error": str(exc)})
            finally:
                del jpg

        if args.vlm_out:
            Path(args.vlm_out).write_text(json.dumps(results_out, indent=2), encoding="utf-8")
            print(f"Saved results to {args.vlm_out}")
    finally:
        analyzer.close()
    return 0


def _local_tz_offset_minutes(date_str: str | None = None) -> int:
    # The offset must belong to the *target* date: today's offset is wrong by an
    # hour for any date on the other side of a DST switch. Midday avoids the
    # ambiguous/skipped wall-clock hours around the switch itself.
    base = (
        datetime.now()
        if date_str is None
        else datetime.strptime(date_str, "%Y-%m-%d").replace(hour=12)
    )
    offset = base.astimezone().utcoffset()
    return int(offset.total_seconds() // 60) if offset is not None else 0


def _run_backfill(settings: Settings, args: argparse.Namespace) -> int:
    """Recover missed observations from the Reolink SD card (HTTP API) or a local folder."""
    tz_offset_min = (
        args.tz_offset
        if args.tz_offset is not None
        else _local_tz_offset_minutes(args.backfill_date)
    )
    tz = timezone(timedelta(minutes=tz_offset_min))
    date_str = args.backfill_date or datetime.now(tz).strftime("%Y-%m-%d")

    start_iso, end_iso = local_day_bounds_utc(date_str, tz_offset_min)
    start_utc = parse_utc_iso(start_iso)
    end_utc = parse_utc_iso(end_iso)

    if args.backfill_start:
        h, m = (int(x) for x in args.backfill_start.split(":", 1))
        start_utc = datetime.strptime(date_str, "%Y-%m-%d").replace(
            hour=h, minute=m, tzinfo=tz
        ).astimezone(timezone.utc)
    if args.backfill_end:
        h, m = (int(x) for x in args.backfill_end.split(":", 1))
        end_utc = datetime.strptime(date_str, "%Y-%m-%d").replace(
            hour=h, minute=m, tzinfo=tz
        ).astimezone(timezone.utc)

    # Rows older than local sink retention have been pruned here after pushing,
    # so the dedupe index can't see them; a re-run would re-analyze on its own
    # sampling grid and push near-duplicate coverage into the append-only sink.
    if settings.sink_url and settings.sink_retention_days > 0 and not args.backfill_allow_old:
        cutoff = datetime.now(timezone.utc) - timedelta(days=settings.sink_retention_days)
        if start_utc < cutoff:
            print(
                f"Backfill error: the window starts {start_utc.isoformat()}, before the local "
                f"sink retention cutoff ({settings.sink_retention_days:g} days). Rows from then "
                "were pushed and pruned locally, so duplicates can't be detected and the backfill "
                "would push near-duplicate observations to scribe-sink. Pass --backfill-allow-old "
                "to do it anyway.",
                file=sys.stderr,
            )
            return 2

    db = Database(settings.db_path)
    engine = BackfillEngine(settings, db, step_seconds=args.backfill_step)
    try:
        if args.backfill_dir:
            res = engine.backfill_local_dir(
                Path(args.backfill_dir),
                start_utc=start_utc,
                end_utc=end_utc,
                tz=tz,
                stream_filter=args.backfill_stream if args.backfill_stream != "auto" else "any",
                dry_run=args.dry_run,
                progress_cb=lambda msg: print(msg, flush=True),
            )
        else:
            stream_type = "main" if args.backfill_stream == "auto" else args.backfill_stream
            res = engine.backfill_reolink_sd(
                start_utc=start_utc,
                end_utc=end_utc,
                tz=tz,
                stream_type=stream_type,
                dry_run=args.dry_run,
                progress_cb=lambda msg: print(msg, flush=True),
            )
        print(json.dumps(res, indent=2))
        return 0
    except (ReolinkAPIError, FileNotFoundError, ValueError) as exc:
        print(f"Backfill error: {exc}", file=sys.stderr)
        return 1
    finally:
        engine.close()
        db.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="scribewatcher",
        description="RAM-only desk productivity CV tracker, NFC med logger, and local timeline dashboard.",
    )
    parser.add_argument("--env", type=Path, default=None, help="Path to .env file")
    parser.add_argument("--db", type=Path, default=None, help="Override SQLite database path")
    parser.add_argument("--host", type=str, default=None, help="Server bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=None, help="Server bind port (default: 8765)")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run poller with synthetic mock observations (no camera or ML weights needed)",
    )
    parser.add_argument(
        "--no-poller",
        action="store_true",
        help="Run only the dashboard + /event API server without polling the camera",
    )
    parser.add_argument(
        "--poll-once",
        action="store_true",
        help="Run a single RAM-only poll cycle, print structured JSON metadata, and exit",
    )
    parser.add_argument(
        "--seed-demo",
        action="store_true",
        help="Seed today's local date with realistic sample workday + NFC med events before starting",
    )
    parser.add_argument(
        "--purge-recordings",
        action="store_true",
        help="Delete all stored tuning video chunks & debug snapshots and exit",
    )
    parser.add_argument(
        "--test-vlm",
        action="store_true",
        help="Run plug-and-play VLM benchmark on saved snapshots or live camera and exit",
    )
    parser.add_argument("--vlm-provider", type=str, default=None, help="openai_compat | anthropic")
    parser.add_argument("--vlm-url", type=str, default=None, help="VLM base URL (e.g. http://127.0.0.1:1234/v1)")
    parser.add_argument("--vlm-model", type=str, default=None, help="VLM model name or 'auto'")
    parser.add_argument("--vlm-key", type=str, default=None, help="API key for cloud VLM providers")
    parser.add_argument("--vlm-live", action="store_true", help="Test VLM against 1 fresh RAM camera snapshot")
    parser.add_argument("--vlm-image", type=str, default=None, help="Specific image file or folder to test")
    parser.add_argument("--limit", type=int, default=5, help="Max saved snapshots to test (default: 5)")
    parser.add_argument("--vlm-out", type=str, default=None, help="Optional JSON file path to save VLM test results")
    parser.add_argument(
        "--backfill-reolink",
        action="store_true",
        help="Recover missed observations from the Reolink SD card via HTTP API",
    )
    parser.add_argument(
        "--backfill-dir",
        type=str,
        default=None,
        help="Recover missed observations from a mounted SD card or local folder of MP4 clips",
    )
    parser.add_argument(
        "--backfill-date",
        type=str,
        default=None,
        help="Local calendar date to backfill (YYYY-MM-DD, defaults to today)",
    )
    parser.add_argument(
        "--backfill-allow-old",
        action="store_true",
        help="Backfill a window older than SINK_RETENTION_DAYS despite the duplicate-push risk",
    )
    parser.add_argument("--backfill-start", type=str, default=None, help="Optional local start HH:MM (e.g. 08:00)")
    parser.add_argument("--backfill-end", type=str, default=None, help="Optional local end HH:MM (e.g. 18:00)")
    parser.add_argument(
        "--backfill-stream",
        default="auto",
        choices=["auto", "main", "sub"],
        help="Stream type to recover (default: auto -> main with sub fallback)",
    )
    parser.add_argument(
        "--backfill-step",
        type=float,
        default=None,
        help="Sample interval in seconds during backfill (defaults to POLL_INTERVAL_SECONDS)",
    )
    parser.add_argument("--tz-offset", type=int, default=None, help="Override camera timezone offset in minutes")
    parser.add_argument("--dry-run", action="store_true", help="List matching SD/local clips without processing")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    settings = Settings.from_env(args.env)
    if args.db is not None:
        settings.db_path = args.db
    if args.host is not None:
        settings.server_host = args.host
    if args.port is not None:
        settings.server_port = args.port
    if args.mock:
        settings.analyzer_mode = "mock"
        settings.vlm_enabled = False
        settings.recording_enabled = False
        settings.sink_url = ""
        settings.sink_token = ""
    if args.seed_demo:
        settings.sink_url = ""
        settings.sink_token = ""

    if args.purge_recordings:
        res = purge_all_recordings(settings.recording_dir)
        print(json.dumps({"purged": True, **res}, indent=2))
        return 0

    if args.test_vlm:
        return _run_vlm_benchmark(settings, args)

    if args.backfill_reolink or args.backfill_dir:
        return _run_backfill(settings, args)

    db = Database(settings.db_path)
    runtime = RuntimeSettings(settings, settings.settings_overrides_path)
    runtime.load()

    if args.seed_demo:
        counts = seed_demo_day(db, tz_offset_minutes=_local_tz_offset_minutes())
        logging.info(
            "Seeded demo data for today: %d observations, %d med/supplement events",
            counts["observations"],
            counts["events"],
        )

    if args.poll_once:
        poller = TrackerPoller(settings, db, runtime=runtime)
        try:
            obs = poller.poll_once()
            print(
                json.dumps(
                    {
                        "presence": obs.presence,
                        "activity": obs.activity,
                        "confidence": obs.confidence,
                        "posture_score": obs.posture_score,
                        "slouch_angle": obs.slouch_angle,
                        "head_yaw": obs.head_yaw,
                        "head_pitch": obs.head_pitch,
                        "phone_detected": obs.phone_detected,
                        "cup_detected": obs.cup_detected,
                        "talking_proxy": obs.talking_proxy,
                        "mouth_open_ratio": obs.mouth_open_ratio,
                        "person_count": obs.person_count,
                        "inference_ms": obs.inference_ms,
                        "analyzer": obs.analyzer,
                        "vlm": obs.vlm_data,
                        "meta": obs.meta,
                    },
                    indent=2,
                )
            )
        finally:
            poller.stop()
            db.close()
        return 0

    poller = None if args.no_poller else TrackerPoller(settings, db, runtime=runtime)
    recorder = (
        None
        if (args.no_poller or settings.is_ram_only)
        else RTSPRecorder(settings)
    )
    sink_pusher = (
        None if (args.mock or args.seed_demo) else SinkPusher(settings, db, runtime=runtime)
    )
    if args.mock or args.seed_demo:
        logging.info("Sink push disabled in --mock / --seed-demo mode to protect scribe-sink")
    app = create_app(
        settings,
        db,
        poller=poller,
        recorder=recorder,
        sink_pusher=sink_pusher,
        runtime=runtime,
        auto_start_poller=True,
    )

    logging.info(
        "Dashboard & NFC /event server listening on http://%s:%d (DB: %s)",
        settings.server_host,
        settings.server_port,
        settings.db_path,
    )
    try:
        uvicorn.run(
            app,
            host=settings.server_host,
            port=settings.server_port,
            log_level=args.log_level.lower(),
        )
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
