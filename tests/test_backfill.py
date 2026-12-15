"""Tests for Reolink SD card & local folder backfill recovery pipeline."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import httpx
import numpy as np

from scribewatcher.analyzers import ObservationResult
from scribewatcher.backfill import (
    BackfillEngine,
    ReolinkSDClient,
    parse_clip_start_utc,
)
from scribewatcher.config import Settings, redact_url
from scribewatcher.db import Database, parse_utc_iso

EST = timezone(timedelta(hours=-5))


def _write_synthetic_mp4(path: Path, *, fps: float = 10.0, seconds: int = 16) -> Path:
    """Create a tiny valid MP4 video file for backfill sampling tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (160, 120))
    assert writer.isOpened(), "OpenCV mp4v VideoWriter failed to open"
    try:
        frame = np.full((120, 160, 3), (40, 80, 120), dtype=np.uint8)
        for _ in range(int(fps * seconds)):
            writer.write(frame)
    finally:
        writer.release()
    return path


class _FakeCVAnalyzer:
    name = "cv"

    def __init__(self) -> None:
        self.calls = 0

    def analyze(self, frame_bgr, jpeg_bytes=None) -> ObservationResult:
        self.calls += 1
        scores = [88.0, 10.0, 90.0, 86.0]
        score = scores[(self.calls - 1) % len(scores)]
        return ObservationResult(
            presence=True,
            activity="working",
            confidence=0.9,
            posture_score=score,
            slouch_angle=8.0,
            person_count=1,
            inference_ms=12.0,
            analyzer="cv",
        )

    def close(self) -> None:
        pass


class TestBackfill(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.db = Database(self.root / "backfill.db")
        self.settings = Settings(
            camera_host="192.168.1.50",
            camera_user="admin",
            camera_password="secret",
            poll_interval_seconds=5.0,
            source_name="desk_cam",
        )

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    def test_parse_reolink_and_scribewatcher_filenames(self) -> None:
        p1 = self.root / "RecM03_20261214_083000_083500_5328800.mp4"
        dt1 = parse_clip_start_utc(p1, tz=EST)
        self.assertEqual(dt1, datetime(2026, 12, 14, 13, 30, 0, tzinfo=timezone.utc))

        p2 = self.root / "desk_cam_2026-12-14_14-05-10.mp4"
        dt2 = parse_clip_start_utc(p2, tz=EST)
        self.assertEqual(dt2, datetime(2026, 12, 14, 19, 5, 10, tzinfo=timezone.utc))

    def test_redact_url_hides_reolink_token(self) -> None:
        raw = "http://192.168.1.50/cgi-bin/api.cgi?cmd=Download&source=a.mp4&token=abc123xyz"
        redacted = redact_url(raw)
        self.assertNotIn("abc123xyz", redacted)
        self.assertIn("token=***", redacted)

    def test_local_dir_backfill_is_idempotent_and_preserves_raw_posture(self) -> None:
        clip_path = _write_synthetic_mp4(
            self.root / "sd" / "Mp4Record" / "2026-12-14" / "RecM03_20261214_090000_090016.mp4",
            fps=10.0,
            seconds=16,
        )
        # Pre-seed one observation at 09:00:05 EST (14:00:05 UTC) to verify gap-skipping
        pre_ts = datetime(2026, 12, 14, 14, 0, 5, tzinfo=timezone.utc)
        self.db.insert_observation(
            ObservationResult(presence=True, activity="working", posture_score=77.0, analyzer="cv"),
            source="desk_cam",
            ts=pre_ts,
        )

        analyzer = _FakeCVAnalyzer()
        engine = BackfillEngine(self.settings, self.db, analyzer=analyzer, step_seconds=5.0)
        start_utc = datetime(2026, 12, 14, 13, 0, 0, tzinfo=timezone.utc)
        end_utc = datetime(2026, 12, 14, 15, 0, 0, tzinfo=timezone.utc)

        res1 = engine.backfill_local_dir(
            clip_path.parent.parent.parent,
            start_utc=start_utc,
            end_utc=end_utc,
            tz=EST,
        )
        self.assertEqual(res1["clips_found"], 1)
        # 16s at 5s stride => 0s, 5s (skipped!), 10s, 15s => 3 inserted, 1 skipped
        self.assertEqual(res1["inserted"], 3)
        self.assertEqual(res1["skipped_existing"], 1)

        rows = self.db.get_observations_range(
            "2026-12-14T13:59:00Z",
            "2026-12-14T14:05:00Z",
            source="desk_cam",
        )
        self.assertEqual(len(rows), 4)
        backfilled_rows = [r for r in rows if r["meta"].get("backfilled")]
        self.assertEqual(len(backfilled_rows), 3)
        # Raw posture stays in column; 3-frame median [88, 10, 90] -> 88.0 lives in meta
        self.assertEqual(backfilled_rows[1]["posture_score"], 10.0)
        self.assertEqual(backfilled_rows[2]["posture_score"], 90.0)
        self.assertEqual(backfilled_rows[2]["meta"]["smoothed_posture_score"], 88.0)

        # Re-running the exact same backfill must insert 0 duplicate rows
        res2 = engine.backfill_local_dir(
            clip_path.parent.parent.parent,
            start_utc=start_utc,
            end_utc=end_utc,
            tz=EST,
        )
        self.assertEqual(res2["inserted"], 0)
        self.assertEqual(res2["skipped_existing"], 4)

    def test_reolink_sd_http_client_search_download_and_skip_covered(self) -> None:
        sample_mp4 = _write_synthetic_mp4(self.root / "fixture.mp4", fps=10.0, seconds=11)
        mp4_bytes = sample_mp4.read_bytes()
        calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            cmd = request.url.params.get("cmd", "")
            calls.append(cmd)
            if cmd == "Login":
                return httpx.Response(
                    200,
                    json=[{"cmd": "Login", "code": 0, "value": {"Token": {"leaseTime": 3600, "name": "tok99"}}}],
                )
            if cmd == "Search":
                return httpx.Response(
                    200,
                    json=[
                        {
                            "cmd": "Search",
                            "code": 0,
                            "value": {
                                "SearchResult": {
                                    "channel": 0,
                                    "File": [
                                        {
                                            "name": "Mp4Record/2026-12-14/RecM03_20261214_100000_100011.mp4",
                                            "StartTime": {"year": 2026, "mon": 12, "day": 14, "hour": 10, "min": 0, "sec": 0},
                                            "EndTime": {"year": 2026, "mon": 12, "day": 14, "hour": 10, "min": 0, "sec": 11},
                                            "size": str(len(mp4_bytes)),
                                            "type": "main",
                                        }
                                    ],
                                }
                            },
                        }
                    ],
                )
            if cmd == "Download":
                return httpx.Response(200, content=mp4_bytes, headers={"content-type": "video/mp4"})
            if cmd == "Logout":
                return httpx.Response(200, json=[{"cmd": "Logout", "code": 0}])
            return httpx.Response(404)

        client = ReolinkSDClient(
            self.settings,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        engine = BackfillEngine(self.settings, self.db, analyzer=_FakeCVAnalyzer(), step_seconds=5.0)
        start_utc = datetime(2026, 12, 14, 14, 0, 0, tzinfo=timezone.utc)
        end_utc = datetime(2026, 12, 14, 16, 0, 0, tzinfo=timezone.utc)

        # First run downloads and inserts 3 samples (0s, 5s, 10s)
        res1 = engine.backfill_reolink_sd(start_utc=start_utc, end_utc=end_utc, tz=EST, client=client)
        self.assertEqual(res1["clips_found"], 1)
        self.assertEqual(res1["clips_downloaded"], 1)
        self.assertEqual(res1["inserted"], 3)
        self.assertIn("Download", calls)

        # Second run sees all timestamps covered and skips downloading completely
        calls.clear()
        res2 = engine.backfill_reolink_sd(start_utc=start_utc, end_utc=end_utc, tz=EST, client=client)
        self.assertEqual(res2["clips_downloaded"], 0)
        self.assertEqual(res2["clips_skipped_fully_covered"], 1)
        self.assertEqual(res2["inserted"], 0)
        self.assertNotIn("Download", calls)
        client.close()


if __name__ == "__main__":
    unittest.main()
