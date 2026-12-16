"""Tests for tuning-phase RTSP recorder helpers, debug snapshots, 7-day pruning, and media API."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from starlette.testclient import TestClient

from scribewatcher.analyzers.cv import compute_head_roi, stamp_debug_hud
from scribewatcher.config import Settings, redact_url
from scribewatcher.db import Database
from scribewatcher.recorder import (
    compress_old_recordings,
    list_recordings,
    prune_old_recordings,
    purge_all_recordings,
    save_debug_snapshot,
)
from scribewatcher.server import create_app


class TestRecorderAndTuning(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.rec_dir = Path(self._tmp.name) / "recordings"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_compress_pass_targets_only_old_wide_clips_and_keeps_mtime(self) -> None:
        video = self.rec_dir / "video"
        video.mkdir(parents=True)
        now = time.time()
        old_wide = video / "a_old_wide.mp4"
        old_narrow = video / "b_old_narrow.mp4"
        fresh_wide = video / "c_fresh_wide.mp4"
        for p in (old_wide, old_narrow, fresh_wide):
            p.write_bytes(b"x" * 10_000)
        old_mtime = now - 8 * 3600
        os.utime(old_wide, (old_mtime, old_mtime))
        os.utime(old_narrow, (old_mtime, old_mtime))

        widths = {"a_old_wide.mp4": 2560, "b_old_narrow.mp4": 1280, "c_fresh_wide.mp4": 2560}
        transcoded: list[str] = []

        def fake_transcode(path: Path, target_width: int) -> tuple[bool, int]:
            path.write_bytes(b"y" * 2_000)
            transcoded.append(path.name)
            return True, 2_000

        from unittest.mock import patch

        with patch("scribewatcher.recorder._clip_width", side_effect=lambda p: widths[p.name]):
            res = compress_old_recordings(
                self.rec_dir,
                after_hours=6.0,
                target_width=1280,
                now_epoch=now,
                transcode=fake_transcode,
            )

        # Only the old wide clip is touched; narrow (already compressed) and fresh are skipped.
        self.assertEqual(transcoded, ["a_old_wide.mp4"])
        self.assertEqual(res["compressed"], 1)
        self.assertAlmostEqual(res["freed_mb"], 8_000 / (1024 * 1024), places=2)
        # mtime preserved so retention pruning still sees the clip's true age
        self.assertAlmostEqual(old_wide.stat().st_mtime, old_mtime, delta=2)
        self.assertEqual(fresh_wide.read_bytes()[:1], b"x")

        # Disabled pass does nothing
        res_off = compress_old_recordings(
            self.rec_dir, after_hours=0.0, target_width=1280, now_epoch=now, transcode=fake_transcode
        )
        self.assertEqual(res_off["compressed"], 0)

    def test_rtsp_url_redaction(self) -> None:
        raw = "rtsp://admin:MyP@ss123@192.168.1.50:554/h264Preview_01_main"
        settings = Settings(camera_host="192.168.1.50", camera_user="admin", camera_password="MyP@ss123")
        built = settings.build_rtsp_url()
        self.assertIn("MyP%40ss123", built)
        redacted = redact_url(built)
        self.assertNotIn("MyP", redacted)
        self.assertIn("rtsp://admin:***@192.168.1.50:554/h264Preview_01_main", redacted)
        self.assertNotIn("MyP", redact_url(raw))

    def test_head_roi_computation(self) -> None:
        lms = [{"x": 0.5, "y": 0.5, "visibility": 0.9} for _ in range(15)]
        lms[0] = {"x": 0.50, "y": 0.35, "visibility": 0.95}  # nose
        lms[2] = {"x": 0.48, "y": 0.33, "visibility": 0.95}
        lms[5] = {"x": 0.52, "y": 0.33, "visibility": 0.95}
        lms[7] = {"x": 0.46, "y": 0.35, "visibility": 0.95}
        lms[8] = {"x": 0.54, "y": 0.35, "visibility": 0.95}
        lms[11] = {"x": 0.40, "y": 0.55, "visibility": 0.95}
        lms[12] = {"x": 0.60, "y": 0.55, "visibility": 0.95}
        roi = compute_head_roi(lms, frame_w=2560, frame_h=1440)
        self.assertIsNotNone(roi)
        x1, y1, x2, y2 = roi
        self.assertTrue(0 <= x1 < x2 <= 2560)
        self.assertTrue(0 <= y1 < y2 <= 1440)
        self.assertGreater(x2 - x1, 200)

    def test_snapshot_save_prune_and_purge(self) -> None:
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        stamped = stamp_debug_hud(
            img,
            activity="working",
            confidence=0.84,
            posture_score=91.5,
            slouch_angle=5.2,
            mouth_open_ratio=0.11,
            phone_detected=False,
            cup_detected=True,
            inference_ms=92.0,
        )
        rel = save_debug_snapshot(
            self.rec_dir,
            source="desk_cam",
            activity="working",
            annotated_bgr=stamped,
        )
        saved_path = self.rec_dir / rel
        self.assertTrue(saved_path.is_file())

        # Create an old video file (8 days old) and a fresh video file (1 day old)
        vid_dir = self.rec_dir / "video"
        vid_dir.mkdir(parents=True, exist_ok=True)
        old_vid = vid_dir / "desk_cam_old.mp4"
        new_vid = vid_dir / "desk_cam_new.mp4"
        old_vid.write_bytes(b"0" * 4096)
        new_vid.write_bytes(b"1" * 4096)

        now = time.time()
        os.utime(old_vid, (now - 8 * 86400, now - 8 * 86400))
        os.utime(new_vid, (now - 1 * 86400, now - 1 * 86400))

        pruned = prune_old_recordings(self.rec_dir, retention_days=7.0, now_epoch=now)
        self.assertEqual(pruned["deleted_files"], 1)
        self.assertFalse(old_vid.exists())
        self.assertTrue(new_vid.exists())
        self.assertTrue(saved_path.exists())

        # Verify max_snapshots caps rolling snapshot count cleanly
        s2 = save_debug_snapshot(self.rec_dir, source="desk_cam", activity="phone", annotated_bgr=stamped)
        os.utime(saved_path, (now - 100, now - 100))
        os.utime(self.rec_dir / s2, (now - 5, now - 5))
        snap_prune = prune_old_recordings(
            self.rec_dir,
            retention_days=7.0,
            max_snapshots=1,
            now_epoch=now,
        )
        self.assertEqual(snap_prune["deleted_files"], 1)
        self.assertFalse(saved_path.exists())
        self.assertTrue((self.rec_dir / s2).exists())

        # Verify max_gb cap deletes oldest non-active file when over limit
        os.utime(self.rec_dir / s2, (now - 10, now - 10))  # active (<30s old), spared
        os.utime(new_vid, (now - 3600, now - 3600))  # 1h old, eligible
        cap_res = prune_old_recordings(
            self.rec_dir,
            retention_days=7.0,
            max_gb=0.000001,  # ~1 KB cap
            now_epoch=now,
        )
        self.assertEqual(cap_res["deleted_files"], 1)
        self.assertFalse(new_vid.exists())
        self.assertTrue((self.rec_dir / s2).exists())

        listing = list_recordings(self.rec_dir)
        self.assertEqual(listing["video_count"], 0)
        self.assertEqual(listing["snapshot_count"], 1)

        purged = purge_all_recordings(self.rec_dir)
        self.assertEqual(purged["deleted_files"], 1)
        self.assertEqual(list_recordings(self.rec_dir)["video_count"], 0)
        self.assertEqual(list_recordings(self.rec_dir)["snapshot_count"], 0)

    def test_media_endpoint_and_path_traversal_blocked(self) -> None:
        db = Database(Path(self._tmp.name) / "media.db")
        try:
            settings = Settings(
                analyzer_mode="mock",
                recording_enabled=True,
                save_debug_snapshots=True,
                recording_dir=self.rec_dir,
                recording_retention_days=7.0,
            )
            img = np.full((120, 160, 3), 90, dtype=np.uint8)
            rel = save_debug_snapshot(self.rec_dir, source="desk_cam", activity="working", annotated_bgr=img)

            app = create_app(settings, db)
            client = TestClient(app)

            r_health = client.get("/api/health")
            self.assertFalse(r_health.json()["ram_only"])
            self.assertTrue(r_health.json()["recording_enabled"])

            r_list = client.get("/api/recordings")
            self.assertEqual(r_list.status_code, 200)
            self.assertEqual(r_list.json()["snapshot_count"], 1)

            r_media = client.get(f"/media/{rel}")
            self.assertEqual(r_media.status_code, 200)
            self.assertGreater(len(r_media.content), 100)

            # Path traversal attempt must fail (403 or 404)
            r_bad = client.get("/media/../../.env")
            self.assertIn(r_bad.status_code, (403, 404))

            # Live MJPEG stream returns valid multipart JPEG frames in mock mode
            r_live = client.get("/api/live.mjpeg?max_frames=2&fps=15")
            self.assertEqual(r_live.status_code, 200)
            self.assertIn("multipart/x-mixed-replace", r_live.headers["content-type"])
            self.assertIn(b"--frame\r\n", r_live.content)
            self.assertIn(b"\xff\xd8", r_live.content)

            # Live clip traversal blocked
            r_bad_clip = client.get("/api/live.mjpeg?clip=../../.env")
            self.assertIn(r_bad_clip.status_code, (403, 404))

            # Purge via API
            r_purge = client.post("/api/recordings/purge")
            self.assertEqual(r_purge.status_code, 200)
            self.assertEqual(r_purge.json()["deleted_files"], 1)
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
