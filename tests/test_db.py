"""Tests for SQLite persistence, NFC duplicate-tap debounce, and daily timeline analytics."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from scribewatcher.analyzers import ObservationResult
from scribewatcher.db import Database, seed_demo_day


class TestDatabase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Database(Path(self._tmp.name) / "test.db")

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    def test_insert_and_timeline_summary(self) -> None:
        base = datetime(2026, 12, 12, 14, 0, 0, tzinfo=timezone.utc)  # 09:00 EST (-300)
        self.db.insert_observation(
            ObservationResult(
                presence=True,
                activity="working",
                confidence=0.95,
                posture_score=86.0,
                cup_detected=True,
                inference_ms=64.2,
                analyzer="cv",
            ),
            ts=base,
        )
        self.db.insert_observation(
            ObservationResult(
                presence=True,
                activity="working",
                confidence=0.94,
                posture_score=82.0,
                inference_ms=61.0,
                analyzer="cv",
            ),
            ts=base + timedelta(seconds=10),
        )
        self.db.insert_observation(
            ObservationResult(
                presence=True,
                activity="phone",
                confidence=0.90,
                posture_score=60.0,
                phone_detected=True,
                inference_ms=68.0,
                analyzer="cv",
            ),
            ts=base + timedelta(seconds=20),
        )

        tl = self.db.get_day_timeline(
            "2026-12-12",
            tz_offset_minutes=-300,
            default_step_seconds=10.0,
            max_gap_seconds=60.0,
        )
        self.assertEqual(tl["summary"]["total_observations"], 3)
        self.assertEqual(tl["summary"]["activity_seconds"]["working"], 20.0)
        self.assertEqual(tl["summary"]["activity_seconds"]["phone"], 10.0)
        self.assertEqual(tl["summary"]["phone_hits"], 1)
        self.assertEqual(tl["summary"]["cup_hits"], 1)
        self.assertAlmostEqual(tl["summary"]["avg_posture_score"], 76.0, places=1)
        self.assertEqual(len(tl["segments"]), 2)
        self.assertEqual(tl["segments"][0]["activity"], "working")
        self.assertEqual(tl["segments"][0]["duration_seconds"], 20.0)
        self.assertEqual(tl["segments"][1]["activity"], "phone")

    def test_timeline_prefers_smoothed_posture_over_raw_column(self) -> None:
        base = datetime(2026, 12, 12, 15, 0, 0, tzinfo=timezone.utc)
        self.db.insert_observation(
            ObservationResult(
                presence=True,
                activity="working",
                posture_score=4.0,  # raw single-frame spike stored for sink
                meta={"smoothed_posture_score": 88.0},
                analyzer="cv",
            ),
            ts=base,
        )
        tl = self.db.get_day_timeline("2026-12-12", tz_offset_minutes=-300)
        self.assertEqual(tl["summary"]["avg_posture_score"], 88.0)
        self.assertEqual(tl["posture_series"][0]["posture_score"], 88.0)
        # Raw value remains untouched in the stored row for scribe-sink
        raw_row = self.db.get_observations_after_id(0)[0]
        self.assertEqual(raw_row["posture_score"], 4.0)

    def test_event_debounce_and_force(self) -> None:
        t0 = datetime(2026, 12, 12, 13, 30, 0, tzinfo=timezone.utc)
        r1 = self.db.record_event(name="5mg pill", debounce_seconds=300, ts=t0)
        self.assertEqual(r1["status"], "recorded")
        self.assertFalse(r1["duplicate"])

        # Accidental double tap 12 seconds later (case-insensitive)
        r2 = self.db.record_event(
            name="  5MG   pill ",
            debounce_seconds=300,
            ts=t0 + timedelta(seconds=12),
        )
        self.assertEqual(r2["status"], "debounced")
        self.assertTrue(r2["duplicate"])
        self.assertEqual(r2["seconds_since_last"], 12.0)

        # Different med is NOT debounced
        r3 = self.db.record_event(
            name="creatine 5g",
            category="supplement",
            debounce_seconds=300,
            ts=t0 + timedelta(seconds=15),
        )
        self.assertEqual(r3["status"], "recorded")
        self.assertFalse(r3["duplicate"])

        # Force override records even inside debounce window
        r4 = self.db.record_event(
            name="5mg pill",
            debounce_seconds=300,
            force=True,
            ts=t0 + timedelta(seconds=20),
        )
        self.assertEqual(r4["status"], "recorded")

        # After debounce window passes, records normally again
        r5 = self.db.record_event(
            name="5mg pill",
            debounce_seconds=300,
            ts=t0 + timedelta(seconds=350),
        )
        self.assertEqual(r5["status"], "recorded")

    def test_seed_demo_day(self) -> None:
        counts = seed_demo_day(self.db, date_str="2026-12-12", tz_offset_minutes=-300)
        self.assertGreater(counts["observations"], 200)
        self.assertEqual(counts["events"], 4)
        tl = self.db.get_day_timeline("2026-12-12", tz_offset_minutes=-300, default_step_seconds=60.0)
        self.assertGreater(tl["summary"]["activity_seconds"]["working"], 3600)
        self.assertEqual(len(tl["events"]), 4)


if __name__ == "__main__":
    unittest.main()
