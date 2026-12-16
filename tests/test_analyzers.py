"""Tests for RAM-only JPEG decoding, URL redaction, posture/MAR math, and poller smoothing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from scribewatcher.analyzers import ObservationResult
from scribewatcher.analyzers.cv import (
    POSE_CORE_MIN_VISIBILITY,
    classify_activity,
    compute_mouth_open_ratio,
    compute_posture_metrics,
    is_active_drinking,
    pose_core_visibility,
)
from scribewatcher.analyzers.vlm import parse_vlm_json
from scribewatcher.camera import SnapshotError, decode_jpeg_in_ram
from scribewatcher.config import Settings, redact_url
from scribewatcher.db import Database
from scribewatcher.poller import TrackerPoller


def _make_pose_landmarks(ear_x: float, ear_y: float, sh_y: float = 0.70) -> list[dict]:
    lms = [{"x": 0.5, "y": 0.5, "visibility": 0.9} for _ in range(15)]
    lms[0] = {"x": ear_x, "y": ear_y + 0.02, "visibility": 0.95}  # nose
    lms[7] = {"x": ear_x - 0.04, "y": ear_y, "visibility": 0.95}  # left ear
    lms[8] = {"x": ear_x + 0.04, "y": ear_y, "visibility": 0.95}  # right ear
    lms[11] = {"x": 0.40, "y": sh_y, "visibility": 0.95}  # left shoulder
    lms[12] = {"x": 0.60, "y": sh_y, "visibility": 0.95}  # right shoulder
    return lms


def _make_face_landmarks(lip_gap: float) -> list[dict]:
    lms = [{"x": 0.5, "y": 0.5, "visibility": 1.0} for _ in range(320)]
    lms[13] = {"x": 0.50, "y": 0.50 - lip_gap / 2.0, "visibility": 1.0}
    lms[14] = {"x": 0.50, "y": 0.50 + lip_gap / 2.0, "visibility": 1.0}
    lms[78] = {"x": 0.45, "y": 0.50, "visibility": 1.0}
    lms[308] = {"x": 0.55, "y": 0.50, "visibility": 1.0}
    return lms


class TestAnalyzersAndCamera(unittest.TestCase):
    def test_redact_url_hides_password(self) -> None:
        raw = "http://192.168.1.50/cgi-bin/api.cgi?cmd=Snap&channel=0&user=admin&password=SuperSecret123"
        redacted = redact_url(raw)
        self.assertNotIn("SuperSecret123", redacted)
        self.assertIn("password=***", redacted)

    def test_decode_jpeg_in_ram(self) -> None:
        img = np.zeros((64, 96, 3), dtype=np.uint8)
        img[:, :] = (40, 120, 200)
        ok, buf = cv2.imencode(".jpg", img)
        self.assertTrue(ok)
        decoded = decode_jpeg_in_ram(buf.tobytes())
        self.assertEqual(decoded.shape, (64, 96, 3))

        with self.assertRaises(SnapshotError):
            decode_jpeg_in_ram(b"not-a-jpeg")

    def test_posture_upright_vs_slouched(self) -> None:
        upright_score, upright_slouch, _, _ = compute_posture_metrics(
            _make_pose_landmarks(ear_x=0.50, ear_y=0.45)
        )
        slouched_score, slouched_angle, _, _ = compute_posture_metrics(
            _make_pose_landmarks(ear_x=0.68, ear_y=0.55)
        )
        self.assertIsNotNone(upright_score)
        self.assertIsNotNone(slouched_score)
        self.assertGreater(upright_score, 90.0)
        self.assertLess(slouched_score, upright_score - 30.0)
        self.assertGreater(slouched_angle, upright_slouch)

    def test_pose_only_presence_requires_credible_core_landmarks(self) -> None:
        # Real seated person (values measured from day and night-IR frames): >=0.98
        real = _make_pose_landmarks(ear_x=0.50, ear_y=0.45)
        self.assertGreaterEqual(pose_core_visibility(real), POSE_CORE_MIN_VISIBILITY)

        # Night-IR hallucination on a plate (measured 2026-12-15 19:39 frame):
        # nose visibility 0.306, most landmarks below 0.5 -> must fail the gate.
        fake = _make_pose_landmarks(ear_x=0.37, ear_y=0.95)
        fake[0] = {"x": 0.37, "y": 1.05, "visibility": 0.306}
        fake[11] = {"x": 0.30, "y": 0.99, "visibility": 0.45}
        fake[12] = {"x": 0.45, "y": 1.01, "visibility": 0.92}
        self.assertLess(pose_core_visibility(fake), POSE_CORE_MIN_VISIBILITY)

        # Degenerate input never passes the gate
        self.assertEqual(pose_core_visibility([]), 0.0)
        self.assertEqual(pose_core_visibility([{"x": 0.1, "y": 0.1}] * 15), 0.0)

    def test_posture_side_angle_does_not_explode_and_3d_world_slouch(self) -> None:
        # Side profile: left and right shoulders nearly overlap horizontally (sdx=0.01)
        side_lms = _make_pose_landmarks(ear_x=0.50, ear_y=0.45)
        side_lms[11] = {"x": 0.495, "y": 0.68, "visibility": 0.95}
        side_lms[12] = {"x": 0.505, "y": 0.72, "visibility": 0.95}
        score_side, slouch_side, _, _ = compute_posture_metrics(side_lms)
        self.assertGreater(score_side, 90.0)
        self.assertLess(slouch_side, 10.0)

        # 3D world landmarks: upright vs leaning forward along Z
        w_upright = [{"x": 0.0, "y": 0.0, "z": 0.0, "visibility": 0.95} for _ in range(15)]
        w_upright[7] = {"x": -0.07, "y": -0.30, "z": -0.02, "visibility": 0.95}
        w_upright[8] = {"x": 0.07, "y": -0.30, "z": -0.02, "visibility": 0.95}
        w_upright[11] = {"x": -0.18, "y": 0.0, "z": 0.0, "visibility": 0.95}
        w_upright[12] = {"x": 0.18, "y": 0.0, "z": 0.0, "visibility": 0.95}

        w_slouch = [dict(p) for p in w_upright]
        w_slouch[7]["z"] = -0.22
        w_slouch[8]["z"] = -0.22
        w_slouch[7]["y"] = -0.20
        w_slouch[8]["y"] = -0.20

        s_up, a_up, _, _ = compute_posture_metrics(side_lms, world_landmarks=w_upright)
        s_sl, a_sl, _, _ = compute_posture_metrics(side_lms, world_landmarks=w_slouch)
        self.assertGreater(s_up, 90.0)
        self.assertLess(s_sl, 55.0)
        self.assertGreater(a_sl, a_up + 20.0)

    def test_active_drinking_vs_background_bottle(self) -> None:
        head_roi = (500, 200, 700, 400)
        # Bottle sitting on a shelf across the room -> NOT drinking
        self.assertFalse(
            is_active_drinking([(50, 50, 110, 180)], head_roi, None, 1280, 720)
        )
        # Cup raised to chin/mouth -> drinking!
        self.assertTrue(
            is_active_drinking([(560, 340, 640, 440)], head_roi, None, 1280, 720)
        )

    def test_mouth_open_ratio(self) -> None:
        closed = compute_mouth_open_ratio(_make_face_landmarks(0.005))
        talking = compute_mouth_open_ratio(_make_face_landmarks(0.025))
        self.assertLess(closed, 0.10)
        self.assertGreater(talking, 0.20)

    def test_classify_activity_precedence(self) -> None:
        self.assertEqual(
            classify_activity(presence=False, phone_detected=True, talking_sustained=True),
            "away",
        )
        self.assertEqual(
            classify_activity(presence=True, phone_detected=True, talking_sustained=True),
            "phone",
        )
        self.assertEqual(
            classify_activity(presence=True, phone_detected=False, talking_sustained=True),
            "meeting",
        )
        self.assertEqual(
            classify_activity(presence=True, phone_detected=False, talking_sustained=False, head_yaw=65.0),
            "idle",
        )
        self.assertEqual(
            classify_activity(presence=True, phone_detected=False, talking_sustained=False, posture_score=85.0),
            "working",
        )

    def test_parse_vlm_json_handles_fenced_text(self) -> None:
        raw = '```json\n{"presence": true, "activity": "working", "summary": "Typing on laptop"}\n```'
        parsed = parse_vlm_json(raw)
        self.assertTrue(parsed["presence"])
        self.assertEqual(parsed["activity"], "working")

    def test_poller_mock_and_talking_streak_smoothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "poller.db")
            settings = Settings(analyzer_mode="mock", talking_window_size=3, talking_min_hits=2)

            class _FakeCV:
                name = "cv"

                def __init__(self) -> None:
                    self.calls = 0

                def analyze(self, frame_bgr, jpeg_bytes=None):
                    self.calls += 1
                    return ObservationResult(
                        presence=True,
                        activity="working",
                        posture_score=85.0,
                        talking_proxy=True,
                        analyzer="cv",
                    )

                def close(self) -> None:
                    pass

            poller = TrackerPoller(settings, db, analyzer=_FakeCV())
            first = poller.poll_once()
            second = poller.poll_once()
            # 1st single mouth-open stays "working"; 2nd consecutive hit promotes to "meeting"
            self.assertEqual(first.activity, "working")
            self.assertEqual(second.activity, "meeting")
            self.assertEqual(poller.status()["polls_completed"], 2)
            self.assertEqual(poller.status()["frames_saved_to_disk"], 0)
            poller.stop()
            db.close()

    def test_poller_posture_median_suppresses_single_frame_spike(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "posture.db")
            settings = Settings(analyzer_mode="mock")
            scores = iter([92.0, 4.0, 95.0])

            class _JitterCV:
                name = "cv"

                def analyze(self, frame_bgr, jpeg_bytes=None):
                    return ObservationResult(
                        presence=True,
                        activity="working",
                        posture_score=next(scores),
                        analyzer="cv",
                    )

                def close(self) -> None:
                    pass

            poller = TrackerPoller(settings, db, analyzer=_JitterCV())
            o1 = poller.poll_once()
            o2 = poller.poll_once()
            o3 = poller.poll_once()
            # PI-446: the stored row keeps the raw score (the sink derives above raw);
            # the median lives in meta and drives classification/live status only.
            self.assertEqual(o1.posture_score, 92.0)
            self.assertEqual(o2.posture_score, 4.0)
            self.assertEqual(o2.meta["smoothed_posture_score"], 48.0)
            # After 3 frames [92.0, 4.0, 95.0], the median suppresses the spike
            self.assertEqual(o3.posture_score, 95.0)
            self.assertEqual(o3.meta["smoothed_posture_score"], 92.0)
            poller.stop()
            db.close()


if __name__ == "__main__":
    unittest.main()
