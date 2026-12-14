"""POLL_SOURCE=rtsp: the poller grabs frames from the RTSP sub-stream instead of Snap CGI."""

import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from scribewatcher.camera import SnapshotError
from scribewatcher.config import Settings, _env_choice
from scribewatcher.db import Database
from scribewatcher.poller import TrackerPoller


class _StubGrabber:
    instances: list["_StubGrabber"] = []

    def __init__(self, source: str) -> None:
        self.source = source
        self.started = False
        self.stopped = False
        self.frame: np.ndarray | None = np.zeros((36, 64, 3), dtype=np.uint8)
        _StubGrabber.instances.append(self)

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def get_latest(self, last_seq: int):
        if self.frame is None:
            return None, last_seq, "stub: stream down"
        return self.frame, last_seq + 1, None


class _StubAnalyzer:
    name = "cv"

    def analyze(self, frame_bgr, jpeg_bytes):
        from scribewatcher.analyzers import ObservationResult

        assert frame_bgr is not None, "rtsp path must hand the analyzer a decoded frame"
        assert jpeg_bytes and jpeg_bytes[:2] == b"\xff\xd8", "and a real in-RAM JPEG"
        return ObservationResult(
            analyzer="cv", presence=True, person_count=1, activity="working"
        )

    def close(self) -> None:
        pass


def _settings(tmp: str) -> Settings:
    return Settings(
        analyzer_mode="cv",
        poll_source="rtsp",
        camera_host="203.0.113.9",
        camera_user="u",
        camera_password="p",
    )


class RtspPollSourceTests(unittest.TestCase):
    def setUp(self) -> None:
        _StubGrabber.instances.clear()
        self._tmp = tempfile.TemporaryDirectory()
        self.settings = _settings(self._tmp.name)
        self.db = Database(os.path.join(self._tmp.name, "t.db"))

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    def test_poll_once_stores_a_row_from_an_rtsp_frame(self) -> None:
        poller = TrackerPoller(self.settings, self.db, analyzer=_StubAnalyzer())
        with mock.patch("scribewatcher.live._LatestFrameGrabber", _StubGrabber):
            obs = poller.poll_once()
        self.assertTrue(obs.presence)
        grabber = _StubGrabber.instances[0]
        self.assertTrue(grabber.started)
        self.assertIn("h264Preview_01_sub", grabber.source)
        self.assertEqual(len(self.db.get_observations_after_id(0)), 1)
        poller.stop()
        self.assertTrue(grabber.stopped)

    def test_dead_stream_raises_and_tears_down_for_reconnect(self) -> None:
        poller = TrackerPoller(self.settings, self.db, analyzer=_StubAnalyzer())
        with mock.patch("scribewatcher.live._LatestFrameGrabber", _StubGrabber):
            _StubGrabber.frame = None  # class default stays; set instance after creation
            with mock.patch.object(
                _StubGrabber, "get_latest", lambda self, s: (None, s, "stub: stream down")
            ):
                poller._stop_event.set()  # make the 8s wait return immediately
                with self.assertRaises(SnapshotError):
                    poller.poll_once()
        self.assertIsNone(poller._rtsp_grabber)
        self.assertTrue(_StubGrabber.instances[0].stopped)

    def test_env_choice_rejects_unknown_source(self) -> None:
        with mock.patch.dict(os.environ, {"POLL_SOURCE": "webcam"}):
            with self.assertRaises(ValueError):
                _env_choice("POLL_SOURCE", "snapshot", {"snapshot", "rtsp"})


if __name__ == "__main__":
    unittest.main()
