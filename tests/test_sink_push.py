"""Tests for the scribe-sink outbox pusher: accepts-gating, watermark, serialization, pruning."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from scribewatcher.analyzers import ObservationResult
from scribewatcher.config import Settings
from scribewatcher.db import Database, to_utc_iso
from scribewatcher.sink import ARRAY_NAME, SinkPusher, serialize_observation

BASE_TS = datetime(2026, 12, 12, 15, 0, 0, tzinfo=timezone.utc)


def _insert_obs(db: Database, n: int = 1, *, start: datetime = BASE_TS, **overrides) -> list[int]:
    ids = []
    for i in range(n):
        fields = dict(
            presence=True,
            activity="working",
            confidence=0.91,
            posture_score=81.5,
            slouch_angle=14.0,
            head_yaw=4.0,
            head_pitch=8.0,
            talking_proxy=False,
            person_count=1,
            inference_ms=70.0,
            analyzer="cv",
        )
        fields.update(overrides)
        ids.append(db.insert_observation(ObservationResult(**fields), ts=start + timedelta(seconds=10 * i)))
    return ids


class TestSinkPusher(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Database(Path(self._tmp.name) / "sink.db")
        self.settings = Settings(sink_url="http://sink.test", sink_token="tok-123")
        self.requests: list[httpx.Request] = []

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    def _pusher(self, handler) -> SinkPusher:
        def recording_handler(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            return handler(request)

        client = httpx.Client(transport=httpx.MockTransport(recording_handler))
        return SinkPusher(self.settings, self.db, http_client=client)

    def test_laptop_and_scene_delta_metrics(self) -> None:
        # Detected: bool flag plus its confidence and the frame delta travel as metrics.
        _insert_obs(self.db, 1, laptop_detected=True, laptop_conf=0.42, scene_delta=0.0317)
        m = serialize_observation(self.db.get_observations_after_id(0)[0])["metrics"]
        self.assertIs(m["laptop_detected"], True)
        self.assertEqual(m["laptop_conf"], 0.42)
        self.assertEqual(m["scene_delta"], 0.0317)

        # Not detected / not measured: flag is False, numbers are absent keys, never null.
        _insert_obs(self.db, 1, start=BASE_TS + timedelta(hours=1))
        m2 = serialize_observation(self.db.get_observations_after_id(0)[1])["metrics"]
        self.assertIs(m2["laptop_detected"], False)
        self.assertNotIn("laptop_conf", m2)
        self.assertNotIn("scene_delta", m2)

    def test_serialization_matches_contract(self) -> None:
        # Old-style row: smoothed in the column, raw in meta; VLM supplies the drink type.
        _insert_obs(
            self.db,
            1,
            posture_score=80.0,
            meta={"raw_posture_score": 73.2, "smoothed_posture_score": 80.0},
            vlm_data={"drink_type": "coffee", "summary": "x"},
            talking_proxy=True,
        )
        row = self.db.get_observations_after_id(0)[0]
        out = serialize_observation(row)

        # Envelope: identity and provenance only; everything measured is in metrics.
        self.assertEqual(set(out), {"ts_ms", "source", "analyzer", "metrics"})
        self.assertEqual(out["ts_ms"], int(BASE_TS.timestamp() * 1000))
        self.assertGreater(out["ts_ms"], int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1000))
        self.assertEqual(out["source"], "desk_cam")
        self.assertTrue(out["analyzer"].startswith("cv scribewatcher-"))
        self.assertLessEqual(len(out["analyzer"]), 80)

        m = out["metrics"]
        self.assertEqual(m["posture_score"], 73.2)  # raw wins over the smoothed column
        self.assertEqual(m["drink_type"], "coffee")
        self.assertEqual(m["person_count"], 1)
        self.assertIs(m["talking_proxy"], True)
        self.assertNotIn("activity", m)  # verdicts stay local; the sink derives
        # Metrics obey the sink's generic constraint: no nulls, token-safe strings.
        self.assertTrue(all(v is not None for v in m.values()))
        for k, v in m.items():
            self.assertRegex(k, r"^[a-z][a-z0-9_]{0,39}$")
            if isinstance(v, str):
                self.assertRegex(v, r"^[a-z0-9_]{1,40}$")

    def test_untaken_measurements_are_absent_keys(self) -> None:
        _insert_obs(
            self.db,
            1,
            presence=False,
            activity="away",
            confidence=0.0,
            posture_score=None,
            slouch_angle=None,
            head_yaw=None,
            head_pitch=None,
            person_count=0,
        )
        m = serialize_observation(self.db.get_observations_after_id(0)[0])["metrics"]
        self.assertNotIn("posture_score", m)
        self.assertNotIn("slouch_angle", m)
        self.assertNotIn("drink_type", m)
        self.assertEqual(m["person_count"], 0)

    def test_source_forced_into_sink_pattern(self) -> None:
        # The sink refuses the whole batch on ^[a-z][a-z0-9_]{0,39}$ violations (PI-445),
        # so a free-form SOURCE_NAME must be normalized, never passed through.
        _insert_obs(self.db, 1)
        row = self.db.get_observations_after_id(0)[0]
        row["source"] = "Desk-Cam 2!"
        out = serialize_observation(row)
        self.assertRegex(out["source"], r"^[a-z][a-z0-9_]{0,39}$")
        self.assertEqual(out["source"], "desk_cam_2_")

    def test_old_sink_without_accepts_header_gets_no_rows(self) -> None:
        _insert_obs(self.db, 3)
        pusher = self._pusher(lambda req: httpx.Response(204))

        result = pusher.push_once()

        self.assertFalse(result["accepted"])
        self.assertEqual(result["pushed"], 0)
        self.assertEqual(pusher.watermark, 0)
        self.assertEqual(len(self.requests), 1)  # the probe only
        self.assertEqual(json.loads(self.requests[0].content), {ARRAY_NAME: []})

    def test_push_advances_watermark_only_on_accepted_2xx(self) -> None:
        ids = _insert_obs(self.db, 3)
        headers = {"X-Scribe-Sink-Accepts": f"health_records, {ARRAY_NAME}"}
        pusher = self._pusher(lambda req: httpx.Response(204, headers=headers))

        result = pusher.push_once()

        self.assertTrue(result["accepted"])
        self.assertEqual(result["pushed"], 3)
        self.assertEqual(pusher.watermark, ids[-1])
        batch = json.loads(self.requests[-1].content)[ARRAY_NAME]
        self.assertEqual(len(batch), 3)
        self.assertEqual([r["ts_ms"] for r in batch], sorted(r["ts_ms"] for r in batch))
        self.assertEqual(self.requests[-1].headers["Authorization"], "Bearer tok-123")

        # Nothing new: the next cycle pushes nothing and the watermark holds.
        result2 = pusher.push_once()
        self.assertEqual(result2["pushed"], 0)
        self.assertEqual(pusher.watermark, ids[-1])

    def test_server_error_does_not_advance_watermark(self) -> None:
        _insert_obs(self.db, 2)
        headers = {"X-Scribe-Sink-Accepts": ARRAY_NAME}

        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content)
            if payload[ARRAY_NAME]:  # the data batch fails; the empty probe succeeds
                return httpx.Response(500, json={"error": "boom"})
            return httpx.Response(204, headers=headers)

        pusher = self._pusher(handler)
        result = pusher.push_once()

        self.assertEqual(result["pushed"], 0)
        self.assertIn("500", result["error"])
        self.assertEqual(pusher.watermark, 0)
        self.assertEqual(pusher.status()["consecutive_errors"], 1)

        # Rows are still there for the retry.
        self.assertEqual(len(self.db.get_observations_after_id(0)), 2)

    def test_prune_deletes_only_pushed_and_old(self) -> None:
        old = datetime(2026, 11, 1, 12, 0, 0, tzinfo=timezone.utc)
        recent = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)
        id_old_pushed = _insert_obs(self.db, 1, start=old)[0]
        id_recent_pushed = _insert_obs(self.db, 1, start=recent)[0]
        id_old_unpushed = _insert_obs(self.db, 1, start=old + timedelta(hours=1))[0]

        cutoff = to_utc_iso(datetime(2026, 12, 1, tzinfo=timezone.utc))
        deleted = self.db.prune_pushed_observations(
            max_pushed_id=id_recent_pushed, before_utc_iso=cutoff
        )

        self.assertEqual(deleted, 1)
        remaining = {r["id"] for r in self.db.get_observations_after_id(0)}
        self.assertEqual(remaining, {id_recent_pushed, id_old_unpushed})
        self.assertNotIn(id_old_pushed, remaining)

    def test_422_poison_pill_isolated_without_blocking_valid_rows(self) -> None:
        ids = _insert_obs(self.db, 3)
        headers = {"X-Scribe-Sink-Accepts": ARRAY_NAME}
        bad_ts_ms = int((BASE_TS + timedelta(seconds=10)).timestamp() * 1000)

        def handler(request: httpx.Request) -> httpx.Response:
            batch = json.loads(request.content)[ARRAY_NAME]
            if any(row["ts_ms"] == bad_ts_ms for row in batch):
                return httpx.Response(422, json={"error": "bad row"})
            return httpx.Response(204, headers=headers)

        pusher = self._pusher(handler)
        result = pusher.push_once()

        self.assertEqual(result["pushed"], 2)
        self.assertEqual(result["quarantined"], 1)
        self.assertIsNone(result["error"])
        self.assertEqual(pusher.watermark, ids[-1])
        self.assertEqual(pusher.status()["quarantined_total"], 1)

    def test_wholesale_422_holds_watermark_and_quarantines_nothing(self) -> None:
        _insert_obs(self.db, 3)
        headers = {"X-Scribe-Sink-Accepts": ARRAY_NAME}

        def handler(request: httpx.Request) -> httpx.Response:
            batch = json.loads(request.content)[ARRAY_NAME]
            if batch:
                return httpx.Response(422, json={"error": "schema mismatch"})
            return httpx.Response(204, headers=headers)

        pusher = self._pusher(handler)
        result = pusher.push_once()

        self.assertEqual(result["pushed"], 0)
        self.assertEqual(result["quarantined"], 0)
        self.assertIn("holding", result["error"])
        self.assertEqual(pusher.watermark, 0)
        self.assertEqual(len(self.db.get_observations_after_id(0)), 3)

    def test_single_row_422_is_held_not_discarded(self) -> None:
        _insert_obs(self.db, 1)
        headers = {"X-Scribe-Sink-Accepts": ARRAY_NAME}

        def handler(request: httpx.Request) -> httpx.Response:
            batch = json.loads(request.content)[ARRAY_NAME]
            if batch:
                return httpx.Response(400, json={"error": "proxy hiccup"})
            return httpx.Response(204, headers=headers)

        pusher = self._pusher(handler)
        result = pusher.push_once()

        self.assertEqual(result["quarantined"], 0)
        self.assertEqual(pusher.watermark, 0)
        self.assertEqual(len(self.db.get_observations_after_id(0)), 1)

    def test_401_auth_error_does_not_quarantine_or_advance_watermark(self) -> None:
        _insert_obs(self.db, 2)
        headers = {"X-Scribe-Sink-Accepts": ARRAY_NAME}

        def handler(request: httpx.Request) -> httpx.Response:
            batch = json.loads(request.content)[ARRAY_NAME]
            if batch:
                return httpx.Response(401, json={"error": "invalid token"})
            return httpx.Response(204, headers=headers)

        pusher = self._pusher(handler)
        result = pusher.push_once()

        self.assertEqual(result["pushed"], 0)
        self.assertEqual(result["quarantined"], 0)
        self.assertIn("401", result["error"])
        self.assertEqual(pusher.watermark, 0)

    def test_disabled_without_config(self) -> None:
        pusher = SinkPusher(Settings(), self.db)
        self.assertFalse(pusher.enabled)
        pusher.start()  # must be a no-op
        self.assertFalse(pusher.status()["running"])
        pusher.stop()


if __name__ == "__main__":
    unittest.main()
