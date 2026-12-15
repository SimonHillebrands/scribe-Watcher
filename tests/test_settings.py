"""Runtime settings tests: /api/settings contract, persistence, source attribution, live application."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from starlette.testclient import TestClient

from scribewatcher.config import Settings
from scribewatcher.db import Database
from scribewatcher.poller import TrackerPoller
from scribewatcher.runtime import RuntimeSettings, SettingError
from scribewatcher.server import create_app
from scribewatcher.sink import SinkPusher

TOKEN = "unit-test-api-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _by_key(switches: list[dict]) -> dict[str, dict]:
    return {s["key"]: s for s in switches}


class _TempDirCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.overrides = self.tmp / "settings-overrides.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()


class TestRuntimeSettings(_TempDirCase):
    def test_source_attribution_default_env_panel(self) -> None:
        env = {"POLL_INTERVAL_SECONDS": "12", "SAVE_DEBUG_SNAPSHOTS": "", "SINK_PUSH_INTERVAL_SECONDS": ""}
        with mock.patch.dict(os.environ, env), mock.patch("scribewatcher.config.load_dotenv"):
            settings = Settings.from_env()
        rt = RuntimeSettings(settings, self.overrides)
        sw = _by_key(rt.switches())
        self.assertEqual((sw["poll_interval_seconds"]["value"], sw["poll_interval_seconds"]["source"]), (12.0, ".env"))
        self.assertEqual((sw["tuning"]["value"], sw["tuning"]["source"]), (False, "default"))
        self.assertEqual(sw["sink_push_interval_seconds"]["source"], "default")

        rt.set("sink_push_interval_seconds", 300)
        sw = _by_key(rt.switches())
        self.assertEqual((sw["sink_push_interval_seconds"]["value"], sw["sink_push_interval_seconds"]["source"]), (300.0, "panel"))

        rt.reset("sink_push_interval_seconds")
        sw = _by_key(rt.switches())
        self.assertEqual((sw["sink_push_interval_seconds"]["value"], sw["sink_push_interval_seconds"]["source"]), (120.0, "default"))

    def test_shape_has_bounds_only_for_numbers(self) -> None:
        rt = RuntimeSettings(Settings(), self.overrides)
        sw = _by_key(rt.switches())
        self.assertEqual(list(sw), ["tuning", "poll_interval_seconds", "sink_push_interval_seconds"])
        self.assertNotIn("min", sw["tuning"])
        self.assertEqual((sw["poll_interval_seconds"]["min"], sw["poll_interval_seconds"]["max"]), (3, 60))
        self.assertEqual((sw["sink_push_interval_seconds"]["min"], sw["sink_push_interval_seconds"]["max"]), (30, 900))
        for s in sw.values():
            self.assertTrue(s["note"])

    def test_validation_rejects_and_changes_nothing(self) -> None:
        rt = RuntimeSettings(Settings(), self.overrides)
        for key, value in (
            ("tuning", 1),
            ("tuning", "true"),
            ("poll_interval_seconds", True),
            ("poll_interval_seconds", "7"),
            ("poll_interval_seconds", 2.9),
            ("poll_interval_seconds", 61),
            ("sink_push_interval_seconds", 29),
            ("sink_push_interval_seconds", float("nan")),
            ("camera_password", "x"),
        ):
            with self.assertRaises(SettingError) as ctx:
                rt.set(key, value)
            self.assertIn(key, str(ctx.exception))
        self.assertFalse(self.overrides.exists())
        self.assertTrue(all(s["source"] == "default" for s in rt.switches()))

    def test_persists_atomically_and_reloads(self) -> None:
        rt = RuntimeSettings(Settings(), self.overrides)
        rt.set("tuning", True)
        rt.set("poll_interval_seconds", 15)
        self.assertEqual(json.loads(self.overrides.read_text()), {"poll_interval_seconds": 15.0, "tuning": True})
        self.assertEqual([p.name for p in self.tmp.iterdir()], ["settings-overrides.json"])

        fresh = RuntimeSettings(Settings(), self.overrides)
        fresh.load()
        self.assertIs(fresh.get("tuning"), True)
        self.assertEqual(fresh.get("poll_interval_seconds"), 15.0)

    def test_load_drops_invalid_entries(self) -> None:
        self.overrides.write_text(json.dumps({"poll_interval_seconds": 999, "tuning": True, "bogus": 1}))
        rt = RuntimeSettings(Settings(), self.overrides)
        rt.load()
        self.assertIs(rt.get("tuning"), True)
        self.assertEqual(rt.get("poll_interval_seconds"), 7.0)

    def test_poller_picks_up_changes_next_cycle(self) -> None:
        settings = Settings(analyzer_mode="mock", poll_interval_seconds=7.0)
        db = Database(self.tmp / "rt.db")
        rt = RuntimeSettings(settings, self.overrides)
        poller = TrackerPoller(settings, db, runtime=rt)
        try:
            poller.poll_once()
            self.assertEqual(poller.current_interval(), 7.0)
            self.assertFalse(settings.save_debug_snapshots)

            rt.set("poll_interval_seconds", 3)
            rt.set("tuning", True)
            self.assertEqual(poller.current_interval(), 3.0)
            poller.poll_once()
            self.assertTrue(settings.save_debug_snapshots)
            self.assertEqual(poller.status()["poll_interval_seconds"], 3.0)
            self.assertFalse(poller.status()["ram_only"])

            rt.reset("tuning")
            rt.reset("poll_interval_seconds")
            poller.poll_once()
            self.assertFalse(settings.save_debug_snapshots)
            self.assertEqual(poller.status()["poll_interval_seconds"], 7.0)
        finally:
            poller.stop()
            db.close()

    def test_sink_pusher_reads_interval_each_cycle(self) -> None:
        settings = Settings(sink_push_interval_seconds=120.0)
        db = Database(self.tmp / "sink.db")
        rt = RuntimeSettings(settings, self.overrides)
        pusher = SinkPusher(settings, db, runtime=rt)
        try:
            self.assertEqual(pusher.current_interval(), 120.0)
            rt.set("sink_push_interval_seconds", 45)
            self.assertEqual(pusher.current_interval(), 45.0)
        finally:
            db.close()


class TestSettingsAPI(_TempDirCase):
    def setUp(self) -> None:
        super().setUp()
        self.db = Database(self.tmp / "api.db")
        self.settings = Settings(
            analyzer_mode="mock",
            api_token=TOKEN,
            camera_password="cam-secret",
            sink_token="sink-secret",
            sink_url="http://sink.invalid",
            settings_overrides_path=self.overrides,
        )
        self.runtime = RuntimeSettings(self.settings, self.overrides)
        self.client = TestClient(create_app(self.settings, self.db, runtime=self.runtime))

    def tearDown(self) -> None:
        self.db.close()
        super().tearDown()

    def test_get_is_open_and_leaks_nothing(self) -> None:
        r = self.client.get("/api/settings")
        self.assertEqual(r.status_code, 200)
        keys = [s["key"] for s in r.json()["switches"]]
        self.assertEqual(keys, ["tuning", "poll_interval_seconds", "sink_push_interval_seconds"])
        for secret in (TOKEN, "cam-secret", "sink-secret", "sink.invalid"):
            self.assertNotIn(secret, r.text)

    def test_post_requires_bearer_token(self) -> None:
        body = {"action": "set", "key": "tuning", "value": True}
        self.assertEqual(self.client.post("/api/settings", json=body).status_code, 401)
        self.assertEqual(
            self.client.post("/api/settings", json=body, headers={"Authorization": "Bearer nope"}).status_code,
            401,
        )
        # The looser /event-style credentials don't count here.
        self.assertEqual(
            self.client.post("/api/settings", json=body, headers={"X-API-Key": TOKEN}).status_code, 401
        )
        self.assertEqual(self.client.post(f"/api/settings?token={TOKEN}", json=body).status_code, 401)
        self.assertFalse(self.overrides.exists())

    def test_set_and_reset_round_trip(self) -> None:
        r = self.client.post(
            "/api/settings", json={"action": "set", "key": "poll_interval_seconds", "value": 20}, headers=AUTH
        )
        self.assertEqual(r.status_code, 200)
        sw = _by_key(r.json()["switches"])
        self.assertEqual((sw["poll_interval_seconds"]["value"], sw["poll_interval_seconds"]["source"]), (20.0, "panel"))
        self.assertEqual(self.runtime.get("poll_interval_seconds"), 20.0)
        self.assertEqual(json.loads(self.overrides.read_text()), {"poll_interval_seconds": 20.0})
        self.assertEqual(_by_key(self.client.get("/api/settings").json()["switches"])["poll_interval_seconds"]["source"], "panel")

        r = self.client.post("/api/settings", json={"action": "reset", "key": "poll_interval_seconds"}, headers=AUTH)
        self.assertEqual(r.status_code, 200)
        sw = _by_key(r.json()["switches"])
        self.assertEqual((sw["poll_interval_seconds"]["value"], sw["poll_interval_seconds"]["source"]), (7.0, "default"))
        self.assertEqual(json.loads(self.overrides.read_text()), {})

    def test_bad_writes_answer_400_naming_the_key(self) -> None:
        cases = [
            ({"action": "set", "key": "nope", "value": 1}, "nope"),
            ({"action": "set", "key": "tuning", "value": "yes"}, "tuning"),
            ({"action": "set", "key": "tuning"}, "tuning"),
            ({"action": "set", "key": "poll_interval_seconds", "value": 1}, "poll_interval_seconds"),
            ({"action": "set", "key": "sink_push_interval_seconds", "value": 901}, "sink_push_interval_seconds"),
            ({"action": "reset", "key": "camera_password"}, "camera_password"),
        ]
        for body, key in cases:
            r = self.client.post("/api/settings", json=body, headers=AUTH)
            self.assertEqual(r.status_code, 400, body)
            self.assertIn(key, r.json()["error"])
        self.assertEqual(self.client.post("/api/settings", json={"action": "flip", "key": "tuning"}, headers=AUTH).status_code, 400)
        self.assertEqual(self.client.post("/api/settings", content=b"{not json", headers=AUTH).status_code, 400)
        self.assertEqual(self.client.post("/api/settings", json=[1], headers=AUTH).status_code, 400)
        self.assertFalse(self.overrides.exists())
        self.assertTrue(all(s["source"] == "default" for s in self.client.get("/api/settings").json()["switches"]))

    def test_unset_token_means_503(self) -> None:
        open_settings = Settings(analyzer_mode="mock", api_token="", settings_overrides_path=self.overrides)
        client = TestClient(create_app(open_settings, self.db, runtime=RuntimeSettings(open_settings, self.overrides)))
        r = client.post("/api/settings", json={"action": "set", "key": "tuning", "value": True}, headers=AUTH)
        self.assertEqual(r.status_code, 503)
        self.assertEqual(r.json()["error"], "no token configured")
        self.assertEqual(client.get("/api/settings").status_code, 200)
        self.assertFalse(self.overrides.exists())


if __name__ == "__main__":
    unittest.main()
