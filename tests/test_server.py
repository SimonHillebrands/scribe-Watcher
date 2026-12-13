"""API and dashboard tests using Starlette TestClient."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from starlette.testclient import TestClient

from scribewatcher.config import Settings
from scribewatcher.db import Database, seed_demo_day
from scribewatcher.poller import TrackerPoller
from scribewatcher.server import create_app


class TestServerAPI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Database(Path(self._tmp.name) / "api.db")
        self.settings = Settings(
            analyzer_mode="mock",
            event_debounce_seconds=300,
            api_token="",
        )
        self.poller = TrackerPoller(self.settings, self.db)
        self.app = create_app(self.settings, self.db, poller=self.poller, auto_start_poller=False)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.poller.stop()
        self.db.close()
        self._tmp.cleanup()

    def test_health_status_and_dashboard_html(self) -> None:
        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertTrue(r_health.json()["ram_only"])
        self.assertEqual(r_health.json()["frames_saved_to_disk"], 0)

        r_home = self.client.get("/")
        self.assertEqual(r_home.status_code, 200)
        self.assertIn("ScribeWatcher", r_home.text)
        self.assertIn("RAM-ONLY", r_home.text)

        r_status = self.client.get("/api/status")
        self.assertEqual(r_status.status_code, 200)
        self.assertIn("5mg pill", r_status.json()["known_meds"])

    def test_nfc_event_endpoint_and_debounce(self) -> None:
        r1 = self.client.post("/event", json={"name": "5mg pill", "source": "nfc"})
        self.assertEqual(r1.status_code, 201)
        body1 = r1.json()
        self.assertEqual(body1["status"], "recorded")
        self.assertEqual(body1["event"]["category"], "med")

        # Duplicate tap returns 200 + debounced
        r2 = self.client.post("/event", json={"name": "5mg pill", "source": "nfc"})
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json()["status"], "debounced")
        self.assertTrue(r2.json()["duplicate"])

        # Supplement auto-category inference
        r3 = self.client.post("/event", json={"name": "creatine 5g", "source": "nfc"})
        self.assertEqual(r3.status_code, 201)
        self.assertEqual(r3.json()["event"]["category"], "supplement")

        # Delete event works
        evt_id = body1["event"]["id"]
        r_del = self.client.delete(f"/api/events/{evt_id}")
        self.assertEqual(r_del.status_code, 200)
        self.assertTrue(r_del.json()["deleted"])

    def test_api_token_protection(self) -> None:
        secured_settings = Settings(analyzer_mode="mock", api_token="secret-xyz")
        app = create_app(secured_settings, self.db)
        client = TestClient(app)

        r_no_key = client.post("/event", json={"name": "melatonin"})
        self.assertEqual(r_no_key.status_code, 401)

        r_ok = client.post(
            "/event",
            json={"name": "melatonin"},
            headers={"X-API-Key": "secret-xyz"},
        )
        self.assertEqual(r_ok.status_code, 201)

    def test_timeline_and_csv_export(self) -> None:
        seed_demo_day(self.db, date_str="2026-12-12", tz_offset_minutes=-300)

        r_tl = self.client.get("/api/timeline?date=2026-12-12&tz_offset=-300")
        self.assertEqual(r_tl.status_code, 200)
        data = r_tl.json()
        self.assertGreater(len(data["segments"]), 5)
        self.assertEqual(len(data["events"]), 4)

        r_csv = self.client.get("/api/export?date=2026-12-12&tz_offset=-300&format=csv")
        self.assertEqual(r_csv.status_code, 200)
        self.assertIn("text/csv", r_csv.headers["content-type"])
        self.assertIn("ts,source,presence,activity", r_csv.text)


if __name__ == "__main__":
    unittest.main()
