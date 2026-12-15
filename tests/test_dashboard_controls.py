"""The dashboard carries STOP/RESTART keys wired to the supervisor, and no START key."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from starlette.testclient import TestClient

from scribewatcher.config import Settings
from scribewatcher.db import Database
from scribewatcher.server import create_app


class TestDashboardControls(unittest.TestCase):
    def test_stop_and_restart_keys_call_supervisor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "dash.db")
            try:
                settings = Settings(analyzer_mode="mock", api_token="unit-test-api-token")
                page = TestClient(create_app(settings, db)).get("/").text
            finally:
                db.close()
        self.assertIn('id="svcStopBtn"', page)
        self.assertIn('id="svcRestartBtn"', page)
        self.assertNotIn('id="svcStartBtn"', page)
        self.assertIn(":8766/control", page)
        self.assertIn('name: "scribewatcher"', page)
        self.assertNotIn("unit-test-api-token", page)


if __name__ == "__main__":
    unittest.main()
