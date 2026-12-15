"""Runtime switches: the few settings the dashboard panel may change without a restart.

Each switch has an effective value from one of three sources: the code default,
.env, or a panel override persisted to settings-overrides.json. The poller and
sink pusher read the effective value every cycle, so a change applies from the
next poll/push. Only the switches listed here are exposed, never secrets.
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scribewatcher.config import Settings

logger = logging.getLogger("scribewatcher.runtime")


@dataclass(frozen=True)
class Switch:
    key: str
    attr: str  # Settings attribute holding the default/.env value
    env: str  # environment variable that sets it in .env
    kind: type  # bool or float
    note: str
    min: float | None = None
    max: float | None = None


SWITCHES: dict[str, Switch] = {
    s.key: s
    for s in (
        Switch(
            "tuning",
            "save_debug_snapshots",
            "SAVE_DEBUG_SNAPSHOTS",
            bool,
            "Tuning mode: saves annotated debug snapshots to disk (leaves RAM-only mode).",
        ),
        Switch(
            "poll_interval_seconds",
            "poll_interval_seconds",
            "POLL_INTERVAL_SECONDS",
            float,
            "Seconds between camera polls.",
            min=3,
            max=60,
        ),
        Switch(
            "sink_push_interval_seconds",
            "sink_push_interval_seconds",
            "SINK_PUSH_INTERVAL_SECONDS",
            float,
            "Seconds between scribe-sink pushes (backoff still applies after errors).",
            min=30,
            max=900,
        ),
    )
}

class SettingError(ValueError):
    """A rejected write; the message names the key."""


def validate(key: Any, value: Any) -> bool | float:
    """Return the normalized value for a switch, or raise SettingError naming the key."""
    switch = SWITCHES.get(key) if isinstance(key, str) else None
    if switch is None:
        raise SettingError(f"unknown setting {key!r}")
    if switch.kind is bool:
        if not isinstance(value, bool):
            raise SettingError(f"{key} must be true or false")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SettingError(f"{key} must be a number")
    if not (switch.min <= value <= switch.max):
        raise SettingError(f"{key} must be between {switch.min:g} and {switch.max:g}")
    return float(value)


class RuntimeSettings:
    """Thread-safe effective values for SWITCHES; panel overrides persist to overrides_path."""

    def __init__(self, settings: Settings, overrides_path: Path | None) -> None:
        self.overrides_path = Path(overrides_path) if overrides_path is not None else None
        self._lock = threading.Lock()
        # Captured once: the poller writes effective values back onto Settings.
        self._base = {k: getattr(settings, s.attr) for k, s in SWITCHES.items()}
        self._base_source = {
            k: ".env" if s.env in settings.env_keys else "default" for k, s in SWITCHES.items()
        }
        self._overrides: dict[str, bool | float] = {}

    def load(self) -> None:
        """Read persisted overrides; entries that no longer validate are dropped with a warning."""
        if self.overrides_path is None or not self.overrides_path.is_file():
            return
        try:
            raw = json.loads(self.overrides_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Ignoring unreadable settings overrides file: %s", exc)
            return
        if not isinstance(raw, dict):
            logger.warning("Ignoring settings overrides file: not a JSON object")
            return
        loaded: dict[str, bool | float] = {}
        for key, value in raw.items():
            try:
                loaded[key] = validate(key, value)
            except SettingError as exc:
                logger.warning("Ignoring settings override: %s", exc)
        with self._lock:
            self._overrides = loaded
        if loaded:
            logger.info("Loaded panel overrides: %s", ", ".join(sorted(loaded)))

    def get(self, key: str) -> Any:
        with self._lock:
            if key in self._overrides:
                return self._overrides[key]
            return self._base[key]

    def switches(self) -> list[dict[str, Any]]:
        with self._lock:
            overrides = dict(self._overrides)
        out = []
        for key, switch in SWITCHES.items():
            if key in overrides:
                value, source = overrides[key], "panel"
            else:
                value, source = self._base[key], self._base_source[key]
            entry: dict[str, Any] = {"key": key, "value": value, "source": source}
            if switch.kind is not bool:
                entry["min"] = switch.min
                entry["max"] = switch.max
            entry["note"] = switch.note
            out.append(entry)
        return out

    def set(self, key: Any, value: Any) -> None:
        normalized = validate(key, value)
        with self._lock:
            updated = dict(self._overrides)
            updated[key] = normalized
            self._persist(updated)
            self._overrides = updated

    def reset(self, key: Any) -> None:
        if not isinstance(key, str) or key not in SWITCHES:
            raise SettingError(f"unknown setting {key!r}")
        with self._lock:
            updated = {k: v for k, v in self._overrides.items() if k != key}
            self._persist(updated)
            self._overrides = updated

    def _persist(self, overrides: dict[str, bool | float]) -> None:
        if self.overrides_path is None:
            return
        self.overrides_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(
            prefix=".settings-overrides-", suffix=".tmp", dir=self.overrides_path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(overrides, fh, indent=2, sort_keys=True)
            os.replace(tmp, self.overrides_path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
