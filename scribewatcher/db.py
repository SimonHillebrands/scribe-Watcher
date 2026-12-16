"""SQLite persistence (WAL mode) for observations and NFC med/supplement events."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from scribewatcher.analyzers import ObservationResult

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'desk_cam',
    presence INTEGER NOT NULL,
    activity TEXT NOT NULL,
    confidence REAL,
    posture_score REAL,
    slouch_angle REAL,
    head_yaw REAL,
    head_pitch REAL,
    phone_detected INTEGER NOT NULL DEFAULT 0,
    cup_detected INTEGER NOT NULL DEFAULT 0,
    laptop_detected INTEGER NOT NULL DEFAULT 0,
    laptop_conf REAL,
    scene_delta REAL,
    drinking_detected INTEGER NOT NULL DEFAULT 0,
    talking_proxy INTEGER NOT NULL DEFAULT 0,
    mouth_open_ratio REAL,
    person_count INTEGER NOT NULL DEFAULT 0,
    inference_ms REAL,
    analyzer TEXT NOT NULL DEFAULT 'cv',
    vlm_json TEXT,
    meta_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_observations_ts ON observations(ts);
CREATE INDEX IF NOT EXISTS idx_observations_source_ts ON observations(source, ts);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'med',
    name TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'nfc',
    notes TEXT NOT NULL DEFAULT '',
    meta_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);
CREATE INDEX IF NOT EXISTS idx_events_cat_name_ts ON events(category, name, ts);

CREATE TABLE IF NOT EXISTS sync_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def to_utc_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc_iso(ts: str) -> datetime:
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def local_day_bounds_utc(date_str: str, tz_offset_minutes: int = 0) -> tuple[str, str]:
    """Return (start_utc_iso, end_utc_iso) for a local calendar date.

    tz_offset_minutes follows standard UTC offset sign (e.g., EST UTC-5 = -300).
    """
    local_midnight = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    offset = timedelta(minutes=tz_offset_minutes)
    start_utc = local_midnight - offset
    end_utc = start_utc + timedelta(days=1)
    return to_utc_iso(start_utc), to_utc_iso(end_utc)


class Database:
    """Thread-safe SQLite store (WAL mode) shared by the poller, NFC webhook, and dashboard."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self.db_path,
            timeout=15.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.executescript(_SCHEMA_SQL)
            # Safe additive migration for existing DBs created before drinking_detected
            cols = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(observations)").fetchall()
            }
            if "drinking_detected" not in cols:
                self._conn.execute(
                    "ALTER TABLE observations ADD COLUMN drinking_detected INTEGER NOT NULL DEFAULT 0"
                )
            for col, decl in (
                ("laptop_detected", "INTEGER NOT NULL DEFAULT 0"),
                ("laptop_conf", "REAL"),
                ("scene_delta", "REAL"),
            ):
                if col not in cols:
                    self._conn.execute(f"ALTER TABLE observations ADD COLUMN {col} {decl}")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def insert_observation(
        self,
        obs: ObservationResult,
        *,
        source: str = "desk_cam",
        ts: datetime | str | None = None,
    ) -> int:
        ts_str = (
            to_utc_iso(utc_now())
            if ts is None
            else (to_utc_iso(ts) if isinstance(ts, datetime) else to_utc_iso(parse_utc_iso(ts)))
        )
        vlm_json = json.dumps(obs.vlm_data, ensure_ascii=False) if obs.vlm_data else None
        meta_json = json.dumps(obs.meta, ensure_ascii=False) if obs.meta else None
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO observations (
                    ts, source, presence, activity, confidence,
                    posture_score, slouch_angle, head_yaw, head_pitch,
                    phone_detected, cup_detected, laptop_detected, laptop_conf, scene_delta,
                    drinking_detected, talking_proxy, mouth_open_ratio,
                    person_count, inference_ms, analyzer, vlm_json, meta_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts_str,
                    source,
                    1 if obs.presence else 0,
                    obs.activity,
                    obs.confidence,
                    obs.posture_score,
                    obs.slouch_angle,
                    obs.head_yaw,
                    obs.head_pitch,
                    1 if obs.phone_detected else 0,
                    1 if obs.cup_detected else 0,
                    1 if obs.laptop_detected else 0,
                    obs.laptop_conf,
                    obs.scene_delta,
                    1 if obs.drinking_detected else 0,
                    1 if obs.talking_proxy else 0,
                    obs.mouth_open_ratio,
                    obs.person_count,
                    obs.inference_ms,
                    obs.analyzer,
                    vlm_json,
                    meta_json,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def record_event(
        self,
        *,
        name: str,
        category: str = "med",
        source: str = "nfc",
        notes: str = "",
        meta: dict[str, Any] | None = None,
        debounce_seconds: int = 300,
        force: bool = False,
        ts: datetime | str | None = None,
    ) -> dict[str, Any]:
        """Record an NFC/manual event with duplicate-tap debounce."""
        clean_name = " ".join(name.strip().split())
        if not clean_name:
            raise ValueError("Event name must not be empty")
        clean_cat = category.strip().lower() or "med"
        clean_source = source.strip().lower() or "nfc"
        clean_notes = notes.strip()

        now_dt = (
            utc_now()
            if ts is None
            else (ts.astimezone(timezone.utc) if isinstance(ts, datetime) else parse_utc_iso(ts))
        )
        now_iso = to_utc_iso(now_dt)

        with self._lock:
            if not force and debounce_seconds > 0:
                row = self._conn.execute(
                    """
                    SELECT id, ts, category, name, source, notes, meta_json
                    FROM events
                    WHERE LOWER(category) = LOWER(?) AND LOWER(name) = LOWER(?)
                    ORDER BY ts DESC, id DESC
                    LIMIT 1
                    """,
                    (clean_cat, clean_name),
                ).fetchone()
                if row is not None:
                    last_dt = parse_utc_iso(row["ts"])
                    delta = (now_dt - last_dt).total_seconds()
                    if 0 <= delta < debounce_seconds:
                        return {
                            "status": "debounced",
                            "duplicate": True,
                            "last_ts": row["ts"],
                            "seconds_since_last": round(delta, 1),
                            "debounce_seconds": debounce_seconds,
                            "event": self._row_to_event(row),
                        }

            meta_json = json.dumps(meta, ensure_ascii=False) if meta else None
            cur = self._conn.execute(
                """
                INSERT INTO events (ts, category, name, source, notes, meta_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (now_iso, clean_cat, clean_name, clean_source, clean_notes, meta_json),
            )
            self._conn.commit()
            inserted = self._conn.execute(
                "SELECT id, ts, category, name, source, notes, meta_json FROM events WHERE id = ?",
                (cur.lastrowid,),
            ).fetchone()
            return {
                "status": "recorded",
                "duplicate": False,
                "event": self._row_to_event(inserted),
            }

    def delete_event(self, event_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM events WHERE id = ?", (event_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def get_observations_range(
        self,
        start_utc: str,
        end_utc: str,
        *,
        source: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            if source:
                rows = self._conn.execute(
                    """
                    SELECT * FROM observations
                    WHERE ts >= ? AND ts < ? AND source = ?
                    ORDER BY ts ASC, id ASC
                    """,
                    (start_utc, end_utc, source),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM observations
                    WHERE ts >= ? AND ts < ?
                    ORDER BY ts ASC, id ASC
                    """,
                    (start_utc, end_utc),
                ).fetchall()
        return [self._row_to_observation(r) for r in rows]

    def get_events_range(
        self,
        start_utc: str,
        end_utc: str,
        *,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            if category:
                rows = self._conn.execute(
                    """
                    SELECT * FROM events
                    WHERE ts >= ? AND ts < ? AND LOWER(category) = LOWER(?)
                    ORDER BY ts ASC, id ASC
                    """,
                    (start_utc, end_utc, category),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM events
                    WHERE ts >= ? AND ts < ?
                    ORDER BY ts ASC, id ASC
                    """,
                    (start_utc, end_utc),
                ).fetchall()
        return [self._row_to_event(r) for r in rows]

    def get_sync_value(self, key: str, default: str = "") -> str:
        with self._lock:
            row = self._conn.execute("SELECT value FROM sync_state WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def set_sync_value(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO sync_state (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )
            self._conn.commit()

    def get_observations_after_id(self, after_id: int, *, limit: int = 500) -> list[dict[str, Any]]:
        """Return observations with id > after_id, oldest first (the push outbox read)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM observations WHERE id > ? ORDER BY id ASC LIMIT ?",
                (after_id, max(1, limit)),
            ).fetchall()
        return [self._row_to_observation(r) for r in rows]

    def prune_pushed_observations(self, *, max_pushed_id: int, before_utc_iso: str) -> int:
        """Delete observations already pushed to the sink (id <= watermark) older than the cutoff."""
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM observations WHERE id <= ? AND ts < ?",
                (max_pushed_id, before_utc_iso),
            )
            self._conn.commit()
            return cur.rowcount

    def get_latest_observation(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM observations ORDER BY ts DESC, id DESC LIMIT 1"
            ).fetchone()
        return self._row_to_observation(row) if row else None

    def get_day_timeline(
        self,
        date_str: str,
        *,
        tz_offset_minutes: int = 0,
        source: str | None = None,
        default_step_seconds: float = 7.0,
        max_gap_seconds: float = 60.0,
    ) -> dict[str, Any]:
        """Return observations, merged timeline segments, events, and daily summary."""
        start_utc, end_utc = local_day_bounds_utc(date_str, tz_offset_minutes)
        observations = self.get_observations_range(start_utc, end_utc, source=source)
        events = self.get_events_range(start_utc, end_utc)

        activity_seconds: dict[str, float] = {
            "working": 0.0,
            "meeting": 0.0,
            "phone": 0.0,
            "idle": 0.0,
            "away": 0.0,
        }
        posture_values: list[float] = []
        phone_hits = 0
        cup_hits = 0
        drinking_hits = 0
        talking_hits = 0

        segments: list[dict[str, Any]] = []
        parsed_times = [parse_utc_iso(o["ts"]) for o in observations]

        for idx, obs in enumerate(observations):
            cur_dt = parsed_times[idx]
            if idx + 1 < len(observations):
                raw_gap = (parsed_times[idx + 1] - cur_dt).total_seconds()
                step_sec = raw_gap if 0 < raw_gap <= max_gap_seconds else default_step_seconds
            else:
                step_sec = default_step_seconds

            act = obs["activity"]
            activity_seconds[act] = activity_seconds.get(act, 0.0) + step_sec

            display_posture = (obs.get("meta") or {}).get("smoothed_posture_score", obs["posture_score"])
            if obs["presence"] and display_posture is not None:
                posture_values.append(float(display_posture))
            if obs["phone_detected"]:
                phone_hits += 1
            if obs["cup_detected"]:
                cup_hits += 1
            if obs.get("drinking_detected"):
                drinking_hits += 1
            if obs["talking_proxy"]:
                talking_hits += 1

            end_dt = cur_dt + timedelta(seconds=step_sec)
            vlm_summary = (
                obs["vlm"].get("summary")
                if isinstance(obs.get("vlm"), dict) and obs["vlm"].get("summary")
                else None
            )

            if (
                segments
                and segments[-1]["activity"] == act
                and (cur_dt - parse_utc_iso(segments[-1]["end_ts"])).total_seconds() <= max_gap_seconds
            ):
                seg = segments[-1]
                seg["end_ts"] = to_utc_iso(end_dt)
                seg["duration_seconds"] = round(seg["duration_seconds"] + step_sec, 1)
                seg["count"] += 1
                if display_posture is not None:
                    seg["_posture_sum"] += float(display_posture)
                    seg["_posture_n"] += 1
                if obs["phone_detected"]:
                    seg["phone_hits"] += 1
                if obs["cup_detected"]:
                    seg["cup_hits"] += 1
                if vlm_summary and vlm_summary not in seg["vlm_summaries"]:
                    seg["vlm_summaries"].append(vlm_summary)
            else:
                segments.append(
                    {
                        "activity": act,
                        "start_ts": obs["ts"],
                        "end_ts": to_utc_iso(end_dt),
                        "duration_seconds": round(step_sec, 1),
                        "count": 1,
                        "phone_hits": 1 if obs["phone_detected"] else 0,
                        "cup_hits": 1 if obs["cup_detected"] else 0,
                        "vlm_summaries": [vlm_summary] if vlm_summary else [],
                        "_posture_sum": float(display_posture) if display_posture is not None else 0.0,
                        "_posture_n": 1 if display_posture is not None else 0,
                    }
                )

        for seg in segments:
            n = seg.pop("_posture_n")
            s = seg.pop("_posture_sum")
            seg["avg_posture_score"] = round(s / n, 1) if n > 0 else None

        avg_posture = round(sum(posture_values) / len(posture_values), 1) if posture_values else None
        tracked_seconds = sum(activity_seconds.values())
        present_seconds = tracked_seconds - activity_seconds.get("away", 0.0)
        productive_seconds = activity_seconds.get("working", 0.0) + activity_seconds.get("meeting", 0.0)

        # Downsample the posture series so a full day stays under ~2000 chart points
        posture_points = []
        for o in observations:
            dp = (o.get("meta") or {}).get("smoothed_posture_score", o["posture_score"])
            if dp is not None:
                posture_points.append(
                    {
                        "ts": o["ts"],
                        "posture_score": dp,
                        "activity": o["activity"],
                        "phone_detected": o["phone_detected"],
                        "cup_detected": o["cup_detected"],
                        "talking_proxy": o["talking_proxy"],
                    }
                )
        max_posture_points = 2000
        if len(posture_points) > max_posture_points:
            stride = -(-len(posture_points) // max_posture_points)  # ceil division
            posture_points = posture_points[::stride]

        return {
            "date": date_str,
            "tz_offset_minutes": tz_offset_minutes,
            "range_utc": {"start": start_utc, "end": end_utc},
            "summary": {
                "total_observations": len(observations),
                "tracked_seconds": round(tracked_seconds, 1),
                "present_seconds": round(present_seconds, 1),
                "productive_seconds": round(productive_seconds, 1),
                "focus_pct": round((productive_seconds / present_seconds) * 100.0, 1)
                if present_seconds > 0
                else None,
                "activity_seconds": {k: round(v, 1) for k, v in activity_seconds.items()},
                "avg_posture_score": avg_posture,
                "phone_hits": phone_hits,
                "cup_hits": cup_hits,
                "drinking_hits": drinking_hits,
                "talking_hits": talking_hits,
                "events_count": len(events),
            },
            "segments": segments,
            "posture_series": posture_points,
            "events": events,
        }

    @staticmethod
    def _row_to_observation(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "ts": row["ts"],
            "source": row["source"],
            "presence": bool(row["presence"]),
            "activity": row["activity"],
            "confidence": row["confidence"],
            "posture_score": row["posture_score"],
            "slouch_angle": row["slouch_angle"],
            "head_yaw": row["head_yaw"],
            "head_pitch": row["head_pitch"],
            "phone_detected": bool(row["phone_detected"]),
            "cup_detected": bool(row["cup_detected"]),
            "laptop_detected": bool(row["laptop_detected"]) if "laptop_detected" in row.keys() else False,
            "laptop_conf": row["laptop_conf"] if "laptop_conf" in row.keys() else None,
            "scene_delta": row["scene_delta"] if "scene_delta" in row.keys() else None,
            "drinking_detected": bool(row["drinking_detected"]) if "drinking_detected" in row.keys() else False,
            "talking_proxy": bool(row["talking_proxy"]),
            "mouth_open_ratio": row["mouth_open_ratio"],
            "person_count": row["person_count"],
            "inference_ms": row["inference_ms"],
            "analyzer": row["analyzer"],
            "vlm": json.loads(row["vlm_json"]) if row["vlm_json"] else None,
            "meta": json.loads(row["meta_json"]) if row["meta_json"] else {},
        }

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "ts": row["ts"],
            "category": row["category"],
            "name": row["name"],
            "source": row["source"],
            "notes": row["notes"],
            "meta": json.loads(row["meta_json"]) if row["meta_json"] else {},
        }


def seed_demo_day(
    db: Database,
    *,
    date_str: str | None = None,
    tz_offset_minutes: int = 0,
) -> dict[str, int]:
    """Populate a realistic sample workday + NFC med logs for dashboard inspection."""
    if date_str is None:
        local_now = utc_now() + timedelta(minutes=tz_offset_minutes)
        date_str = local_now.strftime("%Y-%m-%d")

    start_utc_iso, _ = local_day_bounds_utc(date_str, tz_offset_minutes)
    day_start = parse_utc_iso(start_utc_iso)

    # Workday schedule in (start_hour, end_hour, activity, posture_base, phone, cup, talking, vlm_note)
    blocks = [
        (8.5, 9.5, "working", 88.0, False, True, False, "Focused laptop coding session"),
        (9.5, 10.0, "meeting", 84.0, False, True, True, "Morning standup call"),
        (10.0, 10.15, "phone", 60.0, True, False, False, "Checking phone briefly"),
        (10.15, 11.75, "working", 82.0, False, True, False, "Deep work at laptop"),
        (11.75, 12.4, "away", None, False, False, False, None),
        (12.4, 13.75, "working", 78.0, False, True, False, "Afternoon documentation & code"),
        (13.75, 14.3, "meeting", 81.0, False, False, True, "Design review call"),
        (14.3, 14.5, "idle", 55.0, False, False, False, "Leaning back, short break"),
        (14.5, 16.25, "working", 74.0, False, True, False, "Wrapping up afternoon tasks"),
        (16.25, 16.4, "phone", 58.0, True, False, False, "Reading messages on phone"),
        (16.4, 17.0, "working", 79.0, False, True, False, "End-of-day wrap up"),
    ]

    obs_count = 0
    step_sec = 60  # 1-minute resolution for demo data
    for b_idx, (h_start, h_end, act, posture_base, phone, cup, talking, note) in enumerate(blocks):
        cur = day_start + timedelta(minutes=int(h_start * 60))
        end = day_start + timedelta(minutes=int(h_end * 60))
        i = 0
        while cur < end:
            presence = act != "away"
            posture = (
                round(max(35.0, min(98.0, posture_base + ((i % 7) - 3) * 1.8)), 1)
                if posture_base is not None
                else None
            )
            obs = ObservationResult(
                presence=presence,
                activity=act,
                confidence=0.93 if presence else 0.0,
                posture_score=posture,
                slouch_angle=round((100.0 - posture) * 0.4, 1) if posture is not None else None,
                head_yaw=3.0 if act == "working" else 0.0,
                head_pitch=7.0 if not phone else 29.0,
                phone_detected=phone,
                cup_detected=cup and (i % 2 == 0),
                talking_proxy=talking,
                mouth_open_ratio=0.23 if talking else (0.06 if presence else None),
                person_count=1 if presence else 0,
                inference_ms=78.4,
                analyzer="demo",
                vlm_data={"summary": note, "activity": act} if (note and i == 0) else None,
                meta={"demo_block": b_idx},
            )
            db.insert_observation(obs, source="desk_cam", ts=cur)
            obs_count += 1
            i += 1
            cur += timedelta(seconds=step_sec)

    med_schedule = [
        (8.4, "5mg pill", "med", "Morning dose"),
        (8.6, "creatine 5g", "supplement", "With water"),
        (12.5, "100mg pill", "med", "With lunch"),
        (21.5, "melatonin", "supplement", "Wind down"),
    ]
    evt_count = 0
    for hour, name, cat, notes in med_schedule:
        res = db.record_event(
            name=name,
            category=cat,
            source="nfc",
            notes=notes,
            debounce_seconds=60,
            ts=day_start + timedelta(minutes=int(hour * 60)),
        )
        if not res["duplicate"]:
            evt_count += 1

    return {"observations": obs_count, "events": evt_count}
