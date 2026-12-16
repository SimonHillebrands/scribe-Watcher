"""Outbox pusher: batches stored observations to scribe-sink's /v1/batch over the tailnet.

The local SQLite DB is the outbox; the sink is the system of record. Rows are sent
oldest-first above a persistent watermark (sync_state key ``sink_last_pushed_id``),
which advances only after the sink answers 2xx *and* names ``camera_observations``
in ``X-Scribe-Sink-Accepts`` — an older sink ignores unknown arrays and still
answers 204, so without that check rows would be lost silently. Pixels never
appear here: only the structured observation metadata is serialized.
"""

from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
from datetime import timedelta
from typing import Any

import httpx

from scribewatcher import __version__
from scribewatcher.config import Settings
from scribewatcher.db import Database, parse_utc_iso, to_utc_iso, utc_now
from scribewatcher.runtime import RuntimeSettings

logger = logging.getLogger("scribewatcher.sink")

ARRAY_NAME = "camera_observations"
WATERMARK_KEY = "sink_last_pushed_id"
# More rejections than this in one cycle is a broken pipeline, not poison rows.
QUARANTINE_CAP_PER_CYCLE = 25
_VALID_DRINKS = {"coffee", "water", "tea", "beer", "wine", "soda", "energy_drink", "none", "unknown"}
_MAX_BACKOFF_SECONDS = 900.0


_SOURCE_RE = re.compile(r"[^a-z0-9_]")


def _clamp(value: Any, lo: float, hi: float) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return max(lo, min(hi, num))


def _clean_source(raw: Any) -> str:
    """Force the source into the sink's ^[a-z][a-z0-9_]{0,39}$ rule."""
    cleaned = _SOURCE_RE.sub("_", str(raw or "desk_cam").strip().lower())[:40]
    if not cleaned or not cleaned[0].isalpha():
        cleaned = ("cam_" + cleaned)[:40].rstrip("_") or "desk_cam"
    return cleaned


def serialize_observation(row: dict[str, Any], *, analyzer_suffix: str = "") -> dict[str, Any]:
    """Map a stored observation row onto the PI-445 contract: an envelope (ts_ms, source,
    analyzer) plus one flat metrics object in which every measurement sits at the same
    level. A measurement not taken is an absent key, never null."""
    meta = row.get("meta") or {}
    vlm = row.get("vlm") or {}

    # Rows written before the raw-posture change hold the smoothed value in the
    # column and the raw one in meta; prefer raw wherever it lives.
    posture_raw = meta.get("raw_posture_score", row.get("posture_score"))

    drink_type = meta.get("drink_type") or vlm.get("drink_type")
    if drink_type not in _VALID_DRINKS:
        drink_type = None

    analyzer = f"{row.get('analyzer') or 'unknown'} scribewatcher-{__version__}{analyzer_suffix}"

    person_count = row.get("person_count")
    try:
        person_count = max(0, min(10, int(person_count)))
    except (TypeError, ValueError):
        person_count = 0

    metrics: dict[str, Any] = {
        "person_count": person_count,
        "phone_detected": bool(row.get("phone_detected")),
        "cup_detected": bool(row.get("cup_detected")),
        "laptop_detected": bool(row.get("laptop_detected")),
        "drinking_detected": bool(row.get("drinking_detected")),
        "talking_proxy": bool(row.get("talking_proxy")),
    }
    for key, value in (
        ("presence_confidence", _clamp(row.get("confidence"), 0.0, 1.0)),
        ("posture_score", _clamp(posture_raw, 0.0, 100.0)),
        ("slouch_angle", _clamp(row.get("slouch_angle"), 0.0, 90.0)),
        ("head_yaw", _clamp(row.get("head_yaw"), -90.0, 90.0)),
        ("head_pitch", _clamp(row.get("head_pitch"), -90.0, 90.0)),
        ("mouth_open_ratio", _clamp(row.get("mouth_open_ratio"), 0.0, 2.0)),
        ("laptop_conf", _clamp(row.get("laptop_conf"), 0.0, 1.0)),
        ("scene_delta", _clamp(row.get("scene_delta"), 0.0, 1.0)),
        ("inference_ms", _clamp(row.get("inference_ms"), 0.0, 1e9)),
        ("drink_type", drink_type),
    ):
        if value is not None:
            metrics[key] = value

    return {
        "ts_ms": int(parse_utc_iso(row["ts"]).timestamp() * 1000),
        "source": _clean_source(row.get("source")),
        "analyzer": analyzer[:80],
        "metrics": metrics,
    }


def _accepts_array(response: httpx.Response) -> bool:
    header = response.headers.get("x-scribe-sink-accepts", "")
    names = {part.strip().lower() for part in header.split(",")}
    return ARRAY_NAME in names


class SinkPusher:
    """Background thread pushing unpushed observation rows to scribe-sink."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        *,
        http_client: httpx.Client | None = None,
        runtime: RuntimeSettings | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.runtime = runtime
        self._owns_client = http_client is None
        self._client = http_client
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._accepted = False
        self._consecutive_errors = 0
        self._last_prune_monotonic: float = 0.0
        self._status_lock = threading.Lock()
        self._status: dict[str, Any] = {
            "enabled": self.enabled,
            "running": False,
            "accepted": False,
            "watermark_id": self.watermark,
            "pushed_total": 0,
            "pruned_total": 0,
            "quarantined_total": 0,
            "consecutive_errors": 0,
            "last_push_ts": None,
            "last_error": None,
        }

    @property
    def enabled(self) -> bool:
        return bool(self.settings.sink_url and self.settings.sink_token)

    @property
    def watermark(self) -> int:
        try:
            return int(self.db.get_sync_value(WATERMARK_KEY, "0"))
        except ValueError:
            return 0

    def status(self) -> dict[str, Any]:
        with self._status_lock:
            return dict(self._status)

    def current_interval(self) -> float:
        """Effective push interval: a panel override if set, else the configured value."""
        if self.runtime is not None:
            return float(self.runtime.get("sink_push_interval_seconds"))
        return self.settings.sink_push_interval_seconds

    def start(self) -> None:
        if not self.enabled:
            logger.info("Sink push disabled (SINK_URL/SINK_TOKEN not set)")
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="scribewatcher-sink-push",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        with self._status_lock:
            self._status["running"] = False
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    # --- one push cycle (also the unit-test seam) ---

    @staticmethod
    def _error_detail(response: httpx.Response) -> str:
        try:
            return json.dumps(response.json())[:200]
        except Exception:
            return ""

    def _quarantine_or_isolate_4xx(
        self,
        rows: list[dict[str, Any]],
        *,
        url: str,
        headers: dict[str, str],
        initial_exc: httpx.HTTPStatusError,
    ) -> tuple[int, int, str]:
        """Isolate poison-pill (400/422) rows without ever sweeping the outbox.

        Probes each row of the failed batch alone; re-sends are safe because the
        sink dedupes on (device, ts, source). The watermark advances only when the
        batch proved *mixed* (some rows accepted, a few rejected): a batch the sink
        rejects wholesale means the sink or our serializer is broken, so the rows
        are held for retry instead of drained into quarantine and later pruned.

        Returns (pushed_count, quarantined_count, status) with status one of
        "ok" (watermark advanced), "systemic" (nothing moved; hold and retry),
        "gone" (sink stopped announcing the array; nothing moved).
        Raises any non-400/422 HTTP/network error so the caller retries with backoff.
        """
        assert self._client is not None
        accepted = 0
        rejected = 0
        last_probed_id: int | None = None

        for row in rows:
            if self._stop_event.is_set() or rejected > QUARANTINE_CAP_PER_CYCLE:
                break
            payload = {ARRAY_NAME: [serialize_observation(row)]}
            try:
                resp = self._client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in {400, 422}:
                    logger.error(
                        "Sink rejected observation id=%d with %d %s",
                        row["id"],
                        exc.response.status_code,
                        self._error_detail(exc.response),
                    )
                    rejected += 1
                    last_probed_id = row["id"]
                    continue
                raise
            if not _accepts_array(resp):
                return 0, 0, "gone"
            accepted += 1
            last_probed_id = row["id"]

        if rejected and (accepted == 0 or rejected > QUARANTINE_CAP_PER_CYCLE):
            logger.error(
                "Sink rejected %d row(s) with no mixed acceptance; holding the outbox (watermark %d)",
                rejected,
                self.watermark,
            )
            return 0, 0, "systemic"
        if last_probed_id is not None:
            self.db.set_sync_value(WATERMARK_KEY, str(last_probed_id))
            if rejected:
                logger.error(
                    "Quarantined %d observation(s) out of a mixed batch; watermark now %d",
                    rejected,
                    last_probed_id,
                )
        return accepted, rejected, "ok"

    def push_once(self) -> dict[str, Any]:
        """Probe/push one cycle. Returns {"pushed": n, "accepted": bool, "error": str | None}."""
        if self._client is None:
            self._client = httpx.Client(timeout=15.0)
        headers = {
            "Authorization": f"Bearer {self.settings.sink_token}",
            "Content-Type": "application/json",
        }
        url = f"{self.settings.sink_url}/v1/batch"
        pushed = 0
        quarantined = 0
        error: str | None = None

        try:
            if not self._accepted:
                # Probe with an empty array: an older sink ignores the unknown key and
                # answers 204 *without* naming it; a sink with PI-445 names it.
                resp = self._client.post(url, headers=headers, json={ARRAY_NAME: []})
                resp.raise_for_status()
                self._accepted = _accepts_array(resp)
                if not self._accepted:
                    self._note(accepted=False, error=None)
                    return {"pushed": 0, "accepted": False, "error": None}

            while not self._stop_event.is_set():
                rows = self.db.get_observations_after_id(
                    self.watermark, limit=self.settings.sink_batch_max
                )
                if not rows:
                    break
                payload = {ARRAY_NAME: [serialize_observation(r) for r in rows]}
                try:
                    resp = self._client.post(url, headers=headers, json=payload)
                    resp.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code in {400, 422}:
                        iso_pushed, iso_quarantined, status = self._quarantine_or_isolate_4xx(
                            rows, url=url, headers=headers, initial_exc=exc
                        )
                        pushed += iso_pushed
                        quarantined += iso_quarantined
                        if status == "gone":
                            self._accepted = False
                            error = "sink stopped announcing camera_observations; rows not stored"
                            break
                        if status == "systemic":
                            error = (
                                "sink rejected the whole batch (400/422); "
                                "holding the outbox for retry"
                            )
                            break
                        if len(rows) < self.settings.sink_batch_max:
                            break
                        continue
                    raise

                if not _accepts_array(resp):
                    # The sink answered 2xx but does not know the array (rolled back?):
                    # it ignored the rows, so the watermark must not move.
                    self._accepted = False
                    error = "sink stopped announcing camera_observations; rows not stored"
                    break
                self.db.set_sync_value(WATERMARK_KEY, str(rows[-1]["id"]))
                pushed += len(rows)
                if len(rows) < self.settings.sink_batch_max:
                    break

            now_mono = time.monotonic()
            should_prune = (
                self.settings.sink_retention_days > 0
                and self.watermark > 0
                and (pushed > 0 or (now_mono - self._last_prune_monotonic) >= 3600.0)
            )
            if should_prune:
                cutoff = to_utc_iso(utc_now() - timedelta(days=self.settings.sink_retention_days))
                pruned = self.db.prune_pushed_observations(
                    max_pushed_id=self.watermark, before_utc_iso=cutoff
                )
                self._last_prune_monotonic = now_mono
                if pruned:
                    with self._status_lock:
                        self._status["pruned_total"] += pruned

        except httpx.HTTPStatusError as exc:
            detail = self._error_detail(exc.response)
            error = f"sink answered {exc.response.status_code} {detail}".strip()
        except httpx.HTTPError as exc:
            error = f"sink unreachable: {type(exc).__name__}"

        self._consecutive_errors = self._consecutive_errors + 1 if error else 0
        self._note(accepted=self._accepted, error=error, pushed=pushed, quarantined=quarantined)
        if error:
            logger.warning("Sink push failed: %s", error)
        elif pushed or quarantined:
            logger.info(
                "Pushed %d observation(s) to scribe-sink (quarantined=%d, watermark=%d)",
                pushed,
                quarantined,
                self.watermark,
            )
        return {"pushed": pushed, "quarantined": quarantined, "accepted": self._accepted, "error": error}

    def _note(
        self,
        *,
        accepted: bool,
        error: str | None,
        pushed: int = 0,
        quarantined: int = 0,
    ) -> None:
        with self._status_lock:
            self._status["enabled"] = self.enabled
            self._status["accepted"] = accepted
            self._status["watermark_id"] = self.watermark
            self._status["consecutive_errors"] = self._consecutive_errors
            self._status["last_error"] = error
            if pushed:
                self._status["pushed_total"] += pushed
                self._status["last_push_ts"] = to_utc_iso(utc_now())
            if quarantined:
                self._status["quarantined_total"] += quarantined

    def _run_loop(self) -> None:
        with self._status_lock:
            self._status["running"] = True
        logger.info(
            "Sink pusher started (url=%s, interval=%.0fs, batch<=%d, retention=%.1fd)",
            self.settings.sink_url,
            self.current_interval(),
            self.settings.sink_batch_max,
            self.settings.sink_retention_days,
        )
        while not self._stop_event.is_set():
            result = self.push_once()
            base = self.current_interval()
            if result["error"]:
                wait = min(base * (2 ** min(self._consecutive_errors, 6)), _MAX_BACKOFF_SECONDS)
            elif not result["accepted"]:
                # The sink doesn't know the array yet (PI-445 not deployed): re-probe slowly.
                wait = max(base, 600.0)
            else:
                wait = base
            self._stop_event.wait(timeout=wait)
        with self._status_lock:
            self._status["running"] = False
