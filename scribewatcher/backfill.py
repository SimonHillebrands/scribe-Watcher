"""Backfill missed desk observations from Reolink SD card recordings (HTTP API or local folder).

Supports two recovery sources through the same idempotent CV replay pipeline:
1. Direct over-LAN Reolink HTTP API (`Login` -> `Search` -> streaming `Download` -> `Logout`),
   analyzing each clip from a temporary file and deleting the clip immediately after processing.
2. Local folder / mounted microSD card (`--backfill-dir E:\\` or exported Reolink MP4s),
   parsing Reolink/ScribeWatcher filename timestamps automatically.

Idempotency & scribe-sink compatibility:
- Preloads existing observation timestamps in the target window and skips any frame within
  `step_seconds * 0.5` of an already-recorded row, so re-running only fills genuine gaps.
- Stores raw `posture_score` in the DB column and 3-frame median in `meta["smoothed_posture_score"]`,
  matching `TrackerPoller` and `PI-445`/`PI-446`. Newly inserted rows get `id > watermark` and
  are picked up automatically by `SinkPusher`.
"""

from __future__ import annotations

import bisect
import copy
import logging
import re
import tempfile
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median
from typing import Any, Callable
from urllib.parse import urlencode

import cv2
import httpx

from scribewatcher.analyzers import FrameAnalyzer, build_analyzer
from scribewatcher.analyzers.cv import classify_activity
from scribewatcher.config import Settings, redact_url
from scribewatcher.db import Database, parse_utc_iso, to_utc_iso

logger = logging.getLogger("scribewatcher.backfill")

# Matches Reolink SD filenames like RecM03_20261214_083000_083500_...mp4
_REOLINK_TS_RE = re.compile(
    r"(?<!\d)(20\d{2})(\d{2})(\d{2})[_-](\d{2})(\d{2})(\d{2})(?!\d)"
)
# Matches ScribeWatcher chunks like desk_cam_2026-12-14_08-30-00.mp4
_ISO_DASH_TS_RE = re.compile(
    r"(?<!\d)(20\d{2})-(\d{2})-(\d{2})[_T ](\d{2})-(\d{2})-(\d{2})(?!\d)"
)


class ReolinkAPIError(RuntimeError):
    """Raised when the Reolink SD card HTTP API fails or times out."""


@dataclass(frozen=True)
class RemoteClip:
    """Metadata for a single recording clip on a Reolink SD card."""

    name: str
    start_utc: datetime
    end_utc: datetime
    size_bytes: int = 0
    stream_type: str = "main"


@dataclass(frozen=True)
class LocalClip:
    """Metadata for a local MP4 clip (mounted SD card, Reolink export, or tuning chunk)."""

    path: Path
    start_utc: datetime
    end_utc: datetime | None = None


def _reolink_time_dict(dt_local: datetime) -> dict[str, int]:
    return {
        "year": dt_local.year,
        "mon": dt_local.month,
        "day": dt_local.day,
        "hour": dt_local.hour,
        "min": dt_local.minute,
        "sec": dt_local.second,
    }


def _parse_reolink_time_dict(d: dict[str, Any], tz: timezone) -> datetime:
    local_dt = datetime(
        int(d["year"]),
        int(d["mon"]),
        int(d["day"]),
        int(d["hour"]),
        int(d["min"]),
        int(d["sec"]),
        tzinfo=tz,
    )
    return local_dt.astimezone(timezone.utc)


def parse_clip_start_utc(
    path: Path,
    *,
    tz: timezone,
    fallback_duration_seconds: float | None = None,
) -> datetime | None:
    """Extract clip start timestamp (UTC) from Reolink/ScribeWatcher filename or file mtime."""
    stem = path.name
    for pattern in (_REOLINK_TS_RE, _ISO_DASH_TS_RE):
        m = pattern.search(stem)
        if m:
            y, mo, d, h, mi, s = (int(g) for g in m.groups())
            try:
                local_dt = datetime(y, mo, d, h, mi, s, tzinfo=tz)
                return local_dt.astimezone(timezone.utc)
            except ValueError:
                pass

    # Fallback: file mtime minus duration (if known)
    try:
        mtime_utc = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        if fallback_duration_seconds is not None and fallback_duration_seconds > 0:
            return mtime_utc - timedelta(seconds=fallback_duration_seconds)
        return mtime_utc
    except OSError:
        return None


def probe_video_duration_seconds(path: Path) -> float | None:
    """Return video duration in seconds via OpenCV metadata (fast, no decoding)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        if fps > 0 and frames > 0:
            return frames / fps
        return None
    finally:
        cap.release()


class ReolinkSDClient:
    """Minimal Reolink HTTP API client for searching and downloading SD card MP4 clips."""

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.Client | None = None,
        timeout: float = 20.0,
    ) -> None:
        self.settings = settings
        if not settings.camera_host.strip():
            raise ReolinkAPIError("CAMERA_HOST is not configured in .env")
        self._base_url = f"{settings.camera_scheme}://{settings.camera_host}/cgi-bin/api.cgi"
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            timeout=httpx.Timeout(connect=10.0, read=timeout, write=10.0, pool=10.0),
            follow_redirects=False,
        )
        self._token: str | None = None
        self._token_expires_at: float = 0.0

    def close(self) -> None:
        if self._token:
            try:
                self.logout()
            except Exception:
                pass
        if self._owns_client:
            self._client.close()

    def login(self) -> str:
        """Authenticate and obtain a Reolink session token."""
        url = f"{self._base_url}?cmd=Login"
        payload = [
            {
                "cmd": "Login",
                "action": 0,
                "param": {
                    "User": {
                        "userName": self.settings.camera_user,
                        "password": self.settings.camera_password,
                    }
                },
            }
        ]
        try:
            resp = self._client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPError as exc:
            raise ReolinkAPIError(
                f"Reolink HTTP Login failed at {self.settings.camera_host}: {type(exc).__name__}. "
                "If the camera's HTTP CGI is wedged, pop the SD card into a reader (or export via "
                "the Reolink app) and run `--backfill-dir <path>`."
            ) from None
        except ValueError:
            raise ReolinkAPIError("Reolink Login returned non-JSON response") from None

        if not isinstance(data, list) or not data or data[0].get("code") != 0:
            detail = data[0].get("error", {}).get("detail", "unknown error") if isinstance(data, list) and data else "bad response"
            raise ReolinkAPIError(f"Reolink Login rejected: {detail}")

        token_info = data[0].get("value", {}).get("Token", {})
        token = str(token_info.get("name", "")).strip()
        if not token:
            raise ReolinkAPIError("Reolink Login succeeded but did not return a token")
        self._token = token
        try:
            lease_s = int(token_info.get("leaseTime") or 3600)
        except (TypeError, ValueError):
            lease_s = 3600
        # Renew two minutes early: a token that expires mid-Download aborts the run.
        self._token_expires_at = time.monotonic() + max(60, lease_s - 120)
        return token

    def logout(self) -> None:
        if not self._token:
            return
        token = self._token
        self._token = None
        url = f"{self._base_url}?{urlencode({'cmd': 'Logout', 'token': token})}"
        try:
            self._client.post(url, json=[{"cmd": "Logout", "action": 0, "param": {}}])
        except httpx.HTTPError:
            pass

    def _ensure_token(self) -> str:
        if self._token and time.monotonic() < self._token_expires_at:
            return self._token
        self._token = None
        return self.login()

    def search_clips(
        self,
        start_utc: datetime,
        end_utc: datetime,
        *,
        tz: timezone,
        stream_type: str = "main",
    ) -> list[RemoteClip]:
        """Search the Reolink SD card for MP4 clips overlapping [start_utc, end_utc]."""
        token = self._ensure_token()
        start_local = start_utc.astimezone(tz)
        end_local = end_utc.astimezone(tz)

        # Reolink Search works reliably per calendar day
        clips_by_name: dict[str, RemoteClip] = {}
        cur_day = start_local.replace(hour=0, minute=0, second=0, microsecond=0)
        last_day = end_local.replace(hour=0, minute=0, second=0, microsecond=0)

        while cur_day <= last_day:
            q_start = max(start_local, cur_day)
            day_end = cur_day.replace(hour=23, minute=59, second=59)
            q_end = min(end_local, day_end)

            url = f"{self._base_url}?{urlencode({'cmd': 'Search', 'token': token})}"
            payload = [
                {
                    "cmd": "Search",
                    "action": 0,
                    "param": {
                        "Search": {
                            "channel": self.settings.camera_channel,
                            "onlyStatus": 0,
                            "streamType": stream_type,
                            "StartTime": _reolink_time_dict(q_start),
                            "EndTime": _reolink_time_dict(q_end),
                        }
                    },
                }
            ]
            try:
                resp = self._client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
            except httpx.HTTPError as exc:
                raise ReolinkAPIError(
                    f"Reolink SD Search failed ({redact_url(url)}): {type(exc).__name__}"
                ) from None

            ok = isinstance(data, list) and data and data[0].get("code") == 0
            if not ok:
                detail = (
                    data[0].get("error", {}).get("detail", "bad response")
                    if isinstance(data, list) and data
                    else "bad response"
                )
                # Some firmwares answer a day with no recordings as an error
                # instead of an empty File list; only that case is "no clips".
                if "not exist" not in str(detail).lower():
                    raise ReolinkAPIError(
                        f"Reolink SD Search rejected for {cur_day.date()}: {detail}"
                    )
            if ok:
                files = data[0].get("value", {}).get("SearchResult", {}).get("File") or []
                for item in files:
                    name = str(item.get("name") or "").strip()
                    if not name:
                        continue
                    try:
                        c_start = _parse_reolink_time_dict(item["StartTime"], tz)
                        c_end = _parse_reolink_time_dict(item["EndTime"], tz)
                    except (KeyError, TypeError, ValueError):
                        continue
                    if c_end < start_utc or c_start > end_utc:
                        continue
                    try:
                        size_b = int(item.get("size") or 0)
                    except (TypeError, ValueError):
                        size_b = 0
                    clips_by_name[name] = RemoteClip(
                        name=name,
                        start_utc=c_start,
                        end_utc=c_end,
                        size_bytes=size_b,
                        stream_type=str(item.get("type") or stream_type),
                    )
            cur_day += timedelta(days=1)

        return sorted(clips_by_name.values(), key=lambda c: (c.start_utc, c.name))

    def download_clip(self, clip: RemoteClip, dest_path: Path) -> Path:
        """Stream a single SD card MP4 clip to dest_path."""
        token = self._ensure_token()
        out_name = Path(clip.name).name or "clip.mp4"
        url = f"{self._base_url}?{urlencode({'cmd': 'Download', 'source': clip.name, 'output': out_name, 'token': token})}"
        try:
            with self._client.stream("GET", url, timeout=120.0) as resp:
                resp.raise_for_status()
                with dest_path.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=131072):
                        if chunk:
                            fh.write(chunk)
        except httpx.HTTPError as exc:
            raise ReolinkAPIError(
                f"Download failed for {out_name} ({redact_url(url)}): {type(exc).__name__}"
            ) from None
        if not dest_path.exists() or dest_path.stat().st_size < 1024:
            raise ReolinkAPIError(f"Downloaded clip {out_name} appears empty or invalid")
        return dest_path


def discover_local_clips(
    root: Path,
    *,
    start_utc: datetime | None,
    end_utc: datetime | None,
    tz: timezone,
    stream_filter: str = "any",
) -> list[LocalClip]:
    """Find local MP4/MKV clips under root (or a single file) overlapping [start_utc, end_utc]."""
    if root.is_file():
        candidates = [root]
    elif root.is_dir():
        candidates = [
            p
            for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in {".mp4", ".mkv"}
        ]
    else:
        raise FileNotFoundError(f"Backfill path not found: {root}")

    clips: list[LocalClip] = []
    for path in candidates:
        # Optional Reolink stream prefix filter (RecM* = main, RecS* = sub)
        lower_name = path.name.lower()
        if stream_filter == "main" and lower_name.startswith("recs"):
            continue
        if stream_filter == "sub" and lower_name.startswith("recm"):
            continue

        dur = probe_video_duration_seconds(path)
        c_start = parse_clip_start_utc(path, tz=tz, fallback_duration_seconds=dur)
        if c_start is None:
            continue
        c_end = c_start + timedelta(seconds=dur) if dur is not None else None

        if start_utc is not None:
            compare_end = c_end if c_end is not None else c_start + timedelta(minutes=15)
            if compare_end < start_utc:
                continue
        if end_utc is not None and c_start > end_utc:
            continue

        clips.append(LocalClip(path=path, start_utc=c_start, end_utc=c_end))

    clips.sort(key=lambda c: (c.start_utc, c.path.name))
    return clips


class _ExistingTimestampIndex:
    """Fast O(log N) gap checker so backfill never duplicates already-recorded timestamps."""

    def __init__(self, existing_epochs: list[float], tolerance_seconds: float) -> None:
        self._epochs = sorted(existing_epochs)
        self._tol = max(0.0, tolerance_seconds)

    def has_near(self, epoch: float) -> bool:
        if not self._epochs or self._tol <= 0:
            return False
        idx = bisect.bisect_left(self._epochs, epoch)
        if idx < len(self._epochs) and abs(self._epochs[idx] - epoch) <= self._tol:
            return True
        if idx > 0 and abs(self._epochs[idx - 1] - epoch) <= self._tol:
            return True
        return False

    def add(self, epoch: float) -> None:
        bisect.insort(self._epochs, epoch)


class BackfillEngine:
    """Samples video clips at poll_interval_seconds, runs CV, and inserts missing rows into SQLite."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        *,
        analyzer: FrameAnalyzer | None = None,
        step_seconds: float | None = None,
        dedupe_tolerance_seconds: float | None = None,
    ) -> None:
        self.settings = copy.deepcopy(settings)
        # Backfill stays RAM-only for frames (no debug snapshot spam on disk)
        self.settings.save_debug_snapshots = False
        self.db = db
        self._owns_analyzer = analyzer is None
        self._analyzer = analyzer
        self.step_seconds = max(1.0, float(step_seconds or settings.poll_interval_seconds))
        self.dedupe_tolerance = (
            float(dedupe_tolerance_seconds)
            if dedupe_tolerance_seconds is not None
            else (self.step_seconds * 0.5)
        )
        self._talking_window: deque[bool] = deque(maxlen=max(1, self.settings.talking_window_size))
        self._posture_window: deque[float] = deque(maxlen=3)
        self._last_sample_epoch: float | None = None

    def close(self) -> None:
        if self._owns_analyzer and self._analyzer is not None:
            try:
                self._analyzer.close()
            except Exception:
                pass
            self._analyzer = None

    def _get_analyzer(self) -> FrameAnalyzer:
        if self._analyzer is None:
            # Force pure CV during fast multi-hour backfill unless explicitly mock:
            # "vlm" would fire one paid API request per sampled frame.
            if self.settings.analyzer_mode in {"hybrid", "vlm"}:
                self.settings.analyzer_mode = "cv"
            self._analyzer = build_analyzer(self.settings)
        return self._analyzer

    def _build_existing_index(
        self, start_utc: datetime | None, end_utc: datetime | None
    ) -> _ExistingTimestampIndex:
        if start_utc is None or end_utc is None:
            # Wide fallback window
            rows = self.db.get_observations_after_id(0, limit=500000)
            rows = [r for r in rows if r["source"] == self.settings.source_name]
        else:
            pad = timedelta(minutes=5)
            rows = self.db.get_observations_range(
                to_utc_iso(start_utc - pad),
                to_utc_iso(end_utc + pad),
                source=self.settings.source_name,
            )
        epochs = [parse_utc_iso(r["ts"]).timestamp() for r in rows]
        return _ExistingTimestampIndex(epochs, tolerance_seconds=self.dedupe_tolerance)

    def _reset_windows(self) -> None:
        self._talking_window.clear()
        self._posture_window.clear()

    def process_clip(
        self,
        video_path: Path,
        *,
        clip_start_utc: datetime,
        clip_label: str,
        existing_index: _ExistingTimestampIndex,
        window_start_utc: datetime | None = None,
        window_end_utc: datetime | None = None,
    ) -> dict[str, int]:
        """Sample a single MP4 clip every step_seconds and insert missing observations."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.warning("Could not open clip %s; skipping", clip_label)
            return {"inserted": 0, "skipped_existing": 0, "sampled": 0}

        analyzer = self._get_analyzer()
        inserted = 0
        skipped_existing = 0
        sampled = 0

        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            if fps <= 0.1 or fps > 120.0:
                fps = 20.0
            next_target_sec = 0.0
            frame_idx = 0

            while True:
                ok = cap.grab()
                if not ok:
                    break

                pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                cur_sec = (pos_msec / 1000.0) if pos_msec > 0 else (frame_idx / fps)
                frame_idx += 1

                if cur_sec + 1e-3 < next_target_sec:
                    continue

                # Advance next sample target cleanly (handles VFR / slight timestamp jumps)
                while next_target_sec <= cur_sec + 1e-3:
                    next_target_sec += self.step_seconds

                sample_utc = clip_start_utc + timedelta(seconds=cur_sec)
                if window_start_utc is not None and sample_utc < window_start_utc:
                    continue
                if window_end_utc is not None and sample_utc >= window_end_utc:
                    break

                sample_epoch = sample_utc.timestamp()
                if existing_index.has_near(sample_epoch):
                    skipped_existing += 1
                    continue

                ok_ret, frame_bgr = cap.retrieve()
                if not ok_ret or frame_bgr is None:
                    continue

                # Reset rolling temporal windows across gaps > 3x step_seconds
                if (
                    self._last_sample_epoch is not None
                    and (sample_epoch - self._last_sample_epoch) > (self.step_seconds * 3.0)
                ):
                    self._reset_windows()

                try:
                    obs = analyzer.analyze(frame_bgr, None)
                finally:
                    del frame_bgr

                obs.debug_frame = None
                smoothed_posture = obs.posture_score
                if not obs.presence:
                    self._posture_window.clear()
                elif obs.posture_score is not None:
                    self._posture_window.append(float(obs.posture_score))
                    smoothed_posture = round(float(median(self._posture_window)), 1)
                    obs.meta["smoothed_posture_score"] = smoothed_posture

                if obs.analyzer == "cv":
                    self._talking_window.append(bool(obs.talking_proxy and obs.presence))
                    talking_sustained = (
                        sum(1 for hit in self._talking_window if hit) >= self.settings.talking_min_hits
                    )
                    obs.activity = classify_activity(
                        presence=obs.presence,
                        phone_detected=obs.phone_detected,
                        talking_sustained=talking_sustained,
                        posture_score=smoothed_posture,
                        head_yaw=obs.head_yaw,
                        head_pitch=obs.head_pitch,
                    )

                obs.meta["backfilled"] = True
                obs.meta["backfill_clip"] = clip_label
                self.db.insert_observation(obs, source=self.settings.source_name, ts=sample_utc)
                existing_index.add(sample_epoch)
                self._last_sample_epoch = sample_epoch
                inserted += 1
                sampled += 1
        finally:
            cap.release()

        return {
            "inserted": inserted,
            "skipped_existing": skipped_existing,
            "sampled": sampled,
        }

    def backfill_local_dir(
        self,
        root: Path,
        *,
        start_utc: datetime | None,
        end_utc: datetime | None,
        tz: timezone,
        stream_filter: str = "any",
        dry_run: bool = False,
        progress_cb: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Backfill observations from local MP4 clips (mounted SD card or exported folder)."""
        clips = discover_local_clips(
            root,
            start_utc=start_utc,
            end_utc=end_utc,
            tz=tz,
            stream_filter=stream_filter,
        )
        if dry_run:
            return {
                "dry_run": True,
                "clips_found": len(clips),
                "clips": [
                    {
                        "name": c.path.name,
                        "start_utc": to_utc_iso(c.start_utc),
                        "end_utc": to_utc_iso(c.end_utc) if c.end_utc else None,
                    }
                    for c in clips
                ],
                "inserted": 0,
                "skipped_existing": 0,
            }

        existing_index = self._build_existing_index(start_utc, end_utc)
        total_inserted = 0
        total_skipped = 0
        t0 = time.perf_counter()

        for idx, clip in enumerate(clips, start=1):
            if progress_cb:
                progress_cb(f"[{idx}/{len(clips)}] Processing {clip.path.name} (start={to_utc_iso(clip.start_utc)})")
            stats = self.process_clip(
                clip.path,
                clip_start_utc=clip.start_utc,
                clip_label=clip.path.name,
                existing_index=existing_index,
                window_start_utc=start_utc,
                window_end_utc=end_utc,
            )
            total_inserted += stats["inserted"]
            total_skipped += stats["skipped_existing"]

        return {
            "dry_run": False,
            "clips_found": len(clips),
            "inserted": total_inserted,
            "skipped_existing": total_skipped,
            "elapsed_seconds": round(time.perf_counter() - t0, 1),
        }

    def backfill_reolink_sd(
        self,
        *,
        start_utc: datetime,
        end_utc: datetime,
        tz: timezone,
        stream_type: str = "main",
        dry_run: bool = False,
        client: ReolinkSDClient | None = None,
        progress_cb: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Search Reolink SD card over HTTP API, stream each clip to a temp file, analyze, and delete."""
        owns_client = client is None
        sd_client = client or ReolinkSDClient(self.settings)
        try:
            clips = sd_client.search_clips(start_utc, end_utc, tz=tz, stream_type=stream_type)
            if not clips and stream_type == "main":
                # Fallback to sub-stream if main has no recordings
                clips = sd_client.search_clips(start_utc, end_utc, tz=tz, stream_type="sub")

            if dry_run:
                return {
                    "dry_run": True,
                    "clips_found": len(clips),
                    "total_mb": round(sum(c.size_bytes for c in clips) / (1024 * 1024), 2),
                    "clips": [
                        {
                            "name": c.name,
                            "start_utc": to_utc_iso(c.start_utc),
                            "end_utc": to_utc_iso(c.end_utc),
                            "size_mb": round(c.size_bytes / (1024 * 1024), 2),
                            "stream": c.stream_type,
                        }
                        for c in clips
                    ],
                    "inserted": 0,
                    "skipped_existing": 0,
                }

            existing_index = self._build_existing_index(start_utc, end_utc)
            total_inserted = 0
            total_skipped = 0
            clips_downloaded = 0
            clips_skipped_fully_covered = 0
            t0 = time.perf_counter()

            with tempfile.TemporaryDirectory(prefix="scribewatcher_backfill_") as tmp_dir:
                tmp_root = Path(tmp_dir)
                for idx, clip in enumerate(clips, start=1):
                    # Quick pre-check: if every expected sample in this clip is already covered,
                    # skip downloading the MP4 over Wi-Fi entirely!
                    clip_dur = max(1.0, (clip.end_utc - clip.start_utc).total_seconds())
                    needs_any = False
                    off = 0.0
                    while off <= clip_dur:
                        t_sample = clip.start_utc + timedelta(seconds=off)
                        if start_utc <= t_sample < end_utc and not existing_index.has_near(t_sample.timestamp()):
                            needs_any = True
                            break
                        off += self.step_seconds

                    if not needs_any:
                        clips_skipped_fully_covered += 1
                        continue

                    clip_basename = Path(clip.name).name or f"clip_{idx}.mp4"
                    temp_mp4 = tmp_root / f"{idx:04d}_{clip_basename}"
                    if progress_cb:
                        mb = clip.size_bytes / (1024 * 1024)
                        progress_cb(
                            f"[{idx}/{len(clips)}] Downloading {clip_basename} ({mb:.1f} MB)..."
                        )
                    try:
                        sd_client.download_clip(clip, temp_mp4)
                        clips_downloaded += 1
                        stats = self.process_clip(
                            temp_mp4,
                            clip_start_utc=clip.start_utc,
                            clip_label=clip_basename,
                            existing_index=existing_index,
                            window_start_utc=start_utc,
                            window_end_utc=end_utc,
                        )
                        total_inserted += stats["inserted"]
                        total_skipped += stats["skipped_existing"]
                    finally:
                        # Immediately delete the temporary MP4 after extracting metadata
                        try:
                            if temp_mp4.exists():
                                temp_mp4.unlink()
                        except OSError:
                            pass

            return {
                "dry_run": False,
                "clips_found": len(clips),
                "clips_downloaded": clips_downloaded,
                "clips_skipped_fully_covered": clips_skipped_fully_covered,
                "inserted": total_inserted,
                "skipped_existing": total_skipped,
                "elapsed_seconds": round(time.perf_counter() - t0, 1),
            }
        finally:
            if owns_client:
                sd_client.close()
