"""Configuration loaded from environment variables / .env."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote, urlencode

from dotenv import load_dotenv

_PASSWORD_PARAM_RE = re.compile(r"((?:password|token)=)([^&\s]+)", re.IGNORECASE)
_URL_USERINFO_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://[^:/@\s]+:)([^@\s]+)(@)")


def redact_url(url: str) -> str:
    """Redact credentials from query params or userinfo before logging."""
    redacted = _PASSWORD_PARAM_RE.sub(r"\1***", url)
    redacted = _URL_USERINFO_RE.sub(r"\1***\3", redacted)
    return redacted


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}") from exc


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _env_choice(name: str, default: str, allowed: set[str]) -> str:
    raw = (os.getenv(name) or "").strip().lower()
    if not raw:
        return default
    if raw not in allowed:
        raise ValueError(
            f"Environment variable {name} must be one of {sorted(allowed)}, got {raw!r}"
        )
    return raw


@dataclass
class Settings:
    # Camera
    camera_scheme: str = "http"
    camera_host: str = ""
    camera_user: str = "admin"
    camera_password: str = ""
    camera_channel: int = 0
    camera_snapshot_url: str = ""
    camera_rtsp_port: int = 554
    camera_rtsp_stream: str = "h264Preview_01_main"
    camera_rtsp_url: str = ""
    poll_source: str = "snapshot"  # "snapshot" (HTTP Snap CGI) or "rtsp" (sub-stream frame grab)
    poll_rtsp_stream: str = "h264Preview_01_sub"
    source_name: str = "desk_cam"

    # Temporary testing/tuning recording (disabled by default for RAM-only mode)
    recording_enabled: bool = False
    save_debug_snapshots: bool = False
    recording_dir: Path = field(default_factory=lambda: Path("data/recordings"))
    recording_segment_seconds: int = 120
    recording_retention_days: float = 7.0
    recording_max_gb: float = 15.0
    # Compress finished clips older than this many hours to ~1280-wide HEVC
    # (hardware encoder when available). 0 disables compression.
    recording_compress_after_hours: float = 0.0
    recording_compress_width: int = 1280
    snapshot_max_count: int = 500
    ffmpeg_path: str = "ffmpeg"

    # Polling & CV
    analyzer_mode: str = "cv"  # cv | hybrid | vlm | mock
    poll_interval_seconds: float = 7.0
    yolo_model: str = "yolov8n.pt"
    yolo_confidence: float = 0.35
    phone_confidence: float = 0.30
    laptop_confidence: float = 0.30
    debug_min_confidence: float = 0.25
    mouth_open_threshold: float = 0.18
    talking_window_size: int = 3
    talking_min_hits: int = 2

    # Optional VLM (generic: LM Studio, Ollama, llama-server, OpenAI, Gemini, Anthropic)
    vlm_enabled: bool = False
    vlm_provider: str = "openai_compat"  # openai_compat | anthropic
    vlm_base_url: str = "http://127.0.0.1:1234/v1"
    vlm_api_key: str = ""
    vlm_model: str = "auto"
    vlm_interval_seconds: float = 45.0
    vlm_min_cooldown_seconds: float = 15.0
    vlm_timeout_seconds: float = 30.0
    vlm_max_image_width: int = 1024
    vlm_drink_guide: str = ""

    # Storage
    db_path: Path = field(default_factory=lambda: Path("data/scribewatcher.db"))

    # scribe-sink push (off unless both SINK_URL and SINK_TOKEN are set)
    sink_url: str = ""
    sink_token: str = ""
    sink_push_interval_seconds: float = 120.0
    sink_batch_max: int = 500
    sink_retention_days: float = 14.0  # prune pushed rows older than this; 0 keeps forever

    # Server & NFC Events
    server_host: str = "0.0.0.0"
    server_port: int = 8765
    api_token: str = ""
    event_debounce_seconds: int = 300
    known_meds: list[str] = field(
        default_factory=lambda: ["5mg pill", "100mg pill", "melatonin", "creatine 5g"]
    )

    # Runtime switches (scribewatcher.runtime): panel overrides persist here
    settings_overrides_path: Path = field(
        default_factory=lambda: Path("data/settings-overrides.json")
    )
    # Names of the environment variables that were set, so a switch can report source=".env"
    env_keys: frozenset[str] = frozenset()

    def build_snapshot_url(self) -> str:
        """Build the Reolink HTTP snapshot URL without storing or logging secrets."""
        if self.camera_snapshot_url.strip():
            return self.camera_snapshot_url.strip()
        if not self.camera_host.strip():
            raise ValueError(
                "CAMERA_HOST (or CAMERA_SNAPSHOT_URL) is not configured. "
                "Set it in .env or run with --mock."
            )
        query = urlencode(
            {
                "cmd": "Snap",
                "channel": self.camera_channel,
                "user": self.camera_user,
                "password": self.camera_password,
            }
        )
        return f"{self.camera_scheme}://{self.camera_host}/cgi-bin/api.cgi?{query}"

    def build_rtsp_url(self) -> str:
        """Build the Reolink RTSP stream URL for optional tuning-phase video recording."""
        if self.camera_rtsp_url.strip():
            return self.camera_rtsp_url.strip()
        if not self.camera_host.strip():
            raise ValueError("CAMERA_HOST (or CAMERA_RTSP_URL) is not configured.")
        user = quote(self.camera_user, safe="")
        pwd = quote(self.camera_password, safe="")
        stream = self.camera_rtsp_stream.lstrip("/")
        return f"rtsp://{user}:{pwd}@{self.camera_host}:{self.camera_rtsp_port}/{stream}"

    def build_poll_rtsp_url(self) -> str:
        """RTSP URL the poller grabs frames from when POLL_SOURCE=rtsp (sub-stream by default)."""
        if not self.camera_host.strip():
            return self.build_rtsp_url()
        user = quote(self.camera_user, safe="")
        pwd = quote(self.camera_password, safe="")
        stream = self.poll_rtsp_stream.lstrip("/")
        return f"rtsp://{user}:{pwd}@{self.camera_host}:{self.camera_rtsp_port}/{stream}"

    @property
    def is_ram_only(self) -> bool:
        return not (self.recording_enabled or self.save_debug_snapshots)

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> "Settings":
        if env_file is not None:
            load_dotenv(env_file, override=False)
        else:
            load_dotenv(override=False)

        known_meds_raw = os.getenv(
            "KNOWN_MEDS", "5mg pill,100mg pill,melatonin,creatine 5g"
        )
        known_meds = [m.strip() for m in known_meds_raw.split(",") if m.strip()]

        mode = os.getenv("ANALYZER_MODE", "cv").strip().lower()
        vlm_enabled = _env_bool("VLM_ENABLED", mode in {"hybrid", "vlm"})

        return cls(
            camera_scheme=os.getenv("CAMERA_SCHEME", "http").strip(),
            camera_host=os.getenv("CAMERA_HOST", "").strip(),
            camera_user=os.getenv("CAMERA_USER", "admin").strip(),
            camera_password=os.getenv("CAMERA_PASSWORD", ""),
            camera_channel=_env_int("CAMERA_CHANNEL", 0),
            camera_snapshot_url=os.getenv("CAMERA_SNAPSHOT_URL", "").strip(),
            camera_rtsp_port=_env_int("CAMERA_RTSP_PORT", 554),
            camera_rtsp_stream=os.getenv("CAMERA_RTSP_STREAM", "h264Preview_01_main").strip()
            or "h264Preview_01_main",
            camera_rtsp_url=os.getenv("CAMERA_RTSP_URL", "").strip(),
            poll_source=_env_choice("POLL_SOURCE", "snapshot", {"snapshot", "rtsp"}),
            poll_rtsp_stream=os.getenv("POLL_RTSP_STREAM", "h264Preview_01_sub").strip()
            or "h264Preview_01_sub",
            source_name=os.getenv("SOURCE_NAME", "desk_cam").strip() or "desk_cam",
            recording_enabled=_env_bool("RECORDING_ENABLED", False),
            save_debug_snapshots=_env_bool("SAVE_DEBUG_SNAPSHOTS", False),
            recording_dir=Path(os.getenv("RECORDING_DIR", "data/recordings")),
            recording_segment_seconds=max(30, _env_int("RECORDING_SEGMENT_SECONDS", 120)),
            recording_retention_days=max(0.0, _env_float("RECORDING_RETENTION_DAYS", 7.0)),
            recording_max_gb=max(0.0, _env_float("RECORDING_MAX_GB", 15.0)),
            recording_compress_after_hours=max(0.0, _env_float("RECORDING_COMPRESS_AFTER_HOURS", 0.0)),
            recording_compress_width=max(320, _env_int("RECORDING_COMPRESS_WIDTH", 1280)),
            snapshot_max_count=max(0, _env_int("SNAPSHOT_MAX_COUNT", 500)),
            ffmpeg_path=os.getenv("FFMPEG_PATH", "ffmpeg").strip() or "ffmpeg",
            analyzer_mode=mode,
            poll_interval_seconds=_env_float("POLL_INTERVAL_SECONDS", 7.0),
            yolo_model=os.getenv("YOLO_MODEL", "yolov8n.pt").strip(),
            yolo_confidence=_env_float("YOLO_CONFIDENCE", 0.35),
            phone_confidence=_env_float("PHONE_CONFIDENCE", 0.30),
            laptop_confidence=_env_float("LAPTOP_CONFIDENCE", 0.30),
            debug_min_confidence=_env_float("DEBUG_MIN_CONFIDENCE", 0.25),
            mouth_open_threshold=_env_float("MOUTH_OPEN_THRESHOLD", 0.18),
            talking_window_size=_env_int("TALKING_WINDOW_SIZE", 3),
            talking_min_hits=_env_int("TALKING_MIN_HITS", 2),
            vlm_enabled=vlm_enabled,
            vlm_provider=os.getenv("VLM_PROVIDER", "openai_compat").strip().lower() or "openai_compat",
            vlm_base_url=os.getenv("VLM_BASE_URL", "http://127.0.0.1:1234/v1").rstrip("/"),
            vlm_api_key=os.getenv("VLM_API_KEY", "").strip(),
            vlm_model=os.getenv("VLM_MODEL", "auto").strip() or "auto",
            vlm_interval_seconds=_env_float("VLM_INTERVAL_SECONDS", 45.0),
            vlm_min_cooldown_seconds=_env_float("VLM_MIN_COOLDOWN_SECONDS", 15.0),
            vlm_timeout_seconds=_env_float("VLM_TIMEOUT_SECONDS", 30.0),
            vlm_max_image_width=max(256, _env_int("VLM_MAX_IMAGE_WIDTH", 1024)),
            vlm_drink_guide=os.getenv("VLM_DRINK_GUIDE", "").strip(),
            db_path=Path(os.getenv("DB_PATH", "data/scribewatcher.db")),
            sink_url=os.getenv("SINK_URL", "").strip().rstrip("/"),
            sink_token=os.getenv("SINK_TOKEN", "").strip(),
            sink_push_interval_seconds=max(10.0, _env_float("SINK_PUSH_INTERVAL_SECONDS", 120.0)),
            sink_batch_max=max(1, min(500, _env_int("SINK_BATCH_MAX", 500))),
            sink_retention_days=max(0.0, _env_float("SINK_RETENTION_DAYS", 14.0)),
            server_host=os.getenv("SERVER_HOST", "0.0.0.0").strip(),
            server_port=_env_int("SERVER_PORT", 8765),
            api_token=os.getenv("API_TOKEN", "").strip(),
            event_debounce_seconds=_env_int("EVENT_DEBOUNCE_SECONDS", 300),
            known_meds=known_meds,
            settings_overrides_path=Path(
                os.getenv("SETTINGS_OVERRIDES_PATH", "").strip() or "data/settings-overrides.json"
            ),
            env_keys=frozenset(
                name
                for name in ("SAVE_DEBUG_SNAPSHOTS", "POLL_INTERVAL_SECONDS", "SINK_PUSH_INTERVAL_SECONDS")
                if (os.getenv(name) or "").strip()
            ),
        )
