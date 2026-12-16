"""Frame analyzer interfaces and structured observation result."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from scribewatcher.config import Settings


@dataclass
class ObservationResult:
    """Structured metadata extracted from a single in-RAM frame (zero pixel data)."""

    presence: bool
    activity: str  # away | working | meeting | phone | idle
    confidence: float | None = None
    posture_score: float | None = None
    slouch_angle: float | None = None
    head_yaw: float | None = None
    head_pitch: float | None = None
    phone_detected: bool = False
    cup_detected: bool = False
    laptop_detected: bool = False
    laptop_conf: float | None = None
    scene_delta: float | None = None  # mean abs pixel diff vs previous poll frame, 0..1; set by the poller
    drinking_detected: bool = False
    talking_proxy: bool = False
    mouth_open_ratio: float | None = None
    person_count: int = 0
    inference_ms: float = 0.0
    analyzer: str = "cv"
    vlm_data: dict[str, Any] | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    debug_frame: np.ndarray | None = field(default=None, repr=False)


class FrameAnalyzer(Protocol):
    """Protocol implemented by CV, VLM, and Mock analyzers."""

    name: str

    def analyze(
        self,
        frame_bgr: np.ndarray | None,
        jpeg_bytes: bytes | None = None,
    ) -> ObservationResult: ...

    def close(self) -> None: ...


def build_analyzer(settings: Settings) -> FrameAnalyzer:
    """Create the configured primary frame analyzer."""
    mode = settings.analyzer_mode.lower()
    if mode == "mock":
        from scribewatcher.analyzers.mock import MockAnalyzer

        return MockAnalyzer()
    if mode == "vlm":
        from scribewatcher.analyzers.vlm import VLMAnalyzer

        return VLMAnalyzer(settings)
    if mode in {"cv", "hybrid"}:
        from scribewatcher.analyzers.cv import CVAnalyzer

        return CVAnalyzer(settings)
    raise ValueError(f"Unsupported ANALYZER_MODE: {settings.analyzer_mode!r}")
