"""Synthetic analyzer for offline testing and dashboard verification."""

from __future__ import annotations

import math
import time

import numpy as np

from scribewatcher.analyzers import ObservationResult


class MockAnalyzer:
    """Produces deterministic, realistic desk observations without a camera or ML weights."""

    name = "mock"

    def __init__(self) -> None:
        self._step = 0

    def analyze(
        self,
        frame_bgr: np.ndarray | None = None,
        jpeg_bytes: bytes | None = None,
    ) -> ObservationResult:
        del frame_bgr, jpeg_bytes
        t0 = time.perf_counter()
        idx = self._step
        self._step += 1

        # Cycle through realistic desk states
        slot = idx % 12
        if slot in {0, 1, 2, 3, 4}:
            activity = "working"
            presence = True
            phone = False
            talking = False
            posture = 84.0 + 6.0 * math.sin(idx * 0.7)
            mar = 0.06
        elif slot in {5, 6}:
            activity = "meeting"
            presence = True
            phone = False
            talking = True
            posture = 80.0
            mar = 0.24
        elif slot == 7:
            activity = "phone"
            presence = True
            phone = True
            talking = False
            posture = 62.0
            mar = 0.05
        elif slot in {8, 9}:
            activity = "working"
            presence = True
            phone = False
            talking = False
            posture = 76.0
            mar = 0.05
        elif slot == 10:
            activity = "idle"
            presence = True
            phone = False
            talking = False
            posture = 54.0
            mar = 0.04
        else:
            activity = "away"
            presence = False
            phone = False
            talking = False
            posture = None
            mar = None

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0 + 1.2, 1)
        return ObservationResult(
            presence=presence,
            activity=activity,
            confidence=0.92 if presence else 0.0,
            posture_score=round(posture, 1) if posture is not None else None,
            slouch_angle=round((100.0 - posture) * 0.45, 1) if posture is not None else None,
            head_yaw=4.0 if activity == "working" else (-18.0 if activity == "idle" else 0.0),
            head_pitch=8.0 if activity != "phone" else 28.0,
            phone_detected=phone,
            cup_detected=(slot % 3 != 0 and presence),
            talking_proxy=talking,
            mouth_open_ratio=mar,
            person_count=1 if presence else 0,
            inference_ms=elapsed_ms,
            analyzer=self.name,
            meta={"mock_step": idx},
        )

    def close(self) -> None:
        return None
