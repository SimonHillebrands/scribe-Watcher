"""Strict RAM-only Reolink HTTP snapshot fetcher and in-memory JPEG decoder.

Privacy guarantee:
- Snapshot bytes are kept strictly in RAM and never written to disk.
- Camera credentials are redacted from all error messages and logs.
"""

from __future__ import annotations

import cv2
import httpx
import numpy as np

from scribewatcher.config import redact_url

_JPEG_SOI = b"\xff\xd8"


class SnapshotError(RuntimeError):
    """Raised when fetching or decoding a camera snapshot fails."""


def fetch_snapshot_bytes(
    url: str,
    *,
    client: httpx.Client | None = None,
    timeout: float = 10.0,
) -> bytes:
    """Fetch a single JPEG snapshot from the camera directly into RAM."""
    safe_url = redact_url(url)
    owns_client = client is None
    http = client or httpx.Client(timeout=timeout, follow_redirects=False)
    try:
        resp = http.get(url, timeout=timeout)
        resp.raise_for_status()
        payload = bytes(resp.content)
    except httpx.HTTPError as exc:
        raise SnapshotError(f"Snapshot request failed for {safe_url}: {type(exc).__name__}") from None
    finally:
        if owns_client:
            http.close()

    if len(payload) < 4 or not payload.startswith(_JPEG_SOI):
        raise SnapshotError(
            f"Camera at {safe_url} did not return a valid JPEG (got {len(payload)} bytes)"
        )
    return payload


def decode_jpeg_in_ram(jpeg_bytes: bytes) -> np.ndarray:
    """Decode JPEG bytes into an OpenCV BGR array strictly in memory."""
    if not jpeg_bytes:
        raise SnapshotError("Empty JPEG buffer")
    buf = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    del buf
    if frame is None or frame.size == 0:
        raise SnapshotError("Failed to decode JPEG snapshot in RAM")
    return frame
