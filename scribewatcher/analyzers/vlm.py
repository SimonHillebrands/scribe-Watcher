"""Provider-agnostic VLM analyzer supporting local servers (LM Studio, Ollama, llama-server)
and frontier APIs (OpenAI, Gemini OpenAI-compat, OpenRouter, Anthropic) interchangeably.

Privacy note:
- Resizes & base64-encodes JPEG frames strictly in RAM and clears payloads immediately.
- Never writes frames to disk or logs image bytes.
"""

from __future__ import annotations

import base64
import json
import re
import time
from typing import Any, Sequence

import cv2
import httpx
import numpy as np

from scribewatcher.analyzers import ObservationResult
from scribewatcher.config import Settings

_BASE_SYSTEM_PROMPT = (
    "You are a desk habit and drink classifier. Analyze the desk image(s) and respond ONLY "
    "with a single JSON object with these exact keys:\n"
    '  "presence": boolean (is a person visible at/near the desk),\n'
    '  "activity": one of ["working", "meeting", "phone", "idle", "away"],\n'
    '  "posture": one of ["good", "leaning", "slouched", "unknown"],\n'
    '  "phone_detected": boolean (person holding/looking at a smartphone),\n'
    '  "drink_detected": boolean (cup, mug, bottle, can, or glass visible in desk/person area),\n'
    '  "drink_type": one of ["coffee", "water", "tea", "beer", "wine", "soda", "energy_drink", "none", "unknown"],\n'
    '  "drinking_now": boolean (person is actively holding a drink up to drink/sip),\n'
    '  "summary": short <=15 word neutral description of what the person is doing.\n'
    "Rules:\n"
    "- If no drink is visible near the person/desk, set drink_detected=false and drink_type=\"none\".\n"
    "- If a drink container is opaque and ambiguous, prefer \"unknown\" unless visually clear or matched by the user's container guide.\n"
    "- Do not include markdown fences or any text outside the JSON object."
)

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_VALID_ACTIVITIES = {"working", "meeting", "phone", "idle", "away"}
_VALID_DRINKS = {"coffee", "water", "tea", "beer", "wine", "soda", "energy_drink", "none", "unknown"}
_POSTURE_MAP = {"good": 88.0, "leaning": 65.0, "slouched": 42.0}


def build_system_prompt(drink_guide: str = "") -> str:
    if not drink_guide.strip():
        return _BASE_SYSTEM_PROMPT
    return (
        f"{_BASE_SYSTEM_PROMPT}\n"
        f"User's personal drink container guide: {drink_guide.strip()}"
    )


def parse_vlm_json(text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from a VLM response string."""
    cleaned = text.strip()
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    match = _JSON_BLOCK_RE.search(cleaned)
    if not match:
        raise ValueError("VLM response did not contain a JSON object")
    data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("VLM JSON payload must be an object")
    return data


def normalize_vlm_output(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize arbitrary VLM JSON into a predictable schema."""
    presence = bool(raw.get("presence", False))
    activity = str(raw.get("activity", "away" if not presence else "working")).strip().lower()
    if activity not in _VALID_ACTIVITIES:
        activity = "working" if presence else "away"
    if not presence:
        activity = "away"

    posture = str(raw.get("posture", "unknown")).strip().lower()
    if posture not in {"good", "leaning", "slouched", "unknown"}:
        posture = "unknown"

    drink_detected = bool(raw.get("drink_detected", raw.get("cup_detected", False)))
    drink_type = str(raw.get("drink_type", "none" if not drink_detected else "unknown")).strip().lower()
    if drink_type not in _VALID_DRINKS:
        drink_type = "unknown" if drink_detected else "none"
    if not drink_detected:
        drink_type = "none"

    return {
        "presence": presence,
        "activity": activity,
        "posture": posture,
        "phone_detected": bool(raw.get("phone_detected", activity == "phone")),
        "drink_detected": drink_detected,
        "drink_type": drink_type,
        "drinking_now": bool(raw.get("drinking_now", False)),
        "summary": str(raw.get("summary", "")).strip()[:160],
    }


def prepare_jpeg_for_vlm(
    *,
    frame_bgr: np.ndarray | None = None,
    jpeg_bytes: bytes | None = None,
    max_width: int = 1024,
    jpeg_quality: int = 82,
) -> bytes:
    """Downscale image in RAM to max_width so local 8B VLMs & cloud APIs stay fast and cheap."""
    img = frame_bgr
    if img is None:
        if jpeg_bytes is None:
            raise ValueError("prepare_jpeg_for_vlm requires frame_bgr or jpeg_bytes")
        buf = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        del buf
        if img is None or img.size == 0:
            raise ValueError("Failed to decode JPEG bytes for VLM")

    h, w = img.shape[:2]
    if max_width > 0 and w > max_width:
        scale = max_width / float(w)
        resized = cv2.resize(
            img,
            (max_width, int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = img

    ok, encoded = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if resized is not img:
        del resized
    if not ok:
        raise RuntimeError("Failed to encode JPEG for VLM in RAM")
    return encoded.tobytes()


class VLMAnalyzer:
    """Generic VLM client supporting OpenAI-compatible servers (LM Studio, Ollama, OpenAI,
    Gemini OpenAI-compat, OpenRouter) and native Anthropic Messages API."""

    name = "vlm"

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=settings.vlm_timeout_seconds)
        self._resolved_model: str | None = None

    def resolve_model(self) -> str:
        """Resolve VLM_MODEL (auto-queries /v1/models when set to 'auto', ideal for LM Studio)."""
        if self._resolved_model:
            return self._resolved_model
        configured = self.settings.vlm_model.strip()
        if configured and configured.lower() != "auto":
            self._resolved_model = configured
            return configured

        if self.settings.vlm_provider == "anthropic":
            self._resolved_model = "claude-haiku-4-5"
            return self._resolved_model

        headers = self._auth_headers()
        try:
            resp = self._client.get(f"{self.settings.vlm_base_url}/models", headers=headers)
            resp.raise_for_status()
            data = resp.json().get("data", [])
            if data and isinstance(data, list):
                model_id = str(data[0].get("id", "")).strip()
                if model_id:
                    self._resolved_model = model_id
                    return model_id
        except Exception:
            pass
        return "local-model"

    def _auth_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        key = self.settings.vlm_api_key.strip()
        if self.settings.vlm_provider == "anthropic":
            if key:
                headers["x-api-key"] = key
            headers["anthropic-version"] = "2023-06-01"
        else:
            if key:
                headers["Authorization"] = f"Bearer {key}"
        return headers

    def query_semantic_json(
        self,
        frame_bgr: np.ndarray | None = None,
        jpeg_bytes: bytes | None = None,
        *,
        extra_jpegs: Sequence[bytes] = (),
        prompt_hint: str = "",
    ) -> tuple[dict[str, Any], float]:
        """Send 1+ in-RAM JPEG image(s) to the configured VLM and return (normalized_json, ms)."""
        t0 = time.perf_counter()
        primary_jpg = prepare_jpeg_for_vlm(
            frame_bgr=frame_bgr,
            jpeg_bytes=jpeg_bytes,
            max_width=self.settings.vlm_max_image_width,
        )
        all_jpegs = [primary_jpg, *extra_jpegs]
        b64_images = [base64.b64encode(j).decode("ascii") for j in all_jpegs]
        del primary_jpg, all_jpegs

        model_name = self.resolve_model()
        sys_prompt = build_system_prompt(self.settings.vlm_drink_guide)
        user_text = "Classify the current desk state, posture, and any drinks as JSON."
        if len(b64_images) > 1:
            user_text += " Image 1 is the full desk view; additional image(s) are close-up crops."
        if prompt_hint.strip():
            user_text += f" Context: {prompt_hint.strip()}"

        headers = self._auth_headers()
        payload: dict[str, Any] = {}
        try:
            if self.settings.vlm_provider == "anthropic":
                content_blocks: list[dict[str, Any]] = [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": b64,
                        },
                    }
                    for b64 in b64_images
                ]
                content_blocks.append({"type": "text", "text": user_text})
                payload = {
                    "model": model_name,
                    "max_tokens": 250,
                    "temperature": 0.1,
                    "system": sys_prompt,
                    "messages": [{"role": "user", "content": content_blocks}],
                }
                base = self.settings.vlm_base_url or "https://api.anthropic.com/v1"
                resp = self._client.post(f"{base}/messages", headers=headers, json=payload)
                resp.raise_for_status()
                body = resp.json()
                text_parts = [
                    blk.get("text", "")
                    for blk in body.get("content", [])
                    if isinstance(blk, dict) and blk.get("type") == "text"
                ]
                raw_text = "\n".join(text_parts)
            else:
                content_blocks = [{"type": "text", "text": user_text}]
                for b64 in b64_images:
                    content_blocks.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        }
                    )
                payload = {
                    "model": model_name,
                    "temperature": 0.1,
                    "max_tokens": 250,
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": content_blocks},
                    ],
                }
                resp = self._client.post(
                    f"{self.settings.vlm_base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
                resp.raise_for_status()
                body = resp.json()
                raw_text = body["choices"][0]["message"]["content"]
        finally:
            b64_images.clear()
            payload.clear()

        parsed = normalize_vlm_output(parse_vlm_json(raw_text))
        parsed["_model"] = model_name
        parsed["_provider"] = self.settings.vlm_provider
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return parsed, elapsed_ms

    def analyze(
        self,
        frame_bgr: np.ndarray | None,
        jpeg_bytes: bytes | None = None,
    ) -> ObservationResult:
        parsed, elapsed_ms = self.query_semantic_json(frame_bgr, jpeg_bytes)
        presence = parsed["presence"]
        activity = parsed["activity"]
        posture_score = _POSTURE_MAP.get(parsed["posture"]) if presence else None

        meta: dict[str, Any] = {}
        if parsed["drink_type"] not in {"none", ""}:
            meta["drink_type"] = parsed["drink_type"]

        return ObservationResult(
            presence=presence,
            activity=activity,
            confidence=0.85 if presence else 0.0,
            posture_score=posture_score,
            phone_detected=parsed["phone_detected"],
            cup_detected=parsed["drink_detected"],
            drinking_detected=parsed["drinking_now"],
            talking_proxy=(activity == "meeting"),
            person_count=1 if presence else 0,
            inference_ms=elapsed_ms,
            analyzer=self.name,
            vlm_data=parsed,
            meta=meta,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
