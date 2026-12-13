"""Tests for the generic plug-and-play VLMAnalyzer (OpenAI-compat / LM Studio / Gemini / Anthropic)."""

from __future__ import annotations

import json
import unittest

import cv2
import httpx
import numpy as np

from scribewatcher.analyzers.vlm import (
    VLMAnalyzer,
    build_system_prompt,
    normalize_vlm_output,
    prepare_jpeg_for_vlm,
)
from scribewatcher.config import Settings


def _sample_jpeg(width: int = 1600, height: int = 900) -> bytes:
    img = np.full((height, width, 3), (40, 60, 80), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class TestVLMAnalyzer(unittest.TestCase):
    def test_prepare_jpeg_downscales_wide_frames(self) -> None:
        raw = _sample_jpeg(1600, 900)
        shrunk = prepare_jpeg_for_vlm(jpeg_bytes=raw, max_width=800)
        decoded = cv2.imdecode(np.frombuffer(shrunk, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape[1], 800)
        self.assertEqual(decoded.shape[0], 450)

    def test_normalize_vlm_output_and_prompt_guide(self) -> None:
        prompt = build_system_prompt("blue bottle = water; ceramic mug = coffee")
        self.assertIn("blue bottle = water", prompt)

        norm = normalize_vlm_output(
            {
                "presence": True,
                "activity": "WORKING",
                "posture": "good",
                "drink_detected": True,
                "drink_type": "coffee",
                "drinking_now": True,
                "summary": "Sipping coffee at desk",
            }
        )
        self.assertEqual(norm["activity"], "working")
        self.assertEqual(norm["drink_type"], "coffee")
        self.assertTrue(norm["drinking_now"])

        no_drink = normalize_vlm_output({"presence": True, "drink_detected": False, "drink_type": "beer"})
        self.assertEqual(no_drink["drink_type"], "none")

    def test_openai_compat_auto_model_discovery_and_json(self) -> None:
        seen_requests: list[tuple[str, str, dict | None]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8")) if request.content else None
            seen_requests.append((request.method, str(request.url), body))
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": [{"id": "qwen2.5-vl-7b-instruct"}]})
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "presence": True,
                                        "activity": "working",
                                        "posture": "leaning",
                                        "phone_detected": False,
                                        "drink_detected": True,
                                        "drink_type": "beer",
                                        "drinking_now": False,
                                        "summary": "Working on laptop with a beer bottle on desk",
                                    }
                                )
                            }
                        }
                    ]
                },
            )

        transport = httpx.MockTransport(_handler)
        client = httpx.Client(transport=transport)
        settings = Settings(
            vlm_provider="openai_compat",
            vlm_base_url="http://127.0.0.1:1234/v1",
            vlm_model="auto",
            vlm_max_image_width=640,
        )
        analyzer = VLMAnalyzer(settings, http_client=client)
        obs = analyzer.analyze(None, _sample_jpeg(1280, 720))

        self.assertEqual(seen_requests[0][0], "GET")
        self.assertTrue(seen_requests[0][1].endswith("/v1/models"))
        self.assertEqual(seen_requests[1][2]["model"], "qwen2.5-vl-7b-instruct")
        self.assertEqual(obs.activity, "working")
        self.assertTrue(obs.cup_detected)
        self.assertEqual(obs.meta["drink_type"], "beer")
        self.assertEqual(obs.posture_score, 65.0)
        client.close()

    def test_anthropic_native_provider(self) -> None:
        captured: dict = {}

        def _handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["api_key"] = request.headers.get("x-api-key")
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "content": [
                        {
                            "type": "text",
                            "text": '{"presence": true, "activity": "phone", "posture": "slouched", "phone_detected": true, "drink_detected": true, "drink_type": "water", "drinking_now": true, "summary": "Sipping water while checking phone"}',
                        }
                    ]
                },
            )

        client = httpx.Client(transport=httpx.MockTransport(_handler))
        settings = Settings(
            vlm_provider="anthropic",
            vlm_base_url="https://api.anthropic.com/v1",
            vlm_api_key="test-key",
            vlm_model="claude-haiku-4-5",
        )
        analyzer = VLMAnalyzer(settings, http_client=client)
        obs = analyzer.analyze(None, _sample_jpeg(800, 450))

        self.assertEqual(captured["url"], "https://api.anthropic.com/v1/messages")
        self.assertEqual(captured["api_key"], "test-key")
        self.assertEqual(captured["body"]["messages"][0]["content"][0]["type"], "image")
        self.assertEqual(obs.activity, "phone")
        self.assertTrue(obs.drinking_detected)
        self.assertEqual(obs.meta["drink_type"], "water")
        client.close()


if __name__ == "__main__":
    unittest.main()
