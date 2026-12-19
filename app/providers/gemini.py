"""Google Gemini API free-tier vision provider via async httpx."""

import base64
from typing import Dict, List, Optional

import httpx

from app.providers.base import (
    ProviderTimeoutError,
    ProviderUnavailableError,
    VisionProvider,
    format_user_prompt,
    raise_for_provider_status,
)


class GeminiVisionProvider(VisionProvider):
    """Calls Gemini generateContent REST v1beta with inline JPEG image bytes."""

    name = "gemini"
    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: Optional[str],
        model: str = "gemini-3.5-flash-lite",
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self._transport = transport

    async def answer(
        self,
        image_bytes: bytes,
        question: str,
        language: str,
        detections: List[Dict[str, str]],
        system_prompt: str,
        max_output_tokens: int = 160,
        timeout_seconds: float = 12.0,
    ) -> str:
        if not self.api_key:
            raise ProviderUnavailableError("GEMINI_API_KEY is not configured")

        url = f"{self.BASE_URL}/{self.model}:generateContent"
        image_b64 = base64.b64encode(image_bytes).decode("ascii")
        payload = {
            "systemInstruction": {
                "parts": [{"text": system_prompt}],
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": format_user_prompt(question, language, detections)},
                        {
                            "inlineData": {
                                "mimeType": "image/jpeg",
                                "data": image_b64,
                            }
                        },
                    ],
                }
            ],
            "generationConfig": {
                "maxOutputTokens": max_output_tokens,
                "temperature": 0.2,
            },
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(timeout_seconds),
                transport=self._transport,
            ) as client:
                response = await client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError("Gemini request timed out") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(f"Gemini transport error: {type(exc).__name__}") from exc

        raise_for_provider_status(self.name, response)

        try:
            data = response.json()
            candidates = data.get("candidates") or []
            parts = candidates[0]["content"]["parts"]
            text_chunks = [
                p.get("text", "")
                for p in parts
                if isinstance(p, dict) and p.get("text") and not p.get("thought")
            ]
            answer = " ".join(text_chunks).strip()
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderUnavailableError("Gemini returned unexpected response shape") from exc

        if not answer:
            raise ProviderUnavailableError("Gemini returned empty response")
        return answer
