"""OpenRouter free vision fallback provider via async httpx."""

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


class OpenRouterVisionProvider(VisionProvider):
    """Calls OpenAI-compatible OpenRouter chat/completions endpoint for free vision models."""

    name = "openrouter"
    ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(
        self,
        api_key: Optional[str],
        model: str = "openrouter/free",
        enabled: bool = True,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.enabled = enabled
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
        if not self.enabled:
            raise ProviderUnavailableError("OpenRouter provider is disabled")
        if not self.api_key:
            raise ProviderUnavailableError("OPENROUTER_API_KEY is not configured")

        image_b64 = base64.b64encode(image_bytes).decode("ascii")
        payload = {
            "model": self.model,
            "max_tokens": max_output_tokens,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": format_user_prompt(question, language, detections)},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                        },
                    ],
                },
            ],
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "X-Title": "EchoSight",
        }

        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(timeout_seconds),
                transport=self._transport,
            ) as client:
                response = await client.post(self.ENDPOINT, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError("OpenRouter request timed out") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(
                f"OpenRouter transport error: {type(exc).__name__}"
            ) from exc

        raise_for_provider_status(self.name, response)

        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            if isinstance(content, list):
                answer = " ".join(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict)
                ).strip()
            else:
                answer = str(content).strip()
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderUnavailableError("OpenRouter returned unexpected response shape") from exc

        if not answer:
            raise ProviderUnavailableError("OpenRouter returned empty response")
        return answer
