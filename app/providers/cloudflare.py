"""Cloudflare Workers AI optional vision fallback provider via async httpx."""

from typing import Dict, List, Optional

import httpx

from app.providers.base import (
    ProviderTimeoutError,
    ProviderUnavailableError,
    VisionProvider,
    format_user_prompt,
    raise_for_provider_status,
)


class CloudflareVisionProvider(VisionProvider):
    """Calls Cloudflare Workers AI REST API for vision models such as Llama 3.2 11B Vision."""

    name = "cloudflare"
    BASE_URL = "https://api.cloudflare.com/client/v4/accounts"

    def __init__(
        self,
        api_token: Optional[str],
        account_id: Optional[str],
        model: str = "@cf/meta/llama-3.2-11b-vision-instruct",
        enabled: bool = False,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.api_token = api_token
        self.account_id = account_id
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
            raise ProviderUnavailableError("Cloudflare Workers AI provider is disabled")
        if not self.api_token or not self.account_id:
            raise ProviderUnavailableError(
                "CLOUDFLARE_API_TOKEN or CLOUDFLARE_ACCOUNT_ID is not configured"
            )

        url = f"{self.BASE_URL}/{self.account_id}/ai/run/{self.model}"
        payload = {
            "prompt": f"{system_prompt}\n\n{format_user_prompt(question, language, detections)}",
            "image": list(image_bytes),
            "max_tokens": max_output_tokens,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_token}",
        }

        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(timeout_seconds),
                transport=self._transport,
            ) as client:
                response = await client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError("Cloudflare Workers AI request timed out") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(
                f"Cloudflare transport error: {type(exc).__name__}"
            ) from exc

        raise_for_provider_status(self.name, response)

        try:
            data = response.json()
            result = data.get("result") or {}
            answer = str(result.get("response") or result.get("text") or "").strip()
        except (ValueError, AttributeError, TypeError) as exc:
            raise ProviderUnavailableError(
                "Cloudflare Workers AI returned unexpected response shape"
            ) from exc

        if not answer:
            raise ProviderUnavailableError("Cloudflare Workers AI returned empty response")
        return answer
