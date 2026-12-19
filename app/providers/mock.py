"""Mock vision provider for offline development and automated testing."""

from typing import Callable, Dict, List, Optional

from app.providers.base import VisionProvider


class MockVisionProvider(VisionProvider):
    """Deterministic mock provider returning safe, grounded test replies."""

    name = "mock"

    def __init__(
        self,
        response_fn: Optional[Callable[[bytes, str, str, List[Dict[str, str]]], str]] = None,
    ) -> None:
        self._response_fn = response_fn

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
        if self._response_fn is not None:
            return self._response_fn(image_bytes, question, language, detections)

        q_lower = question.lower()
        if "blurry" in q_lower or "retake" in q_lower:
            if language == "hi-IN":
                return "RETAKE: फोटो धुंधली है। कृपया कैमरे को थोड़ा पास और स्थिर रखें।"
            return "RETAKE: The photo looks blurry. Please hold the camera steadier and closer."

        det_summary = ""
        if detections:
            first = detections[0]
            label = first.get("label", "object")
            direction = first.get("direction", "ahead")
            distance = first.get("distance", "near")
            det_summary = f"{label} {direction} ({distance})"

        if language == "hi-IN":
            if det_summary:
                return f"मॉक उत्तर: आपके सामने {detections[0].get('label', 'वस्तु')} दिखाई दे रही है। अधिक स्पष्ट जानकारी के लिए कैमरे को स्थिर रखें।"
            return "मॉक उत्तर: अभी लेबल साफ दिखाई नहीं दे रहा है। कृपया प्रोडक्ट को कैमरे के थोड़ा पास लाएं।"

        if det_summary:
            return f"Mock answer: I see {det_summary} in view. Hold the item closer if you want me to read small print."
        return "Mock answer: I cannot read small label details clearly yet. Try holding the item closer with better light."
