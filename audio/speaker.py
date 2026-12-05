"""Offline local text-to-speech fallback using pyttsx3."""

from app.logging_config import get_logger

logger = get_logger("audio.speaker")

try:
    import pyttsx3
except ImportError:  # pragma: no cover - optional in server/docker environments
    pyttsx3 = None  # type: ignore[assignment]


class Speaker:
    """Offline English TTS wrapper around pyttsx3 with safe fallback."""

    def __init__(self, rate: int = 175) -> None:
        self.rate = rate

    @property
    def is_available(self) -> bool:
        return pyttsx3 is not None

    def say(self, text: str) -> bool:
        """Speak text synchronously via pyttsx3. Returns True if spoken."""
        if not text:
            return False

        if pyttsx3 is None:
            logger.info("[Offline TTS unavailable - text only]: %s", text)
            return False

        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)

            for voice in engine.getProperty("voices"):
                if "english" in voice.name.lower():
                    engine.setProperty("voice", voice.id)
                    break

            engine.say(text)
            engine.runAndWait()
            engine.stop()
            return True
        except Exception as exc:
            logger.error("Speaker error: %s", exc)
            return False
