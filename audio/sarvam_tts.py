"""Sarvam AI multilingual TTS client with persistent disk cache and daily cap."""

import argparse
import base64
import datetime
import hashlib
import json
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from app.logging_config import get_logger
from audio.messages import get_common_phrases, normalize_language
from audio.speaker import Speaker

logger = get_logger("audio.sarvam_tts")

try:
    from sarvamai import SarvamAI
except ImportError:  # pragma: no cover
    SarvamAI = None  # type: ignore[assignment]


class SarvamTTSService:
    """Synthesizes multilingual speech via Sarvam AI with disk caching, daily cap, and fallback."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        cache_dir: str = "audio/cache",
        model: str = "bulbul:v3",
        speaker: str = "priya",
        output_codec: str = "wav",
        pace: float = 1.05,
        daily_api_cap: int = 250,
        cache_only: bool = False,
        enable_pyttsx3_fallback: bool = True,
        pyttsx3_rate: int = 175,
    ) -> None:
        self.api_key = api_key
        self.cache_dir = Path(cache_dir)
        self.model = model
        self.speaker = speaker
        self.output_codec = output_codec
        self.pace = pace
        self.daily_api_cap = max(0, daily_api_cap)
        self.cache_only = cache_only
        self.fallback_speaker = Speaker(rate=pyttsx3_rate) if enable_pyttsx3_fallback else None
        self._client = None
        self._lock = threading.Lock()

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_hits = 0
        self.cache_misses = 0
        self.api_calls = 0
        self._daily_date = datetime.date.today().isoformat()
        self._daily_calls = 0
        self.cached_phrases_at_startup = self.count_cached_phrases()
        logger.info(
            "SarvamTTS startup cache: %d cached phrase files found in %s.",
            self.cached_phrases_at_startup,
            self.cache_dir,
        )

        if self.cache_only:
            logger.info("SarvamTTS running in public cache-only mode (live API disabled).")
        elif self.api_key and SarvamAI is not None:
            try:
                self._client = SarvamAI(api_subscription_key=self.api_key)
                logger.info(
                    "SarvamTTS initialized (model=%s, speaker=%s, daily_cap=%d)",
                    self.model,
                    self.speaker,
                    self.daily_api_cap,
                )
            except Exception as exc:
                logger.warning("Failed to initialize SarvamAI client: %s", exc)
        else:
            logger.info(
                "SarvamTTS running in cache/client-fallback mode (API key %s).",
                "present" if self.api_key else "not set",
            )

    @property
    def has_remote_tts(self) -> bool:
        return self._client is not None and not self.cache_only

    def count_cached_phrases(self) -> int:
        """Count non-empty cached audio files currently present on disk."""
        if not self.cache_dir.exists():
            return 0
        exts = {".wav", ".mp3", ".opus"}
        return sum(
            1
            for path in self.cache_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in exts and path.stat().st_size > 0
        )

    @property
    def daily_calls_used(self) -> int:
        with self._lock:
            today = datetime.date.today().isoformat()
            if today != self._daily_date:
                self._daily_date = today
                self._daily_calls = 0
            return self._daily_calls

    def _reserve_daily_quota(self) -> bool:
        with self._lock:
            today = datetime.date.today().isoformat()
            if today != self._daily_date:
                self._daily_date = today
                self._daily_calls = 0
            if self.daily_api_cap > 0 and self._daily_calls >= self.daily_api_cap:
                return False
            if self.daily_api_cap == 0:
                return False
            self._daily_calls += 1
            self.api_calls += 1
            return True

    @property
    def mime_type(self) -> str:
        codec = self.output_codec.lower()
        if codec == "mp3":
            return "audio/mpeg"
        if codec == "opus":
            return "audio/opus"
        return "audio/wav"

    def _cache_path(self, text: str, language: str) -> Path:
        lang = normalize_language(language)
        key_raw = f"{lang}|{self.model}|{self.speaker}|{self.output_codec}|{text}"
        digest = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:24]
        lang_dir = self.cache_dir / lang
        lang_dir.mkdir(parents=True, exist_ok=True)
        return lang_dir / f"{digest}.{self.output_codec}"

    def _read_cache(self, path: Path) -> Optional[bytes]:
        if path.exists() and path.stat().st_size > 0:
            self.cache_hits += 1
            return path.read_bytes()
        return None

    def _write_cache(self, path: Path, text: str, audio_bytes: bytes) -> None:
        path.write_bytes(audio_bytes)
        manifest_path = path.parent / "manifest.json"
        manifest: Dict[str, str] = {}
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                manifest = {}
        manifest[path.name] = text
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    def synthesize_bytes(self, text: str, language: str = "en-IN") -> Tuple[Optional[bytes], str]:
        """Return (audio_bytes, source) where source is 'cache', 'sarvam', 'cache_only', 'cap_reached', or 'fallback'."""
        if not text:
            return None, "empty"

        lang = normalize_language(language)
        cache_file = self._cache_path(text, lang)
        cached = self._read_cache(cache_file)
        if cached is not None:
            return cached, "cache"

        self.cache_misses += 1
        if self.cache_only:
            return None, "cache_only"
        if self._client is None:
            return None, "fallback"
        if not self._reserve_daily_quota():
            logger.warning("Daily Sarvam TTS cap (%d) reached; using client fallback.", self.daily_api_cap)
            return None, "cap_reached"

        # Sarvam REST API has a 2500-char limit
        clipped_text = text[:2400]
        try:
            response = self._client.text_to_speech.convert(
                text=clipped_text,
                target_language_code=lang,
                speaker=self.speaker,
                model=self.model,
                pace=self.pace,
                output_audio_codec=self.output_codec,
                enable_preprocessing=True,
            )
            if getattr(response, "audios", None):
                audio_bytes = base64.b64decode(response.audios[0])
                self._write_cache(cache_file, clipped_text, audio_bytes)
                return audio_bytes, "sarvam"
        except Exception as exc:
            logger.warning("Sarvam TTS request failed (%s); falling back.", exc)

        return None, "fallback"

    def synthesize_base64(self, text: str, language: str = "en-IN") -> Tuple[Optional[str], str]:
        """Return (base64_audio, source) for WebSocket JSON transport."""
        audio_bytes, source = self.synthesize_bytes(text, language=language)
        if audio_bytes is None:
            return None, source
        return base64.b64encode(audio_bytes).decode("ascii"), source

    def speak_local(self, text: str, language: str = "en-IN") -> str:
        """Speak locally using pyttsx3 fallback if Sarvam audio isn't played externally."""
        if self.fallback_speaker is not None and self.fallback_speaker.say(text):
            return "pyttsx3"
        return "text-only"

    def prewarm(self, languages: Optional[List[str]] = None) -> Dict[str, int]:
        """Pre-generate cached audio for common templated phrases."""
        langs = languages or ["en-IN", "hi-IN", "bn-IN"]
        counts: Dict[str, int] = {}
        for lang in langs:
            norm = normalize_language(lang)
            generated = 0
            for phrase in get_common_phrases(norm):
                audio_bytes, source = self.synthesize_bytes(phrase, language=norm)
                if audio_bytes is not None and source in {"sarvam", "cache"}:
                    generated += 1
            counts[norm] = generated
        return counts


def main() -> None:
    from app.config import load_settings

    parser = argparse.ArgumentParser(description="Pre-warm EchoSight Sarvam TTS phrase cache")
    parser.add_argument("--prewarm", nargs="+", default=["en-IN", "hi-IN", "bn-IN"])
    args = parser.parse_args()

    cfg = load_settings()
    svc = SarvamTTSService(
        api_key=cfg.sarvam_api_key,
        cache_dir=cfg.audio.audio_cache_dir,
        model=cfg.audio.sarvam_model,
        speaker=cfg.audio.sarvam_speaker,
        output_codec=cfg.audio.sarvam_output_codec,
        pace=cfg.audio.sarvam_pace,
        daily_api_cap=cfg.audio.daily_sarvam_tts_cap,
        cache_only=False,
    )
    counts = svc.prewarm(args.prewarm)
    print("Pre-warmed cached phrases:", counts)


if __name__ == "__main__":
    main()
