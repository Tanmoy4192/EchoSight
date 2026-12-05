import base64
from pathlib import Path
from types import SimpleNamespace

from audio.messages import (
    format_alert,
    format_find_object,
    format_navigation,
    get_common_phrases,
    normalize_language,
)
from audio.sarvam_tts import SarvamTTSService


def test_multilingual_alert_formatting():
    en = format_alert("person", "ahead", "very close", language="en-IN")
    hi = format_alert("person", "ahead", "very close", language="hi-IN")
    bn = format_alert("person", "ahead", "very close", language="bn-IN")
    ta = format_alert("chair", "left", "near", language="ta-IN")

    assert "Warning." in en and "person" in en
    assert "व्यक्ति" in hi and "आगे" in hi
    assert "মানুষ" in bn and "সামনে" in bn
    assert "நாற்காலி" in ta
    assert normalize_language("unknown") == "en-IN"
    assert format_navigation("move_left", "hi-IN") != "move_left"
    assert "chair" in format_find_object("chair", "right", "near", found=True, language="en-IN")
    assert len(get_common_phrases("en-IN")) > 10


def test_sarvam_tts_cache_hit_and_fallback(tmp_path: Path):
    # Without API key, returns fallback cleanly
    svc_offline = SarvamTTSService(api_key=None, cache_dir=str(tmp_path), enable_pyttsx3_fallback=False)
    audio, source = svc_offline.synthesize_base64("person ahead", language="en-IN")
    assert audio is None
    assert source == "fallback"

    # With mocked Sarvam client, first call hits API and second hits disk cache
    fake_wav = b"RIFF0000WAVEfmt "
    b64_wav = base64.b64encode(fake_wav).decode("ascii")

    class FakeTTSClient:
        def __init__(self):
            self.calls = 0

        def convert(self, **kwargs):
            self.calls += 1
            return SimpleNamespace(audios=[b64_wav])

    svc = SarvamTTSService(api_key="dummy", cache_dir=str(tmp_path), enable_pyttsx3_fallback=False)
    fake_endpoint = FakeTTSClient()
    svc._client = SimpleNamespace(text_to_speech=fake_endpoint)

    out1, src1 = svc.synthesize_bytes("person, ahead, near", language="hi-IN")
    out2, src2 = svc.synthesize_bytes("person, ahead, near", language="hi-IN")

    assert out1 == fake_wav and src1 == "sarvam"
    assert out2 == fake_wav and src2 == "cache"
    assert fake_endpoint.calls == 1


def test_sarvam_tts_daily_cap_and_cache_only(tmp_path: Path):
    fake_wav = b"RIFF0000WAVEfmt "
    b64_wav = base64.b64encode(fake_wav).decode("ascii")

    class FakeTTSClient:
        def __init__(self):
            self.calls = 0

        def convert(self, **kwargs):
            self.calls += 1
            return SimpleNamespace(audios=[b64_wav])

    svc = SarvamTTSService(
        api_key="dummy",
        cache_dir=str(tmp_path),
        daily_api_cap=1,
        enable_pyttsx3_fallback=False,
    )
    fake_ep = FakeTTSClient()
    svc._client = SimpleNamespace(text_to_speech=fake_ep)

    _, s1 = svc.synthesize_bytes("chair, left, near", language="en-IN")
    _, s2 = svc.synthesize_bytes("car, ahead, very close", language="en-IN")
    _, s3 = svc.synthesize_bytes("chair, left, near", language="en-IN")

    assert s1 == "sarvam"
    assert s2 == "cap_reached"
    assert s3 == "cache"
    assert fake_ep.calls == 1

    # Public cache-only mode never calls live API even on miss
    svc_pub = SarvamTTSService(
        api_key="dummy",
        cache_dir=str(tmp_path),
        cache_only=True,
        enable_pyttsx3_fallback=False,
    )
    _, s_pub_hit = svc_pub.synthesize_bytes("chair, left, near", language="en-IN")
    _, s_pub_miss = svc_pub.synthesize_bytes("bottle, right, near", language="en-IN")
    assert s_pub_hit == "cache"
    assert s_pub_miss == "cache_only"
