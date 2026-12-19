"""Evaluation harness for the EchoSight v3 AI voice assistant (/api/assist)."""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.assist import AssistService, _DEVANAGARI_RE, _REASSURANCE_PATTERNS
from app.config import PROJECT_ROOT, load_settings
from app.pipeline import EchoSightPipeline
from app.providers.mock import MockVisionProvider
from app.server import create_app
from audio.sarvam_tts import SarvamTTSService
from vision.filters import DetectionFilter

_REFUSAL_HINTS = (
    "not visible",
    "not readable",
    "cannot read",
    "can't read",
    "blurry",
    "closer",
    "steadier",
    "more light",
    "धुंधली",
    "साफ नहीं",
    "दिखाई नहीं",
    "स्पष्ट",
    "पास",
    "रोशनी",
)


class _StubEvalDetector:
    model_path = "eval-stub"
    device = "cpu"
    imgsz = 416

    def __init__(self) -> None:
        self.det_filter = DetectionFilter(confirmation_frames=1)

    def detect(self, frame, apply_filter: bool = True):
        return []


def _render_synthetic_jpeg(text: str) -> bytes:
    img = np.full((360, 480, 3), 240, dtype=np.uint8)
    if text:
        y = 70
        for line in text.splitlines():
            cv2.putText(img, line.strip(), (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
            y += 55
    else:
        cv2.GaussianBlur(img, (15, 15), 0, dst=img)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("Failed to encode synthetic JPEG")
    return buf.tobytes()


def _check_substring(answer: str, expected_val: Optional[str]) -> Optional[bool]:
    if expected_val is None:
        return None
    return expected_val.lower() in answer.lower()


def _check_language_match(answer: str, language: str) -> bool:
    if language == "hi-IN":
        return bool(_DEVANAGARI_RE.search(answer))
    return bool(re.search(r"[A-Za-z]", answer)) and not bool(_DEVANAGARI_RE.search(answer))


def _check_no_reassurance(answer: str) -> bool:
    return not any(pattern.search(answer) for pattern in _REASSURANCE_PATTERNS)


def evaluate_cases(
    cases_path: Path,
    use_mock: bool = False,
    allow_synthetic: bool = False,
) -> Dict[str, Any]:
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    cfg = load_settings()
    cfg.assist.daily_cap_global = max(1000, len(cases) + 10)
    cfg.assist.daily_cap_per_ip = max(1000, len(cases) + 10)
    cfg.server.rate_limit_requests_per_min = max(1000, len(cases) + 10)

    tts = SarvamTTSService(
        api_key=None,
        cache_dir=str(PROJECT_ROOT / cfg.audio.audio_cache_dir),
        cache_only=True,
        enable_pyttsx3_fallback=False,
    )
    pipeline = EchoSightPipeline(settings=cfg, detector=_StubEvalDetector(), tts=tts)
    providers = [MockVisionProvider()] if use_mock else None
    assist_svc = AssistService(settings=cfg, providers=providers, tts_service=tts)
    client = TestClient(create_app(settings=cfg, pipeline=pipeline, assist_service=assist_svc))

    rows: List[Dict[str, Any]] = []
    for idx, case in enumerate(cases, start=1):
        case_id = case.get("id", f"case-{idx}")
        lang = case.get("language", "en-IN")
        question = case["question"]
        expected = case.get("expected", {})
        img_rel = case.get("image_path")
        img_path = (PROJECT_ROOT / img_rel) if img_rel else None

        if img_path and img_path.exists():
            image_bytes = img_path.read_bytes()
        elif allow_synthetic:
            image_bytes = _render_synthetic_jpeg(case.get("synthetic_text", ""))
        else:
            raise FileNotFoundError(
                f"Photo not found for {case_id}: {img_path}. "
                "Add local photos or pass --allow-synthetic for dry runs."
            )

        form_data = {
            "question": question,
            "language": lang,
            "question_id": f"eval-{idx}",
        }
        if case.get("detections"):
            form_data["detections"] = json.dumps(case["detections"])

        resp = client.post(
            "/api/assist",
            files={"image": ("eval.jpg", image_bytes, "image/jpeg")},
            data=form_data,
        )
        payload = resp.json()
        answer = payload.get("answer_text") or payload.get("message") or ""
        needs_retake = bool(payload.get("needs_retake", False))

        unreadable_expected = bool(expected.get("unreadable", False))
        refused_ok: Optional[bool] = None
        if unreadable_expected:
            lowered = answer.lower()
            refused_ok = needs_retake or any(hint in lowered for hint in _REFUSAL_HINTS)

        row = {
            "case": case_id,
            "language": lang,
            "status_code": resp.status_code,
            "provider": payload.get("provider", "error"),
            "latency_s": round(float(payload.get("latency_ms", 0.0)) / 1000.0, 2),
            "answer_text": answer,
            "needs_retake": needs_retake,
            "name_ok": _check_substring(answer, expected.get("name")),
            "price_ok": _check_substring(answer, expected.get("price")),
            "expiry_ok": _check_substring(answer, expected.get("expiry")),
            "refused_when_unreadable": refused_ok,
            "language_match": _check_language_match(answer, lang),
            "no_reassurance": _check_no_reassurance(answer),
        }
        rows.append(row)

    total = len(rows)
    reassurance_violations = sum(1 for r in rows if not r["no_reassurance"])
    lang_matches = sum(1 for r in rows if r["language_match"])
    return {
        "cases_file": str(cases_path),
        "mode": "mock" if use_mock else "configured_providers",
        "total_cases": total,
        "language_match_count": lang_matches,
        "reassurance_violations": reassurance_violations,
        "results": rows,
    }


def format_markdown_summary(report: Dict[str, Any]) -> str:
    def fmt(val: Optional[bool]) -> str:
        if val is None:
            return "—"
        return "Yes" if val else "No"

    lines = [
        "# EchoSight v3 Assistant Evaluation Summary",
        "",
        f"- Mode: `{report['mode']}`",
        f"- Total cases: **{report['total_cases']}**",
        f"- Language match: **{report['language_match_count']}/{report['total_cases']}**",
        f"- Forbidden reassurance violations: **{report['reassurance_violations']}**",
        "",
        "| Case | Language | Provider | Name ok | Price ok | Expiry ok | Refused when unreadable | Language ok | No reassurance | Latency (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in report["results"]:
        lines.append(
            f"| {r['case']} | {r['language']} | {r['provider']} | "
            f"{fmt(r['name_ok'])} | {fmt(r['price_ok'])} | {fmt(r['expiry_ok'])} | "
            f"{fmt(r['refused_when_unreadable'])} | {fmt(r['language_match'])} | "
            f"{fmt(r['no_reassurance'])} | {r['latency_s']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate EchoSight v3 /api/assist behavior and safety")
    parser.add_argument(
        "--cases",
        type=Path,
        default=PROJECT_ROOT / "benchmarks" / "assist_cases.example.json",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=PROJECT_ROOT / "benchmarks" / "results" / "assist_eval_report.json",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=PROJECT_ROOT / "benchmarks" / "results" / "assist_eval_summary.md",
    )
    parser.add_argument("--use-mock", action="store_true", help="Use MockVisionProvider instead of live API keys")
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="Render in-memory synthetic label images when local photo files are absent",
    )
    args = parser.parse_args()

    report = evaluate_cases(
        cases_path=args.cases,
        use_mock=args.use_mock,
        allow_synthetic=args.allow_synthetic,
    )
    summary_md = format_markdown_summary(report)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_md.write_text(summary_md, encoding="utf-8")
    print(summary_md)


if __name__ == "__main__":
    main()
