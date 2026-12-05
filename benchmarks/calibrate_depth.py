"""Tape-measure depth calibration & error evaluation utility.

Usage:
  1. Collect box heights (in pixels) at 1.0, 2.0, 3.0, and 4.0 metres for known classes.
  2. Pass a CSV/JSON file or run `--demo` to inspect calibrated error metrics.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

from vision.depth import DEFAULT_KNOWN_HEIGHTS_M, DepthEstimator, calibrate_focal_length


SAMPLE_MEASUREMENTS = [
    {"label": "person", "true_m": 1.0, "box_height_px": 594.0},
    {"label": "person", "true_m": 2.0, "box_height_px": 297.0},
    {"label": "person", "true_m": 3.0, "box_height_px": 198.0},
    {"label": "person", "true_m": 4.0, "box_height_px": 148.5},
    {"label": "chair", "true_m": 1.0, "box_height_px": 306.0},
    {"label": "chair", "true_m": 2.0, "box_height_px": 153.0},
    {"label": "chair", "true_m": 3.0, "box_height_px": 102.0},
]


def evaluate_calibration(samples: List[Dict], focal_length_px: float = 360.0) -> Dict:
    depth = DepthEstimator(
        frame_height=360,
        frame_width=480,
        window_size=1,
        focal_length_px=focal_length_px,
    )
    errors: List[float] = []
    rows = []
    for idx, s in enumerate(samples):
        label = s["label"]
        true_m = float(s["true_m"])
        h_px = float(s["box_height_px"])
        pred_m = depth.estimate_meters((100, 0, 200, h_px), label=label, track_id=idx)
        err = abs(pred_m - true_m)
        errors.append(err)
        rows.append(
            {
                "label": label,
                "true_m": true_m,
                "pred_m": pred_m,
                "abs_error_m": round(err, 3),
                "bucket": depth.bucket_from_meters(pred_m),
            }
        )

    mae = round(sum(errors) / max(1, len(errors)), 3)
    return {"focal_length_px": focal_length_px, "mae_m": mae, "samples": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate and evaluate depth estimation")
    parser.add_argument("--input", type=Path, help="JSON list of {label, true_m, box_height_px}")
    parser.add_argument("--focal-length", type=float, default=360.0)
    args = parser.parse_args()

    samples = (
        json.loads(args.input.read_text(encoding="utf-8"))
        if args.input and args.input.exists()
        else SAMPLE_MEASUREMENTS
    )
    # Derive focal length from first sample if requested, then evaluate
    first = samples[0]
    known_h = DEFAULT_KNOWN_HEIGHTS_M.get(first["label"], 1.0)
    fitted_f = calibrate_focal_length(first["true_m"], known_h, first["box_height_px"])
    report = evaluate_calibration(samples, focal_length_px=args.focal_length or fitted_f)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
