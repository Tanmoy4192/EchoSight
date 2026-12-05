"""Evaluate pretrained vs fine-tuned models on held-out hazard test set."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from ultralytics import YOLO

from vision.detector import resolve_device


def evaluate_weights(
    weights_path: str,
    data_yaml: str = "training/data.yaml",
    split: str = "test",
    imgsz: int = 416,
) -> Dict[str, Any]:
    device = resolve_device("auto")
    model = YOLO(weights_path)
    metrics = model.val(data=data_yaml, split=split, imgsz=imgsz, device=device, verbose=False)

    names = getattr(metrics, "names", {})
    per_class_recall = {}
    box = metrics.box
    if hasattr(box, "r") and box.r is not None:
        for idx, recall_val in enumerate(box.r):
            cls_name = names.get(idx, str(idx))
            per_class_recall[cls_name] = round(float(recall_val), 4)

    return {
        "weights": weights_path,
        "map50": round(float(getattr(box, "map50", 0.0)), 4),
        "map50_95": round(float(getattr(box, "map", 0.0)), 4),
        "mean_precision": round(float(getattr(box, "mp", 0.0)), 4),
        "mean_recall": round(float(getattr(box, "mr", 0.0)), 4),
        "per_class_recall": per_class_recall,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare pretrained vs fine-tuned YOLO")
    parser.add_argument("--pretrained", default="yolov8n.pt")
    parser.add_argument("--finetuned", required=True)
    parser.add_argument("--data", default="training/data.yaml")
    parser.add_argument("--split", default="test")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results/eval_comparison.json"))
    args = parser.parse_args()

    pre = evaluate_weights(args.pretrained, args.data, args.split, args.imgsz)
    fine = evaluate_weights(args.finetuned, args.data, args.split, args.imgsz)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"pretrained": pre, "finetuned": fine}, indent=2), encoding="utf-8")

    print("| Model | mAP50 | Mean Recall | Mean Precision |")
    print("| --- | --- | --- | --- |")
    print(f"| Pretrained ({pre['weights']}) | {pre['map50']:.3f} | {pre['mean_recall']:.3f} | {pre['mean_precision']:.3f} |")
    print(f"| Fine-tuned ({fine['weights']}) | {fine['map50']:.3f} | {fine['mean_recall']:.3f} | {fine['mean_precision']:.3f} |")


if __name__ == "__main__":
    main()
