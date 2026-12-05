"""Fine-tune YOLO on India-specific assistive hazards."""

import argparse
from pathlib import Path

from ultralytics import YOLO

from vision.detector import resolve_device


def train_model(
    base_weights: str = "yolov8n.pt",
    data_yaml: str = "training/data.yaml",
    epochs: int = 60,
    imgsz: int = 416,
    batch: int = 16,
    project: str = "training/runs",
    name: str = "echosight_hazards",
    export_onnx: bool = True,
) -> Path:
    device = resolve_device("auto")
    model = YOLO(base_weights)
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=project,
        name=name,
        # Augmentations matching handheld walking camera motion & lighting
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        degrees=6.0,
        translate=0.1,
        scale=0.35,
        fliplr=0.5,
        mosaic=0.8,
        patience=15,
    )
    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    if export_onnx and best_weights.exists():
        best_model = YOLO(str(best_weights))
        best_model.export(format="onnx", imgsz=imgsz, simplify=True)
    return best_weights


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune EchoSight hazard detector")
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--data", default="training/data.yaml")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--no-onnx", action="store_true")
    args = parser.parse_args()

    best = train_model(
        base_weights=args.weights,
        data_yaml=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        export_onnx=not args.no_onnx,
    )
    print(f"Training complete. Best weights: {best}")


if __name__ == "__main__":
    main()
