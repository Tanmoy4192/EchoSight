"""Location-aware dataset splitter to prevent train/test street leakage.

Images should be named or grouped by location prefix, e.g. `streetA_001.jpg`
or placed inside `raw_images/<location_id>/*.jpg`, with matching `.txt` YOLO labels.
All images from the same location are kept together in a single split.
"""

import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def group_by_location(images_dir: Path) -> Dict[str, List[Path]]:
    groups: Dict[str, List[Path]] = defaultdict(list)
    for img_path in sorted(images_dir.rglob("*")):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        rel = img_path.relative_to(images_dir)
        if len(rel.parts) > 1:
            location_key = rel.parts[0]
        else:
            location_key = img_path.stem.split("_")[0]
        groups[location_key].append(img_path)
    return groups


def split_dataset(
    raw_images: Path,
    raw_labels: Path,
    output_dir: Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, int]:
    groups = group_by_location(raw_images)
    locations = list(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(locations)

    total_images = sum(len(v) for v in groups.values())
    train_target = total_images * train_ratio
    val_target = total_images * val_ratio

    splits: Dict[str, List[Path]] = {"train": [], "val": [], "test": []}
    for loc in locations:
        if len(splits["train"]) < train_target:
            splits["train"].extend(groups[loc])
        elif len(splits["val"]) < val_target:
            splits["val"].extend(groups[loc])
        else:
            splits["test"].extend(groups[loc])

    counts = {}
    for split_name, files in splits.items():
        img_out = output_dir / "images" / split_name
        lbl_out = output_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img_path in files:
            shutil.copy2(img_path, img_out / img_path.name)
            label_candidate = raw_labels / f"{img_path.stem}.txt"
            if label_candidate.exists():
                shutil.copy2(label_candidate, lbl_out / label_candidate.name)
        counts[split_name] = len(files)

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Group-split YOLO dataset by location")
    parser.add_argument("--raw-images", type=Path, required=True)
    parser.add_argument("--raw-labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("training/dataset"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    counts = split_dataset(args.raw_images, args.raw_labels, args.output, seed=args.seed)
    print("Split counts (location-grouped):", counts)


if __name__ == "__main__":
    main()
