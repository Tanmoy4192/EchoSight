from pathlib import Path

from benchmarks.calibrate_depth import SAMPLE_MEASUREMENTS, evaluate_calibration
from benchmarks.run_benchmark import run_logic_comparison
from training.split_dataset import split_dataset


def test_location_grouped_dataset_split_has_no_leakage(tmp_path: Path):
    raw_imgs = tmp_path / "raw_images"
    raw_lbls = tmp_path / "raw_labels"
    raw_lbls.mkdir(parents=True)

    # Create 4 distinct street locations with 3 images each
    for loc in ["streetA", "streetB", "streetC", "streetD"]:
        loc_dir = raw_imgs / loc
        loc_dir.mkdir(parents=True)
        for i in range(3):
            name = f"{loc}_{i}.jpg"
            (loc_dir / name).write_bytes(b"img")
            (raw_lbls / f"{loc}_{i}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    out_dir = tmp_path / "dataset"
    counts = split_dataset(raw_imgs, raw_lbls, out_dir, train_ratio=0.5, val_ratio=0.25, seed=7)
    assert sum(counts.values()) == 12

    train_locs = {p.stem.split("_")[0] for p in (out_dir / "images" / "train").glob("*.jpg")}
    val_locs = {p.stem.split("_")[0] for p in (out_dir / "images" / "val").glob("*.jpg")}
    test_locs = {p.stem.split("_")[0] for p in (out_dir / "images" / "test").glob("*.jpg")}

    assert train_locs.isdisjoint(val_locs)
    assert train_locs.isdisjoint(test_locs)
    assert val_locs.isdisjoint(test_locs)


def test_benchmark_and_calibration_utilities():
    logic = run_logic_comparison()
    assert logic["baseline"]["false_alarms_per_min"] > logic["filtered"]["false_alarms_per_min"]
    assert logic["tracker_and_priority"]["repeated_announcements_per_min"] == 0.0

    cal = evaluate_calibration(SAMPLE_MEASUREMENTS, focal_length_px=360.0)
    assert cal["mae_m"] < 0.05
