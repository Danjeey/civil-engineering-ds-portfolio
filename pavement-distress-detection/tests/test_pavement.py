"""Unit and pipeline tests for YOLO validation, leakage-free splitting, and severity triage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.data import (
    assign_frame_groups,
    assign_stratified_group_splits,
    compute_dhash,
    compute_sha256,
    parse_label_file,
    parse_yolo_line,
)
from src.evaluate import match_predictions_to_ground_truth
from src.severity import DetectionRecord, score_frame, score_road_segment


def test_parse_valid_yolo_lines() -> None:
    box = parse_yolo_line("3 0.500000 0.250000 0.120000 0.080000")
    assert box.class_id == 3
    assert box.cx == pytest.approx(0.5)
    assert box.cy == pytest.approx(0.25)
    assert box.width == pytest.approx(0.12)
    assert box.height == pytest.approx(0.08)
    assert not box.corner_out_of_bounds


@pytest.mark.parametrize(
    "bad_line",
    [
        "0 0.5 0.5 0.2",              # missing column
        "0 0.5 0.5 0.2 0.2 0.1",      # extra column
        "4 0.5 0.5 0.2 0.2",          # invalid class ID
        "-1 0.5 0.5 0.2 0.2",         # negative class ID
        "1.5 0.5 0.5 0.2 0.2",        # fractional class ID
        "0 1.05 0.5 0.2 0.2",         # center > 1
        "0 -0.01 0.5 0.2 0.2",        # center < 0
        "0 0.5 0.5 0.0 0.2",          # zero width
        "0 0.5 0.5 0.2 -0.1",         # negative height
        "0 0.5 0.5 1.2 0.2",          # width > 1
        "0 nan 0.5 0.2 0.2",          # non-finite coordinate
    ],
)
def test_parse_invalid_yolo_lines_rejected(bad_line: str) -> None:
    with pytest.raises(ValueError):
        parse_yolo_line(bad_line)


def test_corner_clipping_detected_and_clamped(tmp_path: Path) -> None:
    lbl = tmp_path / "edge.txt"
    lbl.write_text("0 0.02 0.50 0.10 0.20\n", encoding="utf-8")
    boxes, errors = parse_label_file(lbl)
    assert not errors
    assert len(boxes) == 1
    assert boxes[0].corner_out_of_bounds
    cleaned = parse_yolo_line(boxes[0].to_yolo_line())
    assert not cleaned.corner_out_of_bounds
    assert cleaned.cx - cleaned.width / 2.0 >= -1e-6


def test_duplicate_and_sequence_frames_stay_together_across_splits(tmp_path: Path) -> None:
    # Build 60 synthetic frames across 2 countries; include one exact duplicate pair and
    # one visually similar adjacent sequence pair that must stay in the same split.
    rng = np.random.default_rng(42)
    rows = []
    for i in range(60):
        country = "Japan" if i < 30 else "India"
        img_path = tmp_path / f"{country}_{i:06d}.png"
        if i == 1:
            # Make frame 1 exact byte-for-byte duplicate of frame 0.
            img_path.write_bytes((tmp_path / "Japan_000000.png").read_bytes())
        elif i == 3:
            # Make frame 3 a tiny 1-pixel perturbation of frame 2 (distinct SHA, identical dHash).
            with Image.open(tmp_path / "Japan_000002.png") as base_im:
                arr = np.asarray(base_im).copy()
            arr[0, 0, 0] = (int(arr[0, 0, 0]) + 1) % 255
            Image.fromarray(arr).save(img_path)
        else:
            arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr).save(img_path)

        with Image.open(img_path) as im:
            dh = compute_dhash(im)
        sha = compute_sha256(img_path)
        bucket = ("D00", "D10", "D20", "D40", "empty")[i % 5]
        rows.append(
            {
                "image_stem": img_path.stem,
                "country": country,
                "frame_seq": i,
                "sha256": sha,
                "dhash": dh,
                "strat_bucket": bucket,
                "strata_key": f"{country}__{bucket}",
            }
        )

    df = pd.DataFrame(rows)
    groups, stats = assign_frame_groups(df)
    df["frame_group_id"] = groups
    assert stats["exact_duplicate_links"] >= 1
    assert stats["unique_frame_groups"] >= 50
    assert df.loc[0, "frame_group_id"] == df.loc[1, "frame_group_id"]
    assert df.loc[2, "frame_group_id"] == df.loc[3, "frame_group_id"]

    split_df = assign_stratified_group_splits(df, seed=42)
    assert set(split_df["split"]) == {"train", "val", "test"}
    assert split_df.loc[0, "split"] == split_df.loc[1, "split"]
    assert split_df.loc[2, "split"] == split_df.loc[3, "split"]


def test_severity_scorer_prioritizes_potholes_and_alligator_cracks() -> None:
    empty = score_frame([])
    assert empty.severity_index == 0.0
    assert empty.priority_tier == "None"

    minor_crack = score_frame([DetectionRecord(class_id=0, confidence=0.85, width=0.10, height=0.10)])
    moderate_cracks = score_frame(
        [
            DetectionRecord(class_id=0, confidence=0.85, width=0.20, height=0.20),
            DetectionRecord(class_id=1, confidence=0.85, width=0.25, height=0.15),
        ]
    )
    alligator = score_frame([DetectionRecord(class_id=2, confidence=0.80, width=0.25, height=0.20)])
    pothole = score_frame([DetectionRecord(class_id=3, confidence=0.80, width=0.20, height=0.15)])

    assert minor_crack.priority_tier in {"Low", "Moderate"}
    assert moderate_cracks.raw_score > minor_crack.raw_score
    assert alligator.priority_tier in {"High", "Critical"}
    assert pothole.priority_tier == "Critical"
    assert pothole.raw_score > minor_crack.raw_score


def test_severity_confidence_filtering_and_segment_aggregation() -> None:
    low_conf_pothole = DetectionRecord(class_id=3, confidence=0.18, width=0.25, height=0.25)
    filtered = score_frame([low_conf_pothole], min_confidence=0.25)
    assert filtered.total_detections == 0
    assert filtered.priority_tier == "None"

    frame_a = score_frame([DetectionRecord(class_id=0, confidence=0.90, width=0.15, height=0.10)])
    frame_b = score_frame([DetectionRecord(class_id=3, confidence=0.90, width=0.20, height=0.15)])
    segment = score_road_segment([frame_a, frame_b], segment_id="Route-44-KM12")
    assert segment["frames_inspected"] == 2
    assert segment["distressed_frames"] == 2
    assert segment["segment_priority_tier"] == "Critical"
    assert segment["total_counts_by_code"]["D40"] == 1
    assert segment["total_counts_by_code"]["D00"] == 1


def test_invalid_detection_record_rejected() -> None:
    with pytest.raises(ValueError):
        DetectionRecord(class_id=9, confidence=0.5, width=0.2, height=0.2)
    with pytest.raises(ValueError):
        DetectionRecord(class_id=0, confidence=1.2, width=0.2, height=0.2)
    with pytest.raises(ValueError):
        DetectionRecord(class_id=0, confidence=0.5, width=0.0, height=0.2)


def test_iou_matching_prevents_double_counting() -> None:
    gt = [{"class_id": 3, "cx": 0.5, "cy": 0.5, "width": 0.2, "height": 0.2}]
    preds = [
        {"class_id": 3, "confidence": 0.90, "cx": 0.5, "cy": 0.5, "width": 0.2, "height": 0.2},
        {"class_id": 3, "confidence": 0.70, "cx": 0.51, "cy": 0.5, "width": 0.2, "height": 0.2},
    ]
    matches, unmatched_preds, unmatched_gts = match_predictions_to_ground_truth(gt, preds, iou_threshold=0.5)
    assert matches == [(0, 0)]
    assert unmatched_preds == [1]
    assert unmatched_gts == []


def test_generated_data_audit_if_present() -> None:
    audit_path = Path(__file__).resolve().parents[1] / "reports" / "data_audit.json"
    if not audit_path.exists():
        pytest.skip("Run `python -m src.data` to generate data_audit.json.")
    manifest_path = Path(__file__).resolve().parents[1] / "data" / "processed" / "split_manifest.csv"
    df = pd.read_csv(manifest_path)
    train_groups = set(df.loc[df["split"] == "train", "frame_group_id"])
    val_groups = set(df.loc[df["split"] == "val", "frame_group_id"])
    test_groups = set(df.loc[df["split"] == "test", "frame_group_id"])
    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)


def test_annotate_image_preserves_dimensions() -> None:
    from app.streamlit_app import annotate_image

    blank = Image.new("RGB", (320, 240), color=(128, 128, 128))
    annotated = annotate_image(
        blank,
        [DetectionRecord(class_id=3, confidence=0.88, width=0.25, height=0.20, cx=0.5, cy=0.5)],
    )
    assert annotated.size == (320, 240)
    assert annotated.mode == "RGB"


def test_streamlit_app_renders_and_scores_sample_if_model_present() -> None:
    model_path = Path(__file__).resolve().parents[1] / "models" / "best.pt"
    if not model_path.exists():
        pytest.skip("Run `python -m src.train` to generate models/best.pt.")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"),
        default_timeout=30,
    )
    app.run()
    assert not app.exception

    # Switch to held-out test sample mode and confirm inference + severity triage render cleanly.
    app.radio[0].set_value("Held-out test sample").run()
    assert not app.exception


def test_cloud_sample_assets_exist_and_match_manifest(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = pd.read_csv(root / "assets" / "samples_manifest.csv")
    assert len(manifest) >= 5
    for stem in manifest["image_stem"]:
        assert (root / "assets" / "samples" / f"{stem}.jpg").exists()

    model_path = root / "models" / "best.pt"
    if model_path.exists():
        from streamlit.testing.v1 import AppTest

        import src.config

        monkeypatch.setattr(src.config, "YOLO_DATASET_DIR", tmp_path / "missing_yolo_dataset")
        app = AppTest.from_file(str(root / "app" / "streamlit_app.py"), default_timeout=30)
        app.run()
        app.radio[0].set_value("Held-out test sample").run()
        assert not app.exception
