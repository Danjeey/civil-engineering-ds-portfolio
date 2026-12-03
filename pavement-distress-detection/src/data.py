"""Audit YOLO bounding-box integrity and build leakage-free stratified splits.

Reads immutable raw data from ``data/raw/``, validates every image and YOLO label
row, detects exact and near-duplicate road frames (plus adjacent sequence IDs),
and writes cleaned manifests plus a YOLO-ready dataset to ``data/processed/``.

Run from ``pavement-distress-detection/`` via ``python -m src.data``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

from src.config import (
    CLASS_CODES,
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    IMAGE_EXTENSIONS,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAW_DIR,
    REPORTS_DIR,
    YOLO_DATASET_DIR,
)

LOGGER = logging.getLogger(__name__)
BOUND_EPS = 1e-6


@dataclass(frozen=True)
class YoloBox:
    """Parsed single YOLO bounding box annotation."""

    class_id: int
    cx: float
    cy: float
    width: float
    height: float
    corner_out_of_bounds: bool = False

    def to_yolo_line(self) -> str:
        """Format normalized box clamped strictly within [0, 1] corners."""
        x1 = max(0.0, min(1.0, self.cx - self.width / 2.0))
        y1 = max(0.0, min(1.0, self.cy - self.height / 2.0))
        x2 = max(0.0, min(1.0, self.cx + self.width / 2.0))
        y2 = max(0.0, min(1.0, self.cy + self.height / 2.0))
        cx_clean = (x1 + x2) / 2.0
        cy_clean = (y1 + y2) / 2.0
        w_clean = max(1e-6, x2 - x1)
        h_clean = max(1e-6, y2 - y1)
        return f"{self.class_id} {cx_clean:.6f} {cy_clean:.6f} {w_clean:.6f} {h_clean:.6f}"


def parse_yolo_line(line: str, valid_class_ids: set[int] | None = None) -> YoloBox:
    """Validate and parse a single YOLO label line (``class cx cy w h``)."""
    allowed = valid_class_ids if valid_class_ids is not None else set(range(len(CLASS_NAMES)))
    parts = line.strip().split()
    if len(parts) != 5:
        raise ValueError(f"Expected 5 columns in YOLO line, got {len(parts)}: {line!r}")

    try:
        class_float = float(parts[0])
        class_id = int(parts[0])
    except ValueError as exc:
        raise ValueError(f"Invalid class ID {parts[0]!r} in line {line!r}") from exc
    if class_float != class_id or class_id not in allowed:
        raise ValueError(f"Class ID {parts[0]!r} is outside allowed IDs {sorted(allowed)}")

    try:
        cx, cy, width, height = (float(val) for val in parts[1:])
    except ValueError as exc:
        raise ValueError(f"Non-numeric bounding box coordinates in line {line!r}") from exc

    if not all(math.isfinite(v) for v in (cx, cy, width, height)):
        raise ValueError(f"Non-finite coordinates in line {line!r}")
    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
        raise ValueError(f"Box center ({cx}, {cy}) outside [0, 1]")
    if not (0.0 < width <= 1.0 and 0.0 < height <= 1.0):
        raise ValueError(f"Box dimensions ({width}, {height}) must satisfy 0 < dim <= 1")

    x1 = cx - width / 2.0
    y1 = cy - height / 2.0
    x2 = cx + width / 2.0
    y2 = cy + height / 2.0
    corner_oob = (
        x1 < -BOUND_EPS or y1 < -BOUND_EPS or x2 > 1.0 + BOUND_EPS or y2 > 1.0 + BOUND_EPS
    )
    return YoloBox(
        class_id=class_id,
        cx=cx,
        cy=cy,
        width=width,
        height=height,
        corner_out_of_bounds=corner_oob,
    )


def parse_label_file(label_path: Path) -> tuple[list[YoloBox], list[str]]:
    """Parse all lines in a YOLO label file, capturing any validation errors."""
    boxes: list[YoloBox] = []
    errors: list[str] = []
    if not label_path.exists():
        return boxes, [f"Missing label file: {label_path}"]

    text = label_path.read_text(encoding="utf-8")
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            boxes.append(parse_yolo_line(stripped))
        except ValueError as exc:
            errors.append(f"{label_path.name}:{line_no}: {exc}")
    return boxes, errors


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit perceptual difference hash (dHash) for near-duplicate checks."""
    gray = ImageOps.exif_transpose(image).convert("L").resize(
        (hash_size + 1, hash_size),
        Image.Resampling.BILINEAR,
    )
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.ravel()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def _extract_country_and_seq(stem: str) -> tuple[str, int | None]:
    match = re.match(r"^(.*)_(\d+)$", stem)
    if not match:
        return "Unknown", None
    return match.group(1), int(match.group(2))


def _discover_raw_pairs(raw_dir: Path) -> tuple[list[tuple[Path, Path]], dict[str, int]]:
    """Locate image/label pairs under ``data/raw/`` (flat or pre-split layout)."""
    images_root = raw_dir / "images"
    labels_root = raw_dir / "labels"
    if not images_root.exists() or not labels_root.exists():
        raise FileNotFoundError(
            f"Expected {raw_dir}/images and {raw_dir}/labels. "
            "Place the YOLO-format RDD2022 subset in data/raw/ or run `python -m src.download`."
        )

    image_files = sorted(
        p for p in images_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    pairs: list[tuple[Path, Path]] = []
    missing_labels = 0
    for img_path in image_files:
        rel = img_path.relative_to(images_root)
        lbl_path = (labels_root / rel).with_suffix(".txt")
        if not lbl_path.exists():
            # Fallback to flat label directory lookup by stem if mirrored subdir differs.
            flat_lbl = labels_root / f"{img_path.stem}.txt"
            if flat_lbl.exists():
                lbl_path = flat_lbl
            else:
                missing_labels += 1
        pairs.append((img_path, lbl_path))

    label_files = [p for p in labels_root.rglob("*.txt") if p.is_file()]
    image_stems = {p.stem for p in image_files}
    orphan_labels = sum(1 for lp in label_files if lp.stem not in image_stems)
    layout_stats = {
        "discovered_images": len(image_files),
        "discovered_label_files": len(label_files),
        "missing_label_files": missing_labels,
        "orphan_label_files": orphan_labels,
    }
    return pairs, layout_stats


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def assign_frame_groups(
    images_df: pd.DataFrame,
    max_dhash_distance: int = 3,
    sequence_gap: int = 2,
    sequence_dhash_distance: int = 16,
) -> tuple[np.ndarray, dict[str, int]]:
    """Group exact duplicates, near-duplicates, and visually similar adjacent frames.

    Uses multi-index 16-bit band bucketing on 64-bit dHash so 4,500+ images match in <0.1s.
    """
    n = len(images_df)
    uf = _UnionFind(n)

    # 1. Exact SHA-256 duplicates.
    sha_seen: dict[str, int] = {}
    exact_dup_pairs = 0
    for idx, sha in enumerate(images_df["sha256"]):
        if sha in sha_seen:
            uf.union(idx, sha_seen[sha])
            exact_dup_pairs += 1
        else:
            sha_seen[sha] = idx

    # 2. Near-duplicate dHash pairs via 4x16-bit pigeonhole bands (100% exact recall for
    # Hamming distance <= 3). Skip near-uniform degenerate hashes (<4 or >60 active bits).
    dhashes = images_df["dhash"].to_numpy(dtype=np.uint64)
    band_buckets: list[dict[int, list[int]]] = [defaultdict(list) for _ in range(4)]
    for idx, h_val in enumerate(dhashes):
        h_int = int(h_val)
        pop = h_int.bit_count()
        if pop < 4 or pop > 60:
            continue
        for band in range(4):
            key = (h_int >> (band * 16)) & 0xFFFF
            band_buckets[band][key].append(idx)

    near_dup_pairs = 0
    checked_pairs: set[tuple[int, int]] = set()
    for band in range(4):
        for bucket in band_buckets[band].values():
            if len(bucket) < 2:
                continue
            for pos_a in range(len(bucket)):
                ia = bucket[pos_a]
                ha = int(dhashes[ia])
                for pos_b in range(pos_a + 1, len(bucket)):
                    ib = bucket[pos_b]
                    pair = (ia, ib) if ia < ib else (ib, ia)
                    if pair in checked_pairs:
                        continue
                    checked_pairs.add(pair)
                    if (ha ^ int(dhashes[ib])).bit_count() <= max_dhash_distance:
                        uf.union(ia, ib)
                        near_dup_pairs += 1

    # 3. Adjacent sequence-number frames within the same country that also share visual similarity.
    seq_linked_pairs = 0
    valid_seq = images_df[images_df["frame_seq"].notna()].copy()
    for _, group in valid_seq.groupby("country", sort=False):
        ordered = group.sort_values("frame_seq")
        idxs = ordered.index.to_numpy()
        seqs = ordered["frame_seq"].to_numpy(dtype=int)
        for pos in range(len(idxs) - 1):
            ia = int(idxs[pos])
            ib = int(idxs[pos + 1])
            if 0 < (seqs[pos + 1] - seqs[pos]) <= sequence_gap:
                dist = (int(dhashes[ia]) ^ int(dhashes[ib])).bit_count()
                if dist <= sequence_dhash_distance:
                    uf.union(ia, ib)
                    seq_linked_pairs += 1

    roots = np.array([uf.find(i) for i in range(n)], dtype=int)
    group_sizes = Counter(roots.tolist())
    stats = {
        "exact_duplicate_links": exact_dup_pairs,
        "near_duplicate_links": near_dup_pairs,
        "sequential_frame_links": seq_linked_pairs,
        "unique_frame_groups": len(group_sizes),
        "max_frame_group_size": max(group_sizes.values()) if group_sizes else 0,
    }
    return roots, stats


def audit_raw_dataset(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Inspect directory layout, image integrity, bounding boxes, and class imbalance."""
    pairs, layout_stats = _discover_raw_pairs(raw_dir)
    if not pairs:
        raise ValueError(f"No images found in {raw_dir / 'images'}.")

    image_rows: list[dict[str, Any]] = []
    box_rows: list[dict[str, Any]] = []
    validation_errors: list[str] = []
    corrupt_images: list[str] = []
    corner_oob_count = 0

    for img_path, lbl_path in pairs:
        try:
            with Image.open(img_path) as im:
                im.verify()
            with Image.open(img_path) as im:
                width_px, height_px = im.size
                dhash_val = compute_dhash(im)
        except (OSError, ValueError, SyntaxError) as exc:
            corrupt_images.append(f"{img_path.name}: {exc}")
            continue

        sha256_val = compute_sha256(img_path)
        boxes, label_errors = parse_label_file(lbl_path)
        validation_errors.extend(label_errors)

        country, frame_seq = _extract_country_and_seq(img_path.stem)
        class_counts = Counter(b.class_id for b in boxes)
        for box in boxes:
            if box.corner_out_of_bounds:
                corner_oob_count += 1
            box_rows.append(
                {
                    "image_stem": img_path.stem,
                    "country": country,
                    "class_id": box.class_id,
                    "class_code": CLASS_CODES[box.class_id],
                    "class_name": CLASS_NAMES[box.class_id],
                    "cx": box.cx,
                    "cy": box.cy,
                    "width": box.width,
                    "height": box.height,
                    "area_ratio": box.width * box.height,
                    "corner_out_of_bounds": box.corner_out_of_bounds,
                }
            )

        if not boxes:
            strat_bucket = "empty"
        else:
            # Stratify by rarest class present in frame so minority classes split evenly.
            for rare_id in (3, 2, 1, 0):
                if class_counts.get(rare_id, 0) > 0:
                    strat_bucket = CLASS_CODES[rare_id]
                    break

        image_rows.append(
            {
                "image_path": str(img_path),
                "label_path": str(lbl_path),
                "file_name": img_path.name,
                "image_stem": img_path.stem,
                "country": country,
                "frame_seq": frame_seq,
                "width_px": width_px,
                "height_px": height_px,
                "resolution": f"{width_px}x{height_px}",
                "sha256": sha256_val,
                "dhash": dhash_val,
                "box_count": len(boxes),
                "is_empty": len(boxes) == 0,
                "d00_count": class_counts.get(0, 0),
                "d10_count": class_counts.get(1, 0),
                "d20_count": class_counts.get(2, 0),
                "d40_count": class_counts.get(3, 0),
                "strat_bucket": strat_bucket,
                "strata_key": f"{country}__{strat_bucket}",
            }
        )

    images_df = pd.DataFrame(image_rows)
    boxes_df = pd.DataFrame(box_rows)
    group_ids, dedup_stats = assign_frame_groups(images_df)
    images_df["frame_group_id"] = group_ids

    class_box_counts = (
        boxes_df["class_code"].value_counts().reindex(["D00", "D10", "D20", "D40"], fill_value=0).to_dict()
        if not boxes_df.empty
        else {code: 0 for code in CLASS_CODES.values()}
    )
    total_boxes = int(sum(class_box_counts.values()))
    max_cls = max(class_box_counts.values()) if class_box_counts else 0
    min_cls = min(v for v in class_box_counts.values() if v > 0) if any(class_box_counts.values()) else 0
    imbalance_ratio = round(max_cls / min_cls, 3) if min_cls > 0 else None

    audit = {
        "raw_dir": str(raw_dir),
        "layout": layout_stats,
        "valid_images": len(images_df),
        "corrupt_images_count": len(corrupt_images),
        "corrupt_images": corrupt_images[:20],
        "label_validation_errors_count": len(validation_errors),
        "label_validation_errors": validation_errors[:20],
        "corner_out_of_bounds_boxes": corner_oob_count,
        "empty_background_images": int(images_df["is_empty"].sum()),
        "empty_background_fraction": round(float(images_df["is_empty"].mean()), 4),
        "total_bounding_boxes": total_boxes,
        "class_box_counts": class_box_counts,
        "class_box_shares": {
            k: round(v / total_boxes, 4) if total_boxes else 0.0 for k, v in class_box_counts.items()
        },
        "class_imbalance_max_to_min_ratio": imbalance_ratio,
        "country_image_counts": images_df["country"].value_counts().to_dict(),
        "resolution_counts": images_df["resolution"].value_counts().to_dict(),
        "deduplication": dedup_stats,
        "norway_exclusion_note": (
            "Norway (~3650x2044 stitched survey imagery, 0 D40 potholes) is excluded from this "
            "640px dashcam/drone subset to avoid sub-pixel crack loss during downscaling."
        ),
    }
    return images_df, boxes_df, audit


def assign_stratified_group_splits(
    images_df: pd.DataFrame,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Assign leakage-free ~70/15/15 train/val/test splits respecting frame groups."""
    df = images_df.copy()
    unique_groups = int(df["frame_group_id"].nunique())
    n_splits = min(20, max(3, unique_groups // 6))

    # Ensure every strata key has enough groups for n_splits stratified group folding;
    # fall back from country__bucket -> bucket for any ultra-rare stratum.
    group_strata = df.groupby("frame_group_id")["strata_key"].first()
    strata_counts = group_strata.value_counts()
    rare_strata = set(strata_counts[strata_counts < n_splits].index)
    df["effective_strata"] = df["strata_key"].where(
        ~df["strata_key"].isin(rare_strata),
        df["strat_bucket"],
    )
    max_class_groups = int(df.groupby("effective_strata")["frame_group_id"].nunique().max())
    n_splits = min(n_splits, max(3, max_class_groups))
    val_folds = max(1, round(0.15 * n_splits))
    test_folds = max(1, round(0.15 * n_splits))

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = np.empty(len(df), dtype=object)
    for fold_idx, (_, test_idx) in enumerate(
        sgkf.split(df, df["effective_strata"], groups=df["frame_group_id"])
    ):
        if fold_idx < test_folds:
            splits[test_idx] = "test"
        elif fold_idx < test_folds + val_folds:
            splits[test_idx] = "val"
        else:
            splits[test_idx] = "train"

    df["split"] = splits

    # Hard assertions against split leakage.
    train_groups = set(df.loc[df["split"] == "train", "frame_group_id"])
    val_groups = set(df.loc[df["split"] == "val", "frame_group_id"])
    test_groups = set(df.loc[df["split"] == "test", "frame_group_id"])
    assert train_groups.isdisjoint(val_groups), "Frame group leaked between train and val."
    assert train_groups.isdisjoint(test_groups), "Frame group leaked between train and test."
    assert val_groups.isdisjoint(test_groups), "Frame group leaked between val and test."

    train_sha = set(df.loc[df["split"] == "train", "sha256"])
    val_sha = set(df.loc[df["split"] == "val", "sha256"])
    test_sha = set(df.loc[df["split"] == "test", "sha256"])
    assert train_sha.isdisjoint(val_sha) and train_sha.isdisjoint(test_sha) and val_sha.isdisjoint(test_sha)
    return df


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def materialize_yolo_dataset(
    manifest_df: pd.DataFrame,
    yolo_dir: Path = YOLO_DATASET_DIR,
) -> Path:
    """Write split YOLO images, validated labels, and ``dataset.yaml`` under ``data/processed/``."""
    if yolo_dir.exists():
        shutil.rmtree(yolo_dir)

    for split_name in ("train", "val", "test"):
        (yolo_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (yolo_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    for row in manifest_df.itertuples(index=False):
        src_img = Path(row.image_path)
        src_lbl = Path(row.label_path)
        dst_img = yolo_dir / "images" / row.split / src_img.name
        dst_lbl = yolo_dir / "labels" / row.split / f"{src_img.stem}.txt"

        _link_or_copy(src_img, dst_img)
        boxes, errors = parse_label_file(src_lbl)
        if errors:
            raise ValueError(f"Cannot materialize invalid label {src_lbl}: {errors[0]}")
        clean_lines = [box.to_yolo_line() for box in boxes]
        dst_lbl.write_text("\n".join(clean_lines) + ("\n" if clean_lines else ""), encoding="utf-8")

    dataset_yaml = {
        "path": str(yolo_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASS_NAMES),
        "names": {idx: name for idx, name in enumerate(CLASS_NAMES)},
    }
    yaml_path = yolo_dir / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8")
    return yaml_path


def run_data_pipeline(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    reports_dir: Path = REPORTS_DIR,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Run full dataset audit, leakage-free splitting, and YOLO dataset materialization."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    images_df, boxes_df, audit = audit_raw_dataset(raw_dir)
    if audit["corrupt_images_count"] > 0 or audit["label_validation_errors_count"] > 0:
        raise ValueError(
            f"Raw dataset validation failed: {audit['corrupt_images_count']} corrupt images, "
            f"{audit['label_validation_errors_count']} invalid label rows."
        )

    manifest_df = assign_stratified_group_splits(images_df, seed=seed)
    yaml_path = materialize_yolo_dataset(manifest_df, processed_dir / "yolo_dataset")

    manifest_out = processed_dir / "split_manifest.csv"
    manifest_df.to_csv(manifest_out, index=False)

    boxes_out = processed_dir / "boxes_audit.csv"
    boxes_df.to_csv(boxes_out, index=False)

    split_summary = {}
    for split_name in ("train", "val", "test"):
        sub = manifest_df[manifest_df["split"] == split_name]
        split_summary[split_name] = {
            "images": len(sub),
            "empty_images": int(sub["is_empty"].sum()),
            "total_boxes": int(sub["box_count"].sum()),
            "D00": int(sub["d00_count"].sum()),
            "D10": int(sub["d10_count"].sum()),
            "D20": int(sub["d20_count"].sum()),
            "D40": int(sub["d40_count"].sum()),
            "countries": sub["country"].value_counts().to_dict(),
        }

    audit["splits"] = split_summary
    audit["dataset_yaml"] = str(yaml_path)
    audit["class_display_names"] = {CLASS_CODES[k]: v for k, v in CLASS_DISPLAY_NAMES.items()}

    audit_path = reports_dir / "data_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    LOGGER.info("Saved data audit to %s and split manifest to %s", audit_path, manifest_out)
    return audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit raw YOLO data and build stratified group splits.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    audit = run_data_pipeline(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        reports_dir=args.reports_dir,
        seed=args.seed,
    )
    LOGGER.info(
        "Audit complete: %d valid images, %d boxes, class counts=%s",
        audit["valid_images"],
        audit["total_bounding_boxes"],
        audit["class_box_counts"],
    )


if __name__ == "__main__":
    main()
