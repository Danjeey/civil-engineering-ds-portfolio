"""Evaluate trained YOLO detector on the held-out test set with engineering error analysis.

Run from ``pavement-distress-detection/`` via ``python -m src.evaluate``.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from src.config import (
    CLASS_CODES,
    CLASS_NAMES,
    DEFAULT_IMGSZ,
    DEFAULT_WORKERS,
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    YOLO_DATASET_DIR,
)
from src.data import parse_label_file
from src.plots import (
    plot_before_after_showcase,
    plot_dataset_eda,
    plot_error_analysis_grid,
    plot_per_class_and_confusion,
    plot_threshold_tradeoff,
)
from src.severity import score_frame

LOGGER = logging.getLogger(__name__)
IOU_THRESHOLD = 0.50
DEFAULT_CONF = 0.25


def resolve_device(requested: str = "auto") -> str:
    """Resolve PyTorch/Ultralytics device string cleanly."""
    if requested != "auto":
        return requested
    return "0" if torch.cuda.is_available() else "cpu"


def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two (N, 4) and (M, 4) normalized cx,cy,w,h arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=float)

    ax1 = boxes_a[:, 0:1] - boxes_a[:, 2:3] / 2.0
    ay1 = boxes_a[:, 1:2] - boxes_a[:, 3:4] / 2.0
    ax2 = boxes_a[:, 0:1] + boxes_a[:, 2:3] / 2.0
    ay2 = boxes_a[:, 1:2] + boxes_a[:, 3:4] / 2.0

    bx1 = boxes_b[:, 0:1].T - boxes_b[:, 2:3].T / 2.0
    by1 = boxes_b[:, 1:2].T - boxes_b[:, 3:4].T / 2.0
    bx2 = boxes_b[:, 0:1].T + boxes_b[:, 2:3].T / 2.0
    by2 = boxes_b[:, 1:2].T + boxes_b[:, 3:4].T / 2.0

    inter_w = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    inter_h = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = np.maximum(1e-9, area_a + area_b - inter)
    return inter / union


def match_predictions_to_ground_truth(
    gt_boxes: list[dict[str, Any]],
    pred_boxes: list[dict[str, Any]],
    iou_threshold: float = IOU_THRESHOLD,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Greedy one-to-one matching (sorted by prediction confidence) for IoU >= threshold."""
    if not gt_boxes or not pred_boxes:
        return [], list(range(len(pred_boxes))), list(range(len(gt_boxes)))

    gt_arr = np.array([[b["cx"], b["cy"], b["width"], b["height"]] for b in gt_boxes], dtype=float)
    pred_order = sorted(range(len(pred_boxes)), key=lambda idx: pred_boxes[idx]["confidence"], reverse=True)
    pred_arr = np.array(
        [[pred_boxes[i]["cx"], pred_boxes[i]["cy"], pred_boxes[i]["width"], pred_boxes[i]["height"]] for i in pred_order],
        dtype=float,
    )
    ious = _box_iou_matrix(pred_arr, gt_arr)

    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    matches: list[tuple[int, int]] = []

    for row_idx, pred_idx in enumerate(pred_order):
        best_gt = -1
        best_iou = iou_threshold
        for gt_idx in range(len(gt_boxes)):
            if gt_idx in matched_gt:
                continue
            if ious[row_idx, gt_idx] >= best_iou:
                best_iou = float(ious[row_idx, gt_idx])
                best_gt = gt_idx
        if best_gt >= 0:
            matched_gt.add(best_gt)
            matched_pred.add(pred_idx)
            matches.append((best_gt, pred_idx))

    unmatched_preds = [i for i in range(len(pred_boxes)) if i not in matched_pred]
    unmatched_gts = [i for i in range(len(gt_boxes)) if i not in matched_gt]
    return matches, unmatched_preds, unmatched_gts


def _collect_test_predictions(
    weights_path: Path,
    test_images: list[Path],
    imgsz: int,
    device: str,
    low_conf: float = 0.05,
) -> dict[str, list[dict[str, Any]]]:
    """Run streaming single-directory inference once at low confidence for threshold sweeps."""
    predictions_by_stem: dict[str, list[dict[str, Any]]] = {}
    if not test_images:
        return predictions_by_stem

    pred_model = YOLO(str(weights_path))
    parent_dirs = sorted({p.parent for p in test_images})
    expected_stems = {p.stem for p in test_images}
    # Pass directory strings (not a 676-item path list, which causes Ultralytics bs=len(list) warmup OOM).
    sources = [str(d) for d in parent_dirs] if len(parent_dirs) == 1 else [str(p) for p in test_images]
    for src in sources:
        results = pred_model.predict(
            source=src,
            imgsz=imgsz,
            conf=low_conf,
            iou=0.60,
            device=device,
            stream=True,
            verbose=False,
        )
        for res in results:
            stem = Path(res.path).stem
            if stem not in expected_stems:
                continue
            boxes_out: list[dict[str, Any]] = []
            if res.boxes is not None and len(res.boxes) > 0:
                cls_ids = res.boxes.cls.cpu().numpy().astype(int)
                confs = res.boxes.conf.cpu().numpy().astype(float)
                xywhn = res.boxes.xywhn.cpu().numpy().astype(float)
                for cid, conf, (cx, cy, w, h) in zip(cls_ids, confs, xywhn, strict=True):
                    if w <= 0.0 or h <= 0.0:
                        continue
                    boxes_out.append(
                        {
                            "class_id": int(cid),
                            "confidence": float(conf),
                            "cx": float(np.clip(cx, 0.0, 1.0)),
                            "cy": float(np.clip(cy, 0.0, 1.0)),
                            "width": float(np.clip(w, 1e-6, 1.0)),
                            "height": float(np.clip(h, 1e-6, 1.0)),
                        }
                    )
            predictions_by_stem[stem] = boxes_out
    del pred_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return predictions_by_stem


def _compute_confusion_and_errors(
    records: list[dict[str, Any]],
    conf_threshold: float,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Compute 5x5 confusion matrix, error case table, and triage agreement at ``conf_threshold``."""
    n_classes = len(CLASS_NAMES)
    cm = np.zeros((n_classes + 1, n_classes + 1), dtype=int)
    error_rows: list[dict[str, Any]] = []
    triage_rows: list[dict[str, Any]] = []
    detailed_cases: list[dict[str, Any]] = []

    for rec in records:
        gt_boxes = rec["gt_boxes"]
        preds = [p for p in rec["pred_boxes"] if p["confidence"] >= conf_threshold]
        matches, unmatched_preds, unmatched_gts = match_predictions_to_ground_truth(gt_boxes, preds)

        fp_count = 0
        fn_count = len(unmatched_gts)
        tp_same_class = 0
        for gt_idx, pred_idx in matches:
            gt_cls = int(gt_boxes[gt_idx]["class_id"])
            pred_cls = int(preds[pred_idx]["class_id"])
            cm[gt_cls, pred_cls] += 1
            if gt_cls == pred_cls:
                tp_same_class += 1
            else:
                fp_count += 1
                fn_count += 1
        for pred_idx in unmatched_preds:
            pred_cls = int(preds[pred_idx]["class_id"])
            cm[n_classes, pred_cls] += 1
            fp_count += 1
        for gt_idx in unmatched_gts:
            gt_cls = int(gt_boxes[gt_idx]["class_id"])
            cm[gt_cls, n_classes] += 1

        gt_assessment = score_frame(gt_boxes, min_confidence=0.0)
        pred_assessment = score_frame(preds, min_confidence=conf_threshold)
        triage_rows.append(
            {
                "image_stem": rec["image_stem"],
                "country": rec["country"],
                "gt_tier": gt_assessment.priority_tier,
                "pred_tier": pred_assessment.priority_tier,
                "gt_severity_index": gt_assessment.severity_index,
                "pred_severity_index": pred_assessment.severity_index,
                "gt_boxes": len(gt_boxes),
                "pred_boxes": len(preds),
            }
        )

        error_rows.append(
            {
                "image_stem": rec["image_stem"],
                "country": rec["country"],
                "image_path": rec["image_path"],
                "gt_count": len(gt_boxes),
                "pred_count": len(preds),
                "tp_count": tp_same_class,
                "fp_count": fp_count,
                "fn_count": fn_count,
                "total_errors": fp_count + fn_count,
            }
        )
        detailed_cases.append(
            {
                "image_stem": rec["image_stem"],
                "country": rec["country"],
                "image_path": rec["image_path"],
                "gt_boxes": gt_boxes,
                "pred_boxes": preds,
                "fp_count": fp_count,
                "fn_count": fn_count,
                "priority_tier": pred_assessment.priority_tier,
                "severity_index": pred_assessment.severity_index,
                "recommended_action": pred_assessment.recommended_action,
                "counts_by_code": pred_assessment.counts_by_code,
            }
        )

    return cm, pd.DataFrame(error_rows), pd.DataFrame(triage_rows), detailed_cases


def _compute_threshold_sweep(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Compute per-class and overall Precision/Recall/F1 across confidence thresholds."""
    rows: list[dict[str, Any]] = []
    thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70]
    for thresh in thresholds:
        tp_cls = np.zeros(len(CLASS_NAMES), dtype=int)
        fp_cls = np.zeros(len(CLASS_NAMES), dtype=int)
        fn_cls = np.zeros(len(CLASS_NAMES), dtype=int)

        for rec in records:
            gt_boxes = rec["gt_boxes"]
            preds = [p for p in rec["pred_boxes"] if p["confidence"] >= thresh]
            # Evaluate class-wise matching so class-specific TP/FP/FN is exact.
            for cid in range(len(CLASS_NAMES)):
                gt_c = [b for b in gt_boxes if int(b["class_id"]) == cid]
                pred_c = [p for p in preds if int(p["class_id"]) == cid]
                matches, unm_p, unm_g = match_predictions_to_ground_truth(gt_c, pred_c)
                tp_cls[cid] += len(matches)
                fp_cls[cid] += len(unm_p)
                fn_cls[cid] += len(unm_g)

        for cid, code in CLASS_CODES.items():
            tp, fp, fn = int(tp_cls[cid]), int(fp_cls[cid]), int(fn_cls[cid])
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec_val = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec_val / (prec + rec_val)) if (prec + rec_val) > 0 else 0.0
            rows.append(
                {
                    "conf_threshold": thresh,
                    "class_code": code,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "precision": round(prec, 4),
                    "recall": round(rec_val, 4),
                    "f1": round(f1, 4),
                }
            )

        tp_all, fp_all, fn_all = int(tp_cls.sum()), int(fp_cls.sum()), int(fn_cls.sum())
        prec_all = tp_all / (tp_all + fp_all) if (tp_all + fp_all) > 0 else 0.0
        rec_all = tp_all / (tp_all + fn_all) if (tp_all + fn_all) > 0 else 0.0
        f1_all = (2 * prec_all * rec_all / (prec_all + rec_all)) if (prec_all + rec_all) > 0 else 0.0
        rows.append(
            {
                "conf_threshold": thresh,
                "class_code": "ALL",
                "tp": tp_all,
                "fp": fp_all,
                "fn": fn_all,
                "precision": round(prec_all, 4),
                "recall": round(rec_all, 4),
                "f1": round(f1_all, 4),
            }
        )
    return pd.DataFrame(rows)


def evaluate_model(
    weights_path: Path = MODELS_DIR / "best.pt",
    dataset_yaml: Path = YOLO_DATASET_DIR / "dataset.yaml",
    processed_dir: Path = PROCESSED_DIR,
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    imgsz: int = DEFAULT_IMGSZ,
    batch: int = 8,
    workers: int = DEFAULT_WORKERS,
    device: str = "auto",
    conf_threshold: float = DEFAULT_CONF,
) -> dict[str, Any]:
    """Evaluate ``weights_path`` on held-out test set and generate reports + 300 DPI plots."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")
    if not dataset_yaml.exists():
        raise FileNotFoundError(f"YOLO dataset config not found: {dataset_yaml}")

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    resolved_device = resolve_device(device)
    model = YOLO(str(weights_path))

    LOGGER.info("Running Ultralytics test evaluation on %s (device=%s)...", dataset_yaml, resolved_device)
    val_res = model.val(
        data=str(dataset_yaml),
        split="test",
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        device=resolved_device,
        plots=False,
        verbose=False,
    )

    overall_precision = float(val_res.box.mp)
    overall_recall = float(val_res.box.mr)
    overall_map50 = float(val_res.box.map50)
    overall_map50_95 = float(val_res.box.map)

    per_class_rows: list[dict[str, Any]] = []
    # Map Ultralytics evaluated class indices back to full 4-class taxonomy cleanly.
    ap_class_indices = [int(c) for c in getattr(val_res.box, "ap_class_index", [])]
    p_arr = getattr(val_res.box, "p", [])
    r_arr = getattr(val_res.box, "r", [])
    ap50_arr = getattr(val_res.box, "ap50", [])
    ap_arr = getattr(val_res.box, "ap", [])
    cls_metric_map = {
        cid: (float(p_arr[i]), float(r_arr[i]), float(ap50_arr[i]), float(ap_arr[i]))
        for i, cid in enumerate(ap_class_indices)
    }

    for cid, cname in enumerate(CLASS_NAMES):
        p_val, r_val, m50, m5095 = cls_metric_map.get(cid, (0.0, 0.0, 0.0, 0.0))
        per_class_rows.append(
            {
                "class_id": cid,
                "class_code": CLASS_CODES[cid],
                "class_name": cname,
                "precision": round(p_val, 4),
                "recall": round(r_val, 4),
                "map50": round(m50, 4),
                "map50_95": round(m5095, 4),
            }
        )
    per_class_df = pd.DataFrame(per_class_rows)
    per_class_df.to_csv(reports_dir / "per_class_metrics.csv", index=False)

    test_img_dir = dataset_yaml.parent / "images" / "test"
    test_lbl_dir = dataset_yaml.parent / "labels" / "test"
    test_images = sorted(p for p in test_img_dir.iterdir() if p.is_file())

    manifest_path = processed_dir / "split_manifest.csv"
    boxes_audit_path = processed_dir / "boxes_audit.csv"
    country_lookup: dict[str, str] = {}
    if manifest_path.exists():
        mdf = pd.read_csv(manifest_path)
        country_lookup = dict(zip(mdf["image_stem"], mdf["country"], strict=False))
        if boxes_audit_path.exists():
            bdf = pd.read_csv(boxes_audit_path)
            plot_dataset_eda(mdf, bdf, figures_dir)

    speed_metrics = {k: round(float(v), 2) for k, v in getattr(val_res, "speed", {}).items()}
    del model, val_res
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    preds_by_stem = _collect_test_predictions(
        weights_path=weights_path,
        test_images=test_images,
        imgsz=imgsz,
        device=resolved_device,
        low_conf=0.05,
    )

    records: list[dict[str, Any]] = []
    for img_path in test_images:
        stem = img_path.stem
        boxes, _ = parse_label_file(test_lbl_dir / f"{stem}.txt")
        gt_boxes = [
            {
                "class_id": b.class_id,
                "cx": b.cx,
                "cy": b.cy,
                "width": b.width,
                "height": b.height,
            }
            for b in boxes
        ]
        records.append(
            {
                "image_stem": stem,
                "image_path": str(img_path),
                "country": country_lookup.get(stem, stem.rsplit("_", 1)[0]),
                "gt_boxes": gt_boxes,
                "pred_boxes": preds_by_stem.get(stem, []),
            }
        )

    cm, error_df, triage_df, detailed_cases = _compute_confusion_and_errors(records, conf_threshold=conf_threshold)
    threshold_df = _compute_threshold_sweep(records)

    error_df.sort_values(["total_errors", "fp_count", "fn_count"], ascending=False).to_csv(
        reports_dir / "error_cases.csv", index=False
    )
    triage_df.to_csv(reports_dir / "severity_triage_eval.csv", index=False)
    threshold_df.to_csv(reports_dir / "threshold_sweep.csv", index=False)

    # Per-country held-out box precision/recall at operating confidence threshold.
    country_rows: list[dict[str, Any]] = []
    for country, grp in error_df.groupby("country"):
        tp = int(grp["tp_count"].sum())
        fp = int(grp["fp_count"].sum())
        fn = int(grp["fn_count"].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        country_rows.append(
            {
                "country": country,
                "test_images": len(grp),
                "gt_boxes": int(grp["gt_count"].sum()),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }
        )
    country_df = pd.DataFrame(country_rows).sort_values("test_images", ascending=False)
    country_df.to_csv(reports_dir / "country_metrics.csv", index=False)

    # Generate diagnostic charts and visual grids.
    plot_per_class_and_confusion(per_class_df, cm, figures_dir)
    plot_threshold_tradeoff(threshold_df, figures_dir)

    fp_cases = sorted(
        [c for c in detailed_cases if c["fp_count"] > 0],
        key=lambda c: (c["fp_count"], len(c["pred_boxes"])),
        reverse=True,
    )
    fn_cases = sorted(
        [c for c in detailed_cases if c["fn_count"] > 0],
        key=lambda c: (c["fn_count"], len(c["gt_boxes"])),
        reverse=True,
    )
    plot_error_analysis_grid(fp_cases, fn_cases, figures_dir)

    # Pick clean, diverse showcase examples across Critical, High, Moderate, and Clean frames.
    showcase: list[dict[str, Any]] = []
    used_countries: set[str] = set()
    for tier in ("Critical", "High", "Moderate", "None"):
        matches_tier = [c for c in detailed_cases if c["priority_tier"] == tier]
        if matches_tier:
            best = max(
                matches_tier,
                key=lambda c: (
                    1 if c["country"] not in used_countries else 0,
                    1 if c["fp_count"] == 0 and c["fn_count"] == 0 else 0,
                    -(c["fp_count"] + c["fn_count"]),
                    sum(p["confidence"] for p in c["pred_boxes"]),
                    c["severity_index"],
                ),
            )
            used_countries.add(best["country"])
            showcase.append(best)
    plot_before_after_showcase(showcase, figures_dir)

    exact_tier_match = float((triage_df["gt_tier"] == triage_df["pred_tier"]).mean()) if not triage_df.empty else 0.0
    urgent_mask = triage_df["gt_tier"].isin(["Critical", "High"])
    urgent_recall = (
        float(triage_df.loc[urgent_mask, "pred_tier"].isin(["Critical", "High"]).mean())
        if urgent_mask.any()
        else 0.0
    )

    metrics = {
        "weights_path": str(weights_path),
        "test_images": len(test_images),
        "conf_threshold": conf_threshold,
        "iou_threshold": IOU_THRESHOLD,
        "overall_precision": round(overall_precision, 4),
        "overall_recall": round(overall_recall, 4),
        "overall_map50": round(overall_map50, 4),
        "overall_map50_95": round(overall_map50_95, 4),
        "inference_speed_ms": speed_metrics,
        "triage_exact_tier_accuracy": round(exact_tier_match, 4),
        "triage_urgent_critical_high_recall": round(urgent_recall, 4),
        "per_class": per_class_rows,
        "confusion_matrix": cm.tolist(),
    }
    (reports_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    LOGGER.info(
        "Held-out test evaluation complete: Precision=%.4f Recall=%.4f mAP@50=%.4f mAP@50-95=%.4f",
        overall_precision,
        overall_recall,
        overall_map50,
        overall_map50_95,
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved YOLO detector on held-out test split.")
    parser.add_argument("--weights", type=Path, default=MODELS_DIR / "best.pt")
    parser.add_argument("--dataset-yaml", type=Path, default=YOLO_DATASET_DIR / "dataset.yaml")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    evaluate_model(
        weights_path=args.weights,
        dataset_yaml=args.dataset_yaml,
        processed_dir=args.processed_dir,
        reports_dir=args.reports_dir,
        figures_dir=args.figures_dir,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        conf_threshold=args.conf,
    )


if __name__ == "__main__":
    main()
