"""Train baseline and fine-tuned Ultralytics YOLO models for pavement distress detection.

Run from ``pavement-distress-detection/`` via ``python -m src.train``.
Includes ``--smoke-test`` for fast CPU pipeline verification without touching production
models or reports.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO

from src.config import (
    CLASS_NAMES,
    DEFAULT_BATCH_BY_MODEL,
    DEFAULT_IMGSZ,
    DEFAULT_WORKERS,
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    RAW_DIR,
    REPORTS_DIR,
    RUNS_DIR,
    YOLO_DATASET_DIR,
)
from src.data import run_data_pipeline
from src.evaluate import evaluate_model, resolve_device
from src.plots import plot_model_comparison

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CandidateSpec:
    """Training configuration for a baseline or fine-tuned YOLO candidate."""

    name: str
    label: str
    weights: str
    epochs: int
    batch: int
    freeze: int
    lr0: float


def seed_everything(seed: int = RANDOM_STATE) -> None:
    """Pin Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _create_smoke_dataset(source_yaml: Path, smoke_dir: Path) -> Path:
    """Create a tiny deterministic subset of the processed YOLO dataset for CPU smoke tests."""
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)

    src_root = source_yaml.parent
    counts = {"train": 16, "val": 8, "test": 8}
    for split_name, limit in counts.items():
        (smoke_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (smoke_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)
        images = sorted((src_root / "images" / split_name).iterdir())[:limit]
        for img_path in images:
            lbl_path = src_root / "labels" / split_name / f"{img_path.stem}.txt"
            shutil.copy2(img_path, smoke_dir / "images" / split_name / img_path.name)
            shutil.copy2(lbl_path, smoke_dir / "labels" / split_name / lbl_path.name)

    cfg = {
        "path": str(smoke_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASS_NAMES),
        "names": {idx: name for idx, name in enumerate(CLASS_NAMES)},
    }
    out_yaml = smoke_dir / "dataset.yaml"
    out_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out_yaml


def build_candidate_plan(
    mode: str,
    epochs: int,
    batch_override: int | None,
) -> list[CandidateSpec]:
    """Construct the ordered candidate list (baseline first, then fine-tuned models)."""
    batch_n = batch_override or DEFAULT_BATCH_BY_MODEL["yolov8n.pt"]
    batch_s = batch_override or DEFAULT_BATCH_BY_MODEL["yolov8s.pt"]

    if mode == "yolov8n":
        return [
            CandidateSpec(
                name="yolov8n_baseline_frozen",
                label="YOLOv8n (Frozen Backbone Baseline)",
                weights="yolov8n.pt",
                epochs=min(10, max(1, epochs // 3)),
                batch=batch_n,
                freeze=10,
                lr0=0.01,
            ),
            CandidateSpec(
                name="yolov8n_finetuned",
                label="YOLOv8n (Full Fine-Tune)",
                weights="yolov8n.pt",
                epochs=epochs,
                batch=batch_n,
                freeze=0,
                lr0=0.01,
            ),
        ]

    if mode == "yolov8s":
        return [
            CandidateSpec(
                name="yolov8s_finetuned",
                label="YOLOv8s (Full Fine-Tune)",
                weights="yolov8s.pt",
                epochs=epochs,
                batch=batch_s,
                freeze=0,
                lr0=0.01,
            ),
        ]

    if mode == "compare":
        return [
            CandidateSpec(
                name="yolov8n_baseline_frozen",
                label="YOLOv8n (Frozen Backbone Baseline)",
                weights="yolov8n.pt",
                epochs=min(10, max(1, epochs // 3)),
                batch=batch_n,
                freeze=10,
                lr0=0.01,
            ),
            CandidateSpec(
                name="yolov8n_finetuned",
                label="YOLOv8n (Full Fine-Tune)",
                weights="yolov8n.pt",
                epochs=epochs,
                batch=batch_n,
                freeze=0,
                lr0=0.01,
            ),
            CandidateSpec(
                name="yolov8s_finetuned",
                label="YOLOv8s (Full Fine-Tune)",
                weights="yolov8s.pt",
                epochs=epochs,
                batch=batch_s,
                freeze=0,
                lr0=0.01,
            ),
        ]

    raise ValueError(f"Unsupported training mode {mode!r}; choose 'compare', 'yolov8n', or 'yolov8s'.")


def train_and_select(
    dataset_yaml: Path,
    candidates: list[CandidateSpec],
    imgsz: int,
    workers: int,
    device: str,
    patience: int,
    runs_dir: Path,
    models_dir: Path,
    reports_dir: Path,
    figures_dir: Path,
    processed_dir: Path,
) -> dict[str, Any]:
    """Train candidates sequentially, compare on validation set, and evaluate winner on test."""
    seed_everything(RANDOM_STATE)
    resolved_device = resolve_device(device)
    use_amp = resolved_device != "cpu" and torch.cuda.is_available()

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    # Keep Ultralytics config/cache cleanly inside workspace when running sandboxed.
    os.environ.setdefault("YOLO_CONFIG_DIR", str((PROJECT_ROOT / "work" / "ultralytics").resolve()))

    comparison_rows: list[dict[str, Any]] = []
    candidate_weights: dict[str, Path] = {}

    for spec in candidates:
        LOGGER.info(
            "Starting candidate %s (%s): epochs=%d batch=%d freeze=%d imgsz=%d device=%s",
            spec.name,
            spec.weights,
            spec.epochs,
            spec.batch,
            spec.freeze,
            imgsz,
            resolved_device,
        )
        model = YOLO(spec.weights)
        train_kwargs: dict[str, Any] = {
            "data": str(dataset_yaml),
            "epochs": spec.epochs,
            "imgsz": imgsz,
            "batch": spec.batch,
            "workers": workers,
            "device": resolved_device,
            "project": str(runs_dir),
            "name": spec.name,
            "exist_ok": True,
            "seed": RANDOM_STATE,
            "deterministic": True,
            "cache": False,
            "amp": use_amp,
            "patience": patience,
            "lr0": spec.lr0,
            "plots": True,
            "verbose": False,
        }
        if spec.freeze > 0:
            train_kwargs["freeze"] = spec.freeze

        model.train(**train_kwargs)

        best_ckpt = runs_dir / spec.name / "weights" / "best.pt"
        if not best_ckpt.exists():
            best_ckpt = runs_dir / spec.name / "weights" / "last.pt"
        if not best_ckpt.exists():
            raise FileNotFoundError(f"Expected checkpoint missing under {runs_dir / spec.name / 'weights'}")

        val_model = YOLO(str(best_ckpt))
        val_res = val_model.val(
            data=str(dataset_yaml),
            split="val",
            imgsz=imgsz,
            batch=spec.batch,
            workers=workers,
            device=resolved_device,
            plots=False,
            verbose=False,
        )
        speed_dict = getattr(val_res, "speed", {})
        infer_ms = float(speed_dict.get("inference", 0.0))

        row = {
            "name": spec.name,
            "label": spec.label,
            "base_weights": spec.weights,
            "epochs": spec.epochs,
            "batch": spec.batch,
            "freeze_layers": spec.freeze,
            "val_precision": round(float(val_res.box.mp), 4),
            "val_recall": round(float(val_res.box.mr), 4),
            "val_map50": round(float(val_res.box.map50), 4),
            "val_map50_95": round(float(val_res.box.map), 4),
            "val_inference_ms": round(infer_ms, 2),
            "checkpoint": str(best_ckpt),
            "selected": False,
        }
        comparison_rows.append(row)
        candidate_weights[spec.name] = best_ckpt

        # Release CUDA memory explicitly between sequential training runs on 4 GB VRAM.
        del model, val_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    comparison_df = pd.DataFrame(comparison_rows)
    best_idx = int(comparison_df["val_map50_95"].idxmax())
    comparison_df.loc[best_idx, "selected"] = True
    selected_name = str(comparison_df.loc[best_idx, "name"])
    selected_ckpt = candidate_weights[selected_name]

    final_weights_path = models_dir / "best.pt"
    shutil.copy2(selected_ckpt, final_weights_path)
    comparison_df.to_csv(reports_dir / "model_comparison.csv", index=False)
    plot_model_comparison(comparison_df, figures_dir)

    LOGGER.info("Selected %s -> copied weights to %s", selected_name, final_weights_path)

    test_metrics = evaluate_model(
        weights_path=final_weights_path,
        dataset_yaml=dataset_yaml,
        processed_dir=processed_dir,
        reports_dir=reports_dir,
        figures_dir=figures_dir,
        imgsz=imgsz,
        batch=int(comparison_df.loc[best_idx, "batch"]),
        workers=workers,
        device=resolved_device,
    )

    summary = {
        "selected_model": selected_name,
        "selected_weights": str(final_weights_path),
        "device": resolved_device,
        "validation_comparison": comparison_df.drop(columns=["checkpoint"]).to_dict(orient="records"),
        "held_out_test": test_metrics,
    }
    (reports_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate RDD2022 YOLO pavement detectors.")
    parser.add_argument("--mode", choices=["compare", "yolov8n", "yolov8s"], default="compare")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--skip-data-prep", action="store_true")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a 1-epoch CPU pipeline smoke test in work/smoke/ without altering models/ or reports/.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()

    dataset_yaml = YOLO_DATASET_DIR / "dataset.yaml"
    if not args.skip_data_prep or not dataset_yaml.exists():
        run_data_pipeline(raw_dir=RAW_DIR, processed_dir=PROCESSED_DIR, reports_dir=REPORTS_DIR)

    if args.smoke_test:
        smoke_root = PROJECT_ROOT / "work" / "smoke"
        smoke_yaml = _create_smoke_dataset(dataset_yaml, smoke_root / "yolo_dataset")
        smoke_candidates = [
            CandidateSpec(
                name="yolov8n_smoke",
                label="YOLOv8n (CPU Smoke Test)",
                weights="yolov8n.pt",
                epochs=1,
                batch=4,
                freeze=10,
                lr0=0.01,
            )
        ]
        summary = train_and_select(
            dataset_yaml=smoke_yaml,
            candidates=smoke_candidates,
            imgsz=160,
            workers=0,
            device="cpu",
            patience=1,
            runs_dir=smoke_root / "runs",
            models_dir=smoke_root / "models",
            reports_dir=smoke_root / "reports",
            figures_dir=smoke_root / "reports" / "figures",
            processed_dir=PROCESSED_DIR,
        )
        LOGGER.info("CPU smoke test passed: test mAP@50=%.4f", summary["held_out_test"]["overall_map50"])
        return

    candidates = build_candidate_plan(mode=args.mode, epochs=args.epochs, batch_override=args.batch)
    summary = train_and_select(
        dataset_yaml=dataset_yaml,
        candidates=candidates,
        imgsz=args.imgsz,
        workers=args.workers,
        device=args.device,
        patience=args.patience,
        runs_dir=RUNS_DIR,
        models_dir=MODELS_DIR,
        reports_dir=REPORTS_DIR,
        figures_dir=FIGURES_DIR,
        processed_dir=PROCESSED_DIR,
    )
    LOGGER.info(
        "Training & held-out evaluation complete. Selected=%s, test mAP@50=%.4f, test mAP@50-95=%.4f",
        summary["selected_model"],
        summary["held_out_test"]["overall_map50"],
        summary["held_out_test"]["overall_map50_95"],
    )


if __name__ == "__main__":
    main()
