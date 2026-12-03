"""Generate 300 DPI charts and annotated visual grids for pavement distress analysis."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patches
from PIL import Image, ImageOps

from src.config import CLASS_CODES, CLASS_NAMES, FIGURES_DIR

LOGGER = logging.getLogger(__name__)

# Colorblind-safe Okabe-Ito inspired palette for the 4 distress classes.
CLASS_COLORS: dict[int, str] = {
    0: "#0072B2",  # D00 Longitudinal - Blue
    1: "#E69F00",  # D10 Transverse - Amber/Orange
    2: "#CC79A7",  # D20 Alligator - Purple/Magenta
    3: "#D55E00",  # D40 Pothole - Vermilion/Red-Orange
}

NAVY = "#1b4965"
TEAL = "#2a9d8f"
AMBER = "#d97706"
BRICK = "#b83a4b"
SLATE = "#64748b"


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    LOGGER.info("Saved figure %s", path)


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def plot_dataset_eda(
    manifest_df: pd.DataFrame,
    boxes_df: pd.DataFrame,
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """Plot distress class imbalance and country-by-class composition."""
    _configure_style()
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(13.6, 5.2),
        gridspec_kw={"width_ratios": [1.0, 1.35]},
        layout="constrained",
    )

    code_order = ["D00", "D10", "D20", "D40"]
    label_map = {
        "D00": "D00\nLongitudinal",
        "D10": "D10\nTransverse",
        "D20": "D20\nAlligator",
        "D40": "D40\nPothole",
    }
    counts = boxes_df["class_code"].value_counts().reindex(code_order, fill_value=0)
    total = int(counts.sum())
    colors = [CLASS_COLORS[i] for i in range(4)]

    bars = ax1.bar([label_map[c] for c in code_order], counts.to_numpy(), color=colors, width=0.62)
    for bar, count in zip(bars, counts.to_numpy(), strict=True):
        pct = (100.0 * count / total) if total else 0.0
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(counts.max() * 0.015, 5),
            f"{count:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set(
        title=f"Distress Class Distribution ({total:,} bounding boxes)",
        ylabel="Annotated boxes (count)",
        ylim=(0, counts.max() * 1.18 if counts.max() > 0 else 10),
    )
    ax1.grid(axis="y", alpha=0.2)
    ax1.set_axisbelow(True)

    ctry_cls = (
        boxes_df.groupby(["country", "class_code"], observed=False)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=code_order, fill_value=0)
    )
    ctry_cls = ctry_cls.loc[ctry_cls.sum(axis=1).sort_values(ascending=True).index]
    bottom = np.zeros(len(ctry_cls), dtype=float)
    y_pos = np.arange(len(ctry_cls))
    for idx, code in enumerate(code_order):
        vals = ctry_cls[code].to_numpy(dtype=float)
        ax2.barh(
            y_pos,
            vals,
            left=bottom,
            color=CLASS_COLORS[idx],
            label=f"{code} ({CLASS_NAMES[idx].replace('_', ' ')})",
            height=0.65,
        )
        bottom += vals

    img_counts = manifest_df["country"].value_counts()
    y_labels = [f"{ctry.replace('_', ' ')} ({img_counts.get(ctry, 0):,})" for ctry in ctry_cls.index]
    ax2.set_yticks(y_pos, y_labels)
    ax2.set(
        title="Bounding-Box Composition by National Subset",
        xlabel="Annotated boxes (count)",
    )
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax2.grid(axis="x", alpha=0.2)
    ax2.set_axisbelow(True)

    fig.suptitle(
        "RDD2022 Curated 6-Country Subset: Class Imbalance & Regional Distress Shift",
        fontsize=12.5,
        fontweight="bold",
    )
    out = output_dir / "class_country_distribution.png"
    _save(fig, out)
    return out


def plot_model_comparison(comparison_df: pd.DataFrame, output_dir: Path = FIGURES_DIR) -> Path:
    """Compare validation mAP@50, mAP@50-95, and inference latency across candidates."""
    _configure_style()
    df = comparison_df.sort_values("val_map50_95", ascending=True).reset_index(drop=True)
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(12.8, max(4.2, 0.9 * len(df) + 1.8)),
        layout="constrained",
    )

    y = np.arange(len(df))
    h = 0.34
    ax1.barh(y - h / 2, df["val_map50"], height=h, color=NAVY, label="Val mAP@50")
    ax1.barh(y + h / 2, df["val_map50_95"], height=h, color=TEAL, label="Val mAP@50-95")
    for idx, row in df.iterrows():
        tag = " [selected]" if bool(row.get("selected", False)) else ""
        ax1.text(row["val_map50"] + 0.008, idx - h / 2, f"{row['val_map50']:.3f}", va="center", fontsize=8.5)
        ax1.text(
            row["val_map50_95"] + 0.008,
            idx + h / 2,
            f"{row['val_map50_95']:.3f}{tag}",
            va="center",
            fontsize=8.5,
            fontweight="bold" if tag else "normal",
        )
    ax1.set_yticks(y, df["label"].tolist())
    ax1.set(
        title="Validation Detection Accuracy",
        xlabel="Mean Average Precision (0–1)",
        xlim=(0, min(1.05, max(df["val_map50"].max() * 1.28, 0.25))),
    )
    ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    ax1.grid(axis="x", alpha=0.2)
    ax1.set_axisbelow(True)

    bar_colors = [AMBER if bool(sel) else SLATE for sel in df["selected"]]
    bars = ax2.barh(y, df["val_inference_ms"], height=0.52, color=bar_colors)
    for bar, val in zip(bars, df["val_inference_ms"], strict=True):
        ax2.text(val + max(df["val_inference_ms"].max() * 0.02, 0.2), bar.get_y() + bar.get_height() / 2, f"{val:.1f} ms", va="center", fontsize=8.5)
    ax2.set_yticks(y, df["label"].tolist())
    ax2.set(
        title="Validation Inference Latency per Image",
        xlabel="Inference latency (ms / frame)",
        xlim=(0, max(df["val_inference_ms"].max() * 1.25, 1.0)),
    )
    ax2.grid(axis="x", alpha=0.2)
    ax2.set_axisbelow(True)

    fig.suptitle("Validation Model Selection: Frozen-Backbone Baseline vs. Fine-Tuned Detectors", fontsize=12, fontweight="bold")
    out = output_dir / "model_comparison.png"
    _save(fig, out)
    return out


def plot_per_class_and_confusion(
    per_class_df: pd.DataFrame,
    confusion_matrix: np.ndarray,
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """Plot held-out test per-class metrics and IoU>=0.50 confusion matrix."""
    _configure_style()
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(13.8, 5.4),
        gridspec_kw={"width_ratios": [1.12, 1.0]},
        layout="constrained",
    )

    df = per_class_df[per_class_df["class_code"].isin(["D00", "D10", "D20", "D40"])].copy()
    x = np.arange(len(df))
    w = 0.20
    metrics = [
        ("precision", "Precision", NAVY),
        ("recall", "Recall", TEAL),
        ("map50", "mAP@50", AMBER),
        ("map50_95", "mAP@50-95", BRICK),
    ]
    for offset, (col, label, color) in enumerate(metrics):
        vals = df[col].to_numpy(dtype=float)
        pos = x + (offset - 1.5) * w
        ax1.bar(pos, vals, width=w, color=color, label=label)
        for px, pv in zip(pos, vals, strict=True):
            ax1.text(px, pv + 0.015, f"{pv:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)

    short_names = {
        "D00": "D00\nLongitudinal",
        "D10": "D10\nTransverse",
        "D20": "D20\nAlligator",
        "D40": "D40\nPothole",
    }
    ax1.set_xticks(x, [short_names.get(r.class_code, r.class_code) for r in df.itertuples()])
    ax1.set(
        title="Held-Out Test Metrics by Distress Class",
        ylabel="Score (0–1)",
        ylim=(0, min(1.12, max(df[["precision", "recall", "map50"]].to_numpy().max() + 0.18, 0.4))),
    )
    ax1.legend(frameon=False, ncol=2, loc="upper right", fontsize=8.5)
    ax1.grid(axis="y", alpha=0.2)
    ax1.set_axisbelow(True)

    labels = ["D00", "D10", "D20", "D40", "BG (FP/FN)"]
    row_sums = confusion_matrix.sum(axis=1, keepdims=True)
    norm_cm = np.divide(confusion_matrix.astype(float), np.where(row_sums == 0, 1.0, row_sums))
    im = ax2.imshow(norm_cm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="Row-normalized share")
    ax2.set_xticks(np.arange(len(labels)), labels, rotation=25, ha="right")
    ax2.set_yticks(np.arange(len(labels)), labels)
    ax2.set(
        title="Held-Out Test Confusion Matrix (IoU ≥ 0.50, conf ≥ 0.25)",
        xlabel="Predicted class (column)",
        ylabel="Ground-truth class (row)",
    )
    for i in range(norm_cm.shape[0]):
        for j in range(norm_cm.shape[1]):
            count = int(confusion_matrix[i, j])
            pct = norm_cm[i, j]
            txt_color = "white" if pct >= 0.55 else "#111827"
            ax2.text(j, i, f"{count}\n({pct:.0%})", ha="center", va="center", color=txt_color, fontsize=7.8)

    out = output_dir / "per_class_metrics_and_confusion.png"
    _save(fig, out)
    return out


def plot_threshold_tradeoff(threshold_df: pd.DataFrame, output_dir: Path = FIGURES_DIR) -> Path:
    """Plot confidence threshold precision-recall trade-off across distress classes."""
    _configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9), layout="constrained")

    overall = threshold_df[threshold_df["class_code"] == "ALL"].sort_values("conf_threshold")
    ax1.plot(overall["conf_threshold"], overall["recall"], marker="o", color=TEAL, linewidth=2.2, label="Recall (Safety Screening)")
    ax1.plot(overall["conf_threshold"], overall["precision"], marker="s", color=NAVY, linewidth=2.2, label="Precision (Crew Dispatch)")
    ax1.plot(overall["conf_threshold"], overall["f1"], marker="^", color=AMBER, linewidth=2.0, linestyle="--", label="F1 Score")
    ax1.axvline(0.25, color=SLATE, linestyle=":", linewidth=1.3, label="Default threshold (0.25)")
    ax1.set(
        title="Overall Held-Out Test Operating Curve",
        xlabel="Confidence threshold",
        ylabel="Score (0–1)",
        ylim=(0, 1.02),
    )
    ax1.legend(frameon=False, fontsize=8.5)
    ax1.grid(alpha=0.2)

    for idx, code in enumerate(("D00", "D10", "D20", "D40")):
        sub = threshold_df[threshold_df["class_code"] == code].sort_values("conf_threshold")
        if sub.empty:
            continue
        ax2.plot(
            sub["conf_threshold"],
            sub["recall"],
            marker="o",
            markersize=4,
            linewidth=2.0 if code in ("D20", "D40") else 1.5,
            color=CLASS_COLORS[idx],
            label=f"{code} ({CLASS_NAMES[idx].replace('_', ' ')})",
        )
    ax2.axvline(0.25, color=SLATE, linestyle=":", linewidth=1.3)
    ax2.set(
        title="Per-Class Recall vs. Confidence Threshold",
        xlabel="Confidence threshold",
        ylabel="Recall (IoU ≥ 0.50)",
        ylim=(0, 1.02),
    )
    ax2.legend(frameon=False, fontsize=8.5)
    ax2.grid(alpha=0.2)

    fig.suptitle("Safety Screening vs. Maintenance Dispatch Threshold Analysis (Held-Out Test)", fontsize=12, fontweight="bold")
    out = output_dir / "threshold_pr_safety_tradeoff.png"
    _save(fig, out)
    return out


def _draw_boxes_on_ax(
    ax: plt.Axes,
    image_path: Path,
    gt_boxes: list[dict[str, Any]],
    pred_boxes: list[dict[str, Any]],
    show_gt: bool = True,
) -> None:
    with Image.open(image_path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        w_px, h_px = rgb.size
    ax.imshow(rgb)

    if show_gt:
        for box in gt_boxes:
            x1 = (box["cx"] - box["width"] / 2.0) * w_px
            y1 = (box["cy"] - box["height"] / 2.0) * h_px
            bw = box["width"] * w_px
            bh = box["height"] * h_px
            rect = patches.Rectangle(
                (x1, y1), bw, bh, linewidth=1.8, edgecolor="#16a34a", facecolor="none", linestyle="--"
            )
            ax.add_patch(rect)
            ax.text(
                min(max(4, x1), max(4, w_px - 65)),
                max(12, y1 - 4),
                f"GT:{CLASS_CODES[int(box['class_id'])]}",
                color="white",
                fontsize=7.2,
                bbox={"facecolor": "#16a34a", "alpha": 0.85, "pad": 1.2, "edgecolor": "none"},
            )

    for box in pred_boxes:
        cid = int(box["class_id"])
        color = CLASS_COLORS.get(cid, "#ef4444")
        x1 = (box["cx"] - box["width"] / 2.0) * w_px
        y1 = (box["cy"] - box["height"] / 2.0) * h_px
        bw = box["width"] * w_px
        bh = box["height"] * h_px
        rect = patches.Rectangle((x1, y1), bw, bh, linewidth=2.0, edgecolor=color, facecolor="none")
        ax.add_patch(rect)
        conf_txt = f" {box['confidence']:.2f}" if "confidence" in box else ""
        ax.text(
            min(max(4, x1), max(4, w_px - 75)),
            min(h_px - 10, max(14, y1 + bh + 10)),
            f"{CLASS_CODES[cid]}{conf_txt}",
            color="white",
            fontsize=7.2,
            bbox={"facecolor": color, "alpha": 0.9, "pad": 1.2, "edgecolor": "none"},
        )
    ax.axis("off")


def plot_error_analysis_grid(
    fp_cases: list[dict[str, Any]],
    fn_cases: list[dict[str, Any]],
    output_dir: Path = FIGURES_DIR,
) -> Path | None:
    """Render visual error-analysis grid of worst false positives and false negatives."""
    cases = [(c, "False Positive") for c in fp_cases[:3]] + [(c, "False Negative") for c in fn_cases[:3]]
    if not cases:
        return None

    _configure_style()
    cols = 3
    rows = 2 if len(cases) > 3 else 1
    fig, axes = plt.subplots(rows, cols, figsize=(13.5, 4.4 * rows), layout="constrained")
    axes_flat = np.atleast_1d(axes).ravel()

    for ax_idx, ax in enumerate(axes_flat):
        if ax_idx >= len(cases):
            ax.axis("off")
            continue
        case, kind = cases[ax_idx]
        _draw_boxes_on_ax(ax, Path(case["image_path"]), case["gt_boxes"], case["pred_boxes"], show_gt=True)
        ax.set_title(
            f"{kind} | {case['image_stem']}\n"
            f"FP={case['fp_count']}  FN={case['fn_count']}  (dashed green=GT, solid=Pred)",
            fontsize=8.5,
        )

    fig.suptitle("Held-Out Test Error Analysis: Representative False Positives & Missed Distress", fontsize=12, fontweight="bold")
    out = output_dir / "error_analysis_grid.png"
    _save(fig, out)
    return out


def plot_before_after_showcase(
    showcase_cases: list[dict[str, Any]],
    output_dir: Path = FIGURES_DIR,
) -> Path | None:
    """Render side-by-side raw input vs detection + maintenance priority showcase."""
    selected = showcase_cases[:4]
    if not selected:
        return None

    _configure_style()
    n_rows = len(selected)
    fig, axes = plt.subplots(n_rows, 2, figsize=(11.2, 4.0 * n_rows), layout="constrained")
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, case in enumerate(selected):
        ax_raw, ax_pred = axes[row_idx, 0], axes[row_idx, 1]
        _draw_boxes_on_ax(ax_raw, Path(case["image_path"]), [], [], show_gt=False)
        ax_raw.set_title(f"Before (Raw Road Frame): {case['image_stem']}", fontsize=9.2)

        _draw_boxes_on_ax(ax_pred, Path(case["image_path"]), [], case["pred_boxes"], show_gt=False)
        ax_pred.set_title(
            f"After (Pred): Tier={case['priority_tier']} | Score={case['severity_index']:.1f}/100\n"
            f"{case['recommended_action']}",
            fontsize=8.8,
        )

    fig.suptitle(
        "End-to-End Pavement Screening: Raw Frames vs. Automated Distress & Priority Triage",
        fontsize=12,
        fontweight="bold",
    )
    out = output_dir / "before_after_detections.png"
    _save(fig, out)
    return out
