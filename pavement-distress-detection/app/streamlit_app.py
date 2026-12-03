"""Interactive Road Pavement Distress Detection & Maintenance Priority Screener.

Run from ``pavement-distress-detection/`` via ``streamlit run app/streamlit_app.py``.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "ultralytics"))

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    CLASS_CODES,
    CLASS_DISPLAY_NAMES,
    DEFAULT_IMGSZ,
    MODELS_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    YOLO_DATASET_DIR,
)
from src.severity import DISTRESS_WEIGHTS, DetectionRecord, score_frame

RGB_CLASS_COLORS: dict[int, tuple[int, int, int]] = {
    0: (0, 114, 178),   # D00 Longitudinal - Blue
    1: (230, 159, 0),   # D10 Transverse - Amber
    2: (204, 121, 167), # D20 Alligator - Magenta
    3: (213, 94, 0),    # D40 Pothole - Vermilion
}

TIER_STYLES: dict[str, tuple[str, str]] = {
    "Critical": ("#991b1b", "#fee2e2"),
    "High": ("#9a3412", "#ffedd5"),
    "Moderate": ("#92400e", "#fef3c7"),
    "Low": ("#1e40af", "#dbeafe"),
    "None": ("#065f46", "#d1fae5"),
}


@st.cache_resource(show_spinner=False)
def load_detector(weights_path: str, mtime_ns: int, size: int) -> YOLO:
    """Load trained YOLO weights cleanly with cache invalidation on file update."""
    del mtime_ns, size
    return YOLO(weights_path)


@st.cache_data(show_spinner=False)
def load_json_if_exists(path_str: str) -> dict[str, Any] | None:
    path = Path(path_str)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_csv_if_exists(path_str: str) -> pd.DataFrame | None:
    path = Path(path_str)
    if not path.exists():
        return None
    return pd.read_csv(path)


def annotate_image(
    image: Image.Image,
    detections: list[DetectionRecord],
) -> Image.Image:
    """Draw colorblind-safe distress boxes and class/confidence labels on a road image."""
    annotated = ImageOps.exif_transpose(image).convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    w_px, h_px = annotated.size
    stroke = max(2, min(w_px, h_px) // 180)
    font = ImageFont.load_default()

    for det in detections:
        x1 = max(0, int((det.cx - det.width / 2.0) * w_px))
        y1 = max(0, int((det.cy - det.height / 2.0) * h_px))
        x2 = min(w_px - 1, int((det.cx + det.width / 2.0) * w_px))
        y2 = min(h_px - 1, int((det.cy + det.height / 2.0) * h_px))
        color = RGB_CLASS_COLORS[det.class_id]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=stroke)

        label = f"{CLASS_CODES[det.class_id]} {det.confidence:.2f}"
        text_bbox = draw.textbbox((x1, y1), label, font=font)
        tw = text_bbox[2] - text_bbox[0]
        th = text_bbox[3] - text_bbox[1]
        label_y = max(0, y1 - th - 6)
        draw.rectangle([x1, label_y, min(w_px, x1 + tw + 8), label_y + th + 4], fill=color)
        draw.text((x1 + 4, label_y + 2), label, fill=(255, 255, 255), font=font)

    return annotated


def run_frame_inference(
    model: YOLO,
    image: Image.Image,
    conf_threshold: float,
    imgsz: int = DEFAULT_IMGSZ,
) -> list[DetectionRecord]:
    """Run YOLO inference on a PIL image and return validated DetectionRecord objects."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    results = model.predict(source=rgb, imgsz=imgsz, conf=conf_threshold, iou=0.60, verbose=False)
    records: list[DetectionRecord] = []
    if not results:
        return records

    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return records

    cls_ids = boxes.cls.cpu().numpy().astype(int)
    confs = boxes.conf.cpu().numpy().astype(float)
    xywhn = boxes.xywhn.cpu().numpy().astype(float)
    for cid, conf, (cx, cy, w, h) in zip(cls_ids, confs, xywhn, strict=True):
        if cid not in CLASS_CODES or w <= 0.0 or h <= 0.0:
            continue
        records.append(
            DetectionRecord(
                class_id=int(cid),
                confidence=float(np.clip(conf, 0.0, 1.0)),
                width=float(np.clip(w, 1e-6, 1.0)),
                height=float(np.clip(h, 1e-6, 1.0)),
                cx=float(np.clip(cx, 0.0, 1.0)),
                cy=float(np.clip(cy, 0.0, 1.0)),
            )
        )
    return records


def main() -> None:
    st.set_page_config(
        page_title="Pavement Distress Screening & Maintenance Triage",
        layout="wide",
    )
    st.title("Road Pavement Distress Detection & Maintenance Prioritization")
    st.caption(
        "RDD2022 YOLO object-detection screener with rule-based civil engineering severity scoring. "
        "Screening demonstration only — field repair decisions require physical inspection and local agency standards."
    )

    weights_path = MODELS_DIR / "best.pt"
    if not weights_path.exists():
        st.error(
            f"Trained model weights not found at `{weights_path}`. "
            "Run `python -m src.train` first to generate `models/best.pt`."
        )
        st.stop()

    stat = weights_path.stat()
    detector = load_detector(str(weights_path), stat.st_mtime_ns, stat.st_size)

    with st.sidebar:
        st.header("Inspection Settings")
        source_mode = st.radio(
            "Image source",
            options=["Upload road photo", "Held-out test sample"],
            index=0,
        )
        preset = st.radio(
            "Operating preset",
            options=[
                "Balanced screening (0.25)",
                "High-recall safety sweep (0.15)",
                "High-precision crew dispatch (0.40)",
                "Custom slider",
            ],
            index=0,
        )
        preset_map = {
            "Balanced screening (0.25)": 0.25,
            "High-recall safety sweep (0.15)": 0.15,
            "High-precision crew dispatch (0.40)": 0.40,
        }
        if preset == "Custom slider":
            conf_threshold = st.slider("Confidence threshold", min_value=0.10, max_value=0.75, value=0.25, step=0.05)
        else:
            conf_threshold = preset_map[preset]
            st.info(f"Active confidence threshold: **{conf_threshold:.2f}**")

        st.markdown("---")
        st.markdown("**Distress Class Taxonomy**")
        for cid, display in CLASS_DISPLAY_NAMES.items():
            weight = DISTRESS_WEIGHTS[cid]["base_weight"]
            st.caption(f"• **{display}** (severity base weight: `{weight}`)")

    selected_image: Image.Image | None = None
    image_label = ""

    if source_mode == "Upload road photo":
        uploaded = st.file_uploader("Upload asphalt/concrete pavement image", type=["jpg", "jpeg", "png", "webp"])
        if uploaded is not None:
            selected_image = Image.open(uploaded)
            image_label = uploaded.name
    else:
        local_test_dir = YOLO_DATASET_DIR / "images" / "test"
        cloud_sample_dir = ROOT / "assets" / "samples"
        using_local_test = local_test_dir.exists() and any(local_test_dir.iterdir())
        sample_img_dir = local_test_dir if using_local_test else cloud_sample_dir
        triage_csv = (
            REPORTS_DIR / "severity_triage_eval.csv"
            if using_local_test
            else ROOT / "assets" / "samples_manifest.csv"
        )
        triage_df = load_csv_if_exists(str(triage_csv))
        if triage_df is not None and sample_img_dir.exists() and not triage_df.empty:
            tiers = ["All", "Critical", "High", "Moderate", "Low", "None"]
            tier_filter = st.selectbox("Filter held-out test frames by predicted tier", tiers, index=0)
            filtered = triage_df if tier_filter == "All" else triage_df[triage_df["pred_tier"] == tier_filter]
            if filtered.empty:
                filtered = triage_df
            sample_options = filtered.sort_values("pred_severity_index", ascending=False)["image_stem"].head(50).tolist()
            chosen_stem = st.selectbox("Held-out test image", sample_options)
            candidate_paths = list(sample_img_dir.glob(f"{chosen_stem}.*"))
            if candidate_paths:
                selected_image = Image.open(candidate_paths[0])
                image_label = candidate_paths[0].name
        elif sample_img_dir.exists():
            sample_files = sorted(p for p in sample_img_dir.iterdir() if p.is_file())[:30]
            if sample_files:
                chosen_file = st.selectbox("Held-out test image", [p.name for p in sample_files])
                selected_image = Image.open(sample_img_dir / chosen_file)
                image_label = chosen_file

    inspect_tab, benchmark_tab = st.tabs(["Road Frame Inspection", "Model & Dataset Benchmarks"])

    with inspect_tab:
        if selected_image is None:
            st.info("Upload a road image in the sidebar or switch to **Held-out test sample** to inspect real RDD2022 test frames.")
        else:
            detections = run_frame_inference(detector, selected_image, conf_threshold=conf_threshold)
            assessment = score_frame(detections, min_confidence=conf_threshold)
            annotated = annotate_image(selected_image, detections)

            fg_hex, bg_hex = TIER_STYLES.get(assessment.priority_tier, ("#1f2937", "#f3f4f6"))
            st.markdown(
                f"""
                <div style="padding: 1rem 1.25rem; border-radius: 0.6rem; background-color: {bg_hex}; border-left: 6px solid {fg_hex}; margin-bottom: 1rem;">
                    <div style="color: {fg_hex}; font-weight: 700; font-size: 1.1rem;">
                        Maintenance Priority: {assessment.priority_tier.upper()} &nbsp;|&nbsp; Severity Index: {assessment.severity_index:.1f} / 100
                    </div>
                    <div style="color: #1f2937; margin-top: 0.35rem;">
                        <strong>Recommended Action:</strong> {assessment.recommended_action}<br/>
                        <strong>Triage Rationale:</strong> {assessment.trigger_reason}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Original Input")
                st.image(ImageOps.exif_transpose(selected_image), caption=image_label, width="stretch")
            with col2:
                st.subheader("Detected Distress Overlay")
                st.image(
                    annotated,
                    caption=f"{assessment.total_detections} detection(s) at conf ≥ {conf_threshold:.2f}",
                    width="stretch",
                )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("D00 Longitudinal", assessment.counts_by_code["D00"])
            m2.metric("D10 Transverse", assessment.counts_by_code["D10"])
            m3.metric("D20 Alligator", assessment.counts_by_code["D20"])
            m4.metric("D40 Pothole", assessment.counts_by_code["D40"])

            if detections:
                det_rows = [
                    {
                        "Code": CLASS_CODES[d.class_id],
                        "Distress Type": CLASS_DISPLAY_NAMES[d.class_id],
                        "Confidence": round(d.confidence, 3),
                        "Box Area (% frame)": round(d.area_ratio * 100.0, 2),
                        "Treatment": DISTRESS_WEIGHTS[d.class_id]["treatment"],
                    }
                    for d in sorted(detections, key=lambda item: item.confidence, reverse=True)
                ]
                st.dataframe(pd.DataFrame(det_rows), width="stretch", hide_index=True)

    with benchmark_tab:
        test_metrics = load_json_if_exists(str(REPORTS_DIR / "test_metrics.json"))
        comp_df = load_csv_if_exists(str(REPORTS_DIR / "model_comparison.csv"))
        per_cls_df = load_csv_if_exists(str(REPORTS_DIR / "per_class_metrics.csv"))
        country_df = load_csv_if_exists(str(REPORTS_DIR / "country_metrics.csv"))

        if test_metrics is not None:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Held-Out Test mAP@50", f"{test_metrics['overall_map50']:.3f}")
            k2.metric("Held-Out Test mAP@50-95", f"{test_metrics['overall_map50_95']:.3f}")
            k3.metric("Overall Precision", f"{test_metrics['overall_precision']:.3f}")
            k4.metric("Overall Recall", f"{test_metrics['overall_recall']:.3f}")

        if comp_df is not None:
            st.subheader("Validation Model Comparison")
            st.dataframe(comp_df.drop(columns=["checkpoint"], errors="ignore"), width="stretch", hide_index=True)

        if per_cls_df is not None:
            st.subheader("Held-Out Test Per-Class Metrics")
            st.dataframe(per_cls_df, width="stretch", hide_index=True)

        if country_df is not None:
            st.subheader("Held-Out Test Generalization by Country Subset")
            st.dataframe(country_df, width="stretch", hide_index=True)

        audit_json = load_json_if_exists(str(REPORTS_DIR / "data_audit.json"))
        if audit_json is not None:
            with st.expander("Dataset Integrity & Deduplication Audit"):
                st.json(
                    {
                        "valid_images": audit_json.get("valid_images"),
                        "total_bounding_boxes": audit_json.get("total_bounding_boxes"),
                        "class_box_counts": audit_json.get("class_box_counts"),
                        "deduplication": audit_json.get("deduplication"),
                        "norway_exclusion_note": audit_json.get("norway_exclusion_note"),
                    }
                )

        manifest_exists = (PROCESSED_DIR / "split_manifest.csv").exists()
        if not manifest_exists:
            st.warning("Run `python -m src.data` and `python -m src.train` to populate full evaluation artifacts.")


if __name__ == "__main__":
    main()
