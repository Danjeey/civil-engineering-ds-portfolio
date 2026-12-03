# Road Pavement Distress Detection & Maintenance Prioritization

Reproducible computer vision and pavement asset triage pipeline trained on a curated **4,500-image, 6-country YOLO subset of RDD2022** (`data/raw/`), combining leakage-free grouped dataset splits, Ultralytics YOLOv8 validation model selection, held-out error analysis, a rule-based civil engineering severity scorer, and an interactive Streamlit screening tool.

> **Engineering Notice:** This system is an image-based screening and maintenance-triage demonstration. Certified Pavement Condition Index (ASTM D6433 PCI) ratings, patching quantities, and roadway safety closures require physical field measurement (crack width/depth in mm, lane-area m²) and qualified engineering judgment.

---

## Executive Summary (For Infrastructure & Pavement Managers)

Across **676 held-out test road frames** (**1,150 ground-truth distress instances**, including **106 undamaged background frames**), the selected fine-tuned **YOLOv8n** pipeline (`models/best.pt`, `5.21 ms/frame` GPU inference) delivers:

- **Nearly 2× improvement over frozen-backbone transfer baseline:** Full fine-tuning lifts validation `mAP@50` from **0.259** (frozen backbone baseline) to **0.447** (`mAP@50-95` from **0.114** to **0.228**) and achieves **0.479 mAP@50** (**0.250 mAP@50-95**, **0.546 precision**, **0.447 recall**) on the unseen held-out test split.
- **Structural fatigue & safety prioritization:** On held-out test images, **`D20` Alligator Cracking** reaches **0.512 mAP@50** (**0.584 precision**, **0.469 recall**), and **`D40` Potholes** achieve the highest localization precision (**0.303 mAP@50-95**). Coupling detections with the weighted triage engine flags **64.1%** of ground-truth **Critical / High** frames (`triage_urgent_critical_high_recall = 0.6410`) for immediate patching or structural rehabilitation.
- **Configurable screening vs. crew-dispatch operating point:** Lowering the confidence gate from `0.25` to **`0.15`** increases overall test recall from **43.0%** to **54.2%** (`D40` pothole recall **47.8%**) for rapid safety-corridor screening; raising it to **`0.40`** boosts overall precision to **72.5%** (`D40` precision **64.2%**) to minimize false dispatches.
- **Zero-leakage validation & cross-region generalization:** Perceptual `dHash` + adjacent-frame grouping (`4,342` unique frame groups) prevents near-identical sequential dashcam frames from leaking across `train / val / test`. Generalization is strongest on structured road-view imagery (**United States `F1 = 0.592`**, **China MotorBike `F1 = 0.586`**) and weakest where lighting, camera distance, and label definitions shift (**India `F1 = 0.314`**).

### Before & After End-to-End Screening Showcase

![Before and after pavement distress detections and priority triage](reports/figures/before_after_detections.png)

Each row above compares an untouched held-out test frame (left) against the model's predicted distress bounding boxes and rule-based maintenance triage tier (right)—spanning **Critical** structural failure (`United_States_001131`, `86.3/100`), **High** localized fatigue (`Czech_001167`, `50.2/100`), **Moderate** linear cracking (`China_MotorBike_001769`, `27.3/100`), and **None** clean asphalt (`China_Drone_000057`, `0.0/100`, ignoring surface oil marks and sidewalk pavers).

---

## Model Comparison & Held-Out Test Metrics

### Validation Model Selection (`val`, `n = 675` frames / `1,153` boxes)

| Candidate | Epochs | Batch | Freeze Layers | Val Precision | Val Recall | Val mAP@50 | Val mAP@50-95 | Inference (ms/img) | Selected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `YOLOv8n` (Frozen Backbone Baseline) | 10 | 8 | 10 | 0.3064 | 0.3106 | 0.2590 | 0.1140 | 5.23 | No |
| **`YOLOv8n` (Full Fine-Tune)** | **30** | **8** | **0** | **0.4972** | **0.4653** | **0.4471** | **0.2283** | **5.04** | **Yes** |
| `YOLOv8s` (Full Fine-Tune) | 30 | 4 | 0 | 0.4384 | 0.4705 | 0.4164 | 0.2085 | 11.07 | No |

![Validation model comparison](reports/figures/model_comparison.png)

On a 4 GB VRAM GPU (`NVIDIA GeForce RTX 3050 Ti Laptop GPU`), `YOLOv8n` trains stably with `batch=8` and converges faster in 30 epochs than `YOLOv8s` constrained to `batch=4`—delivering both higher validation `mAP@50-95` (`0.2283` vs. `0.2085`) and **2.2× faster inference** (`5.04 ms` vs. `11.07 ms`).

### Held-Out Test Performance by Distress Class (`test`, `n = 676` frames / `1,150` boxes)

| Class Code | Distress Type | Test Precision | Test Recall | Test mAP@50 | Test mAP@50-95 | Primary Maintenance Treatment |
|---|---|---:|---:|---:|---:|---|
| `D00` | Longitudinal Crack | 0.5337 | 0.4481 | 0.4506 | 0.2224 | Routine crack sealing & wheel-path monitoring |
| `D10` | Transverse Crack | 0.5982 | 0.4322 | 0.4910 | 0.2173 | Routing & hot-pour sealing before moisture ingress |
| `D20` | Alligator Crack | 0.5842 | 0.4690 | 0.5117 | 0.2548 | Base evaluation & partial/full-depth structural patching |
| `D40` | Pothole | 0.4671 | 0.4403 | 0.4623 | 0.3034 | Immediate safety make-safe & hot-mix patching |
| **ALL** | **Overall** | **0.5458** | **0.4474** | **0.4789** | **0.2495** | — |

![Held-out per-class metrics and confusion matrix](reports/figures/per_class_metrics_and_confusion.png)

### Confidence Threshold Operating Curve (Safety Screening vs. Dispatch)

![Confidence threshold precision-recall trade-off](reports/figures/threshold_pr_safety_tradeoff.png)

| Operating Mode | Confidence | Overall Precision | Overall Recall | Overall F1 | `D40` Pothole Precision | `D40` Pothole Recall |
|---|---:|---:|---:|---:|---:|---:|
| High-Recall Safety Screening | 0.15 | 0.4571 | 0.5417 | 0.4958 | 0.3699 | 0.4776 |
| **Default Balanced Triage** | **0.25** | **0.5789** | **0.4304** | **0.4938** | **0.4711** | **0.4254** |
| High-Precision Crew Dispatch | 0.40 | 0.7249 | 0.2887 | 0.4129 | 0.6420 | 0.3881 |

*(Table values computed at `IoU ≥ 0.50` box matching in `reports/threshold_sweep.csv`; Ultralytics overall `mAP` metrics integrate across precision-recall thresholds via `val(split="test")`.)*

---

## Civil Engineering Error Analysis & Regional Generalization

| Country Subset | Test Images | GT Boxes | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `United_States` | 119 | 254 | 141 | 81 | 113 | 0.6351 | 0.5551 | 0.5924 |
| `China_MotorBike` | 74 | 184 | 109 | 79 | 75 | 0.5798 | 0.5924 | 0.5860 |
| `China_Drone` | 81 | 130 | 57 | 51 | 73 | 0.5278 | 0.4385 | 0.4790 |
| `Japan` | 180 | 281 | 106 | 79 | 175 | 0.5730 | 0.3772 | 0.4549 |
| `Czech` | 74 | 108 | 33 | 25 | 75 | 0.5690 | 0.3056 | 0.3976 |
| `India` | 148 | 193 | 45 | 49 | 148 | 0.4787 | 0.2332 | 0.3136 |

![False positives and false negatives visual error analysis](reports/figures/error_analysis_grid.png)

Inspecting the confusion matrix and worst-case held-out frames (`reports/error_cases.csv`) reveals three concrete civil-engineering failure modes:

1. **Near-zero inter-class confusion, dominant foreground/background boundary errors:** In the `IoU ≥ 0.50` confusion matrix, the detector rarely confuses crack types with one another (e.g., only 3 `D00 → D10` and 0 `D40 → D10/D20` errors); most errors are missed hairline cracks (`FN`) and background false alarms (`FP`).
2. **Road-furniture & paint-stripe false positives (`FP`):** As visible in `Japan_000043` (`5 FP`), `China_MotorBike_001532` (`5 FP`), and `China_MotorBike_001044` (`4 FP`), crosswalk bars, utility trench patch edges, and manhole covers trigger `D40` / `D10` false alarms. Crucially, manual inspection of upstream `dronefreak/RDD2022` labels (e.g., `India_001555`, `India_004408`, `China_MotorBike_001964`, `Japan_001377`) shows that several national subsets themselves label utility covers, asphalt patches, or worn lane striping under `D40`—so the detector learns those upstream conventions.
3. **Perspective foreshortening & low-contrast missed cracks (`FN`):** Distant transverse cracks in wide forward-facing dashcam scenes (`Japan_003550`, `Japan_005978`: `7 FN` each) and low-contrast cracks under roadside tree shadows (`India`) shrink below effective resolution at `640×640`, explaining lower recall in `India` (`0.233`) and `Czech` (`0.306`).

---

## Dataset Provenance, Audit & Leakage-Free Splitting

![Dataset class imbalance and country breakdown](reports/figures/class_country_distribution.png)

- **Source & License:** Derived from the publicly labeled portion (`38,385` images; the remaining `9,035` challenge test images have no public labels) of **RDD2022** (Arya et al., *arXiv:2209.08538*, **CC BY-SA 4.0**) via the standardized 4-class YOLO export [`dronefreak/RDD2022`](https://huggingface.co/datasets/dronefreak/RDD2022). *(The Kaggle slugs `sreekaraditya/rdd2022-yolo-crackscan-v2` and `aliabdelmenam/rdd-2022` returned HTTP 404 without local Kaggle credentials, so `src/download.py` stages a reproducible `4,500`-image stratified subset directly into `data/raw/`.)*
- **Subset Audit (`reports/data_audit.json`):**
  - **4,500 valid images** across 6 square-aspect subsets (`Japan`: 1,200; `India`: 1,000; `United_States`: 800; `China_Drone`: 500; `China_MotorBike`: 500; `Czech`: 500), **0 corrupt images**, **0 missing/orphan label files**, **0 invalid YOLO rows**, and **0 out-of-bounds box corners**.
  - **7,633 bounding boxes:** `D00` Longitudinal **3,247** (`42.54%`), `D10` Transverse **1,837** (`24.07%`), `D20` Alligator **1,590** (`20.83%`), `D40` Pothole **959** (`12.56%`; max-to-min ratio **3.386**), plus **668 empty/clean road frames** (`14.84%`).
  - **Norway exclusion:** `Norway` (`8,161` images at `~3650×2044` stitched survey resolution, `0` potholes) is excluded from this `640px` subset to avoid erasing hairline cracks during downscaling.
- **Duplicate & Sequence Leakage Prevention:** `src/data.py` computes exact `SHA-256` digests, 64-bit perceptual `dHash` (`4×16`-bit pigeonhole bands, Hamming `≤ 3`), and same-country adjacent frame sequence links (`gap ≤ 2`, `dHash ≤ 16`), grouping **4,500** images into **4,342** unique frame groups (`189` near-duplicate links, `46` sequence links). `StratifiedGroupKFold` assigns **train (`3,149`) / val (`675`) / test (`676`)** with **zero** shared groups or SHA-256 hashes across splits.

---

## Civil Engineering Severity & Maintenance Scorer (`src/severity.py`)

Each detection passing confidence gating receives a weighted distress contribution:
- **`D40` Pothole** (`base = 10.0`, `area_mult = 35.0`): triggers **`Critical — Urgent Patching`** if `D40 ≥ 2` or (`D40 ≥ 1` with bounding-box area `≥ 1.5%` of frame) or composite index `≥ 65.0`.
- **`D20` Alligator Crack** (`base = 6.5`, `area_mult = 40.0`): escalates to at least **`High — Structural Rehabilitation`** (`index ≥ 40.0` or `D20 ≥ 1`).
- **`D10` Transverse (`base = 2.5`) & `D00` Longitudinal (`base = 2.0`)**: assigned **`Moderate — Preventive Sealing`** (`15.0 ≤ index < 40.0`) or **`Low — Routine Monitoring`** (`0 < index < 15.0`).
- `score_road_segment()` aggregates multi-frame corridor inspections into `mean`, `P90`, and `max` severity indices plus segment-level priority tier.

---

## Repository Structure

```text
pavement-distress-detection/
├── app/streamlit_app.py        # Road photo uploader + held-out frame triage demo
├── data/
│   ├── raw/                    # Immutable 4,500-image RDD2022 YOLO subset
│   └── processed/              # split_manifest.csv, boxes_audit.csv, yolo_dataset/
├── models/best.pt              # Selected fine-tuned YOLOv8n weights
├── reports/
│   ├── data_audit.json         # Image, bbox, resolution, and deduplication audit
│   ├── model_comparison.csv    # Baseline vs YOLOv8n vs YOLOv8s validation metrics
│   ├── test_metrics.json       # Held-out test metrics and confusion matrix
│   ├── per_class_metrics.csv   # Held-out Precision, Recall, mAP@50, mAP@50-95
│   ├── country_metrics.csv     # Held-out generalization across 6 countries
│   ├── threshold_sweep.csv     # Confidence threshold PR/F1 sweep (0.10-0.70)
│   ├── error_cases.csv         # Per-frame FP/FN diagnostics
│   ├── severity_triage_eval.csv# GT vs predicted maintenance priority evaluation
│   └── figures/                # 6 publication-grade 300 DPI PNG charts
├── src/
│   ├── config.py               # Paths, class taxonomy, GPU-safe defaults
│   ├── download.py             # Reproducible stratified subset downloader
│   ├── data.py                 # YOLO validation, dHash deduplication, grouped split
│   ├── severity.py             # Rule-based pavement distress severity & segment triage
│   ├── plots.py                # 300 DPI Matplotlib charts & error/showcase grids
│   ├── train.py                # Baseline + fine-tuned training + --smoke-test mode
│   └── evaluate.py             # Held-out evaluation, threshold sweep & visual grids
├── tests/test_pavement.py      # 21 pytest unit, split-leak, severity & AppTest checks
├── pyproject.toml              # Ruff isort config
├── pytest.ini
└── requirements.txt
```

---

## Run Locally & Reproduce

Use Python 3.12 from `pavement-distress-detection/` (for NVIDIA GPU training, install CUDA-enabled PyTorch `cu124` first or use `requirements.txt`):

```powershell
uv venv .venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt

# 1. Stage the 4,500-image YOLO subset (skip if data/raw/ is already populated)
python -m src.download

# 2. Audit raw boxes/images and create leakage-free train/val/test splits
python -m src.data

# 3. Fast CPU verification (1 epoch on 16-image smoke subset in work/smoke/)
python -m src.train --smoke-test --skip-data-prep

# 4. Full GPU model comparison (YOLOv8n frozen baseline vs YOLOv8n vs YOLOv8s) + test eval
python -m src.train --skip-data-prep --epochs 30

# 5. Re-run held-out evaluation & regenerate all figures
python -m src.evaluate

# 6. Verify lint, tests, and launch the interactive Streamlit app
ruff check src tests app
pytest -q
streamlit run app/streamlit_app.py
```

### Deploy on Streamlit Community Cloud

When deploying from a GitHub monorepo to Streamlit Community Cloud:
- **Main file path:** `pavement-distress-detection/app/streamlit_app.py`
- **Python version (Advanced settings):** `3.12`
- `app/requirements.txt` installs CPU-only PyTorch (`2.6.0+cpu`) + Ultralytics, the repository-root `packages.txt` installs `libgl1` and `libglib2.0-0` for OpenCV on Linux, and `assets/samples/` provides preloaded test frames when `data/processed/yolo_dataset/` is not committed.

---

## Scope & Limitations

1. **Image-based screening vs. physical engineering survey:** Monocular bounding boxes do not measure crack width in millimeters, rut depth, or physical lane area (`m²`). `severity_index` (`0–100`) is a visual triage heuristic, not a substitute for ASTM D6433 PCI surveys.
2. **Upstream label heterogeneity (`D40`):** Visual error auditing confirmed that RDD2022 annotations vary by country—including utility manholes, repaired patches, and worn paint markings boxed under `D40` in some subsets—which directly limits `D40` precision (`0.467`) and caps cross-country consistency.
3. **Ultralytics licensing & resolution bounds:** Ultralytics YOLOv8 uses **AGPL-3.0** by default (note for proprietary commercial integration; exportable to ONNX for CPU edge deployment). High-resolution wide survey imagery (`Norway` `~3650×2044`) requires tiled/SAHI inference rather than `640×640` resizing.
