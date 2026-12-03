"""Interactive, educational screening of concrete strength predictions.

Run from the repository root with ``streamlit run app/streamlit_app.py``.
Training must first create the model and its companion training artifacts.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    # The serialized pipeline contains the project's importable transformer.
    sys.path.insert(0, str(ROOT))

from src.config import RANDOM_STATE

LOGGER = logging.getLogger(__name__)
MODEL_PATH = ROOT / "models" / "concrete_strength_pipeline.joblib"
BACKGROUND_PATH = ROOT / "models" / "explanation_background.csv"
RANGES_PATH = ROOT / "models" / "training_ranges.json"
FEATURES = [
    "cement",
    "slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_aggregate",
    "fine_aggregate",
    "age",
]
LABELS = {
    "cement": "Cement",
    "slag": "Blast furnace slag",
    "fly_ash": "Fly ash",
    "water": "Water",
    "superplasticizer": "Superplasticizer",
    "coarse_aggregate": "Coarse aggregate",
    "fine_aggregate": "Fine aggregate",
    "age": "Age",
}
SCREENING_AGE = 28
SCREENING_MARGIN = 0.10


@st.cache_resource(show_spinner=False)
def load_pipeline(path: str, modified_ns: int, size: int) -> Any:
    """Load only the project-owned artifact; file metadata invalidates the cache."""
    del modified_ns, size
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_training_ranges(path: str, modified_ns: int, size: int) -> dict[str, dict[str, float]]:
    """Read and check the ranges measured on the training partition."""
    del modified_ns, size
    with open(path, encoding="utf-8") as file:
        raw = json.load(file)
    ranges: dict[str, dict[str, float]] = {}
    for column in FEATURES:
        lower = float(raw[column]["min"])
        upper = float(raw[column]["max"])
        if not np.isfinite([lower, upper]).all() or lower > upper:
            raise ValueError(f"Invalid training range for {column}.")
        ranges[column] = {"min": lower, "max": upper}
    return ranges


@st.cache_data(show_spinner=False)
def load_background(path: str, modified_ns: int, size: int) -> pd.DataFrame:
    """Read the saved, fixed sample of raw training inputs used for SHAP."""
    del modified_ns, size
    frame = pd.read_csv(path)
    if frame.empty or any(column not in frame.columns for column in FEATURES):
        raise ValueError("The explanation background is empty or has missing columns.")
    frame = frame.loc[:, FEATURES].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("The explanation background has non-finite values.")
    return frame


def file_signature(path: Path) -> tuple[str, int, int]:
    """Return a hashable file identity, including modifications and size."""
    stat = path.stat()
    return str(path), stat.st_mtime_ns, stat.st_size


def find_outside_ranges(
    inputs: dict[str, float], ranges: dict[str, dict[str, float]]
) -> list[str]:
    """Describe raw inputs outside the marginal training-data ranges."""
    warnings = []
    for feature in FEATURES:
        low, high = ranges[feature]["min"], ranges[feature]["max"]
        value = inputs[feature]
        if value < low or value > high:
            unit = "days" if feature == "age" else "kg/m³"
            warnings.append(f"{LABELS[feature]}: {value:g} {unit} (training: {low:g}–{high:g})")
    return warnings


def screening_status(prediction: float, target: float) -> tuple[str, str]:
    """Apply an arbitrary ±10% demonstration band around the selected target."""
    if prediction >= target * (1 + SCREENING_MARGIN):
        return "PASS", "At least 10% above the selected benchmark."
    if prediction >= target * (1 - SCREENING_MARGIN):
        return "MARGINAL", "Within the illustrative ±10% band around the benchmark."
    return "FAIL", "More than 10% below the selected benchmark."


def explain_prediction(pipeline: Any, background: pd.DataFrame, inputs: pd.DataFrame) -> tuple[float, np.ndarray]:
    """Explain the whole pipeline over raw inputs, avoiding duplicated ratios."""
    import shap

    def predict(raw_values: Any) -> np.ndarray:
        frame = pd.DataFrame(np.asarray(raw_values), columns=FEATURES)
        return np.asarray(pipeline.predict(frame), dtype=float)

    explainer = shap.Explainer(
        predict,
        background.loc[:, FEATURES],
        algorithm="permutation",
        seed=RANDOM_STATE,
    )
    # Eight forward/reverse permutations: approximate but locally additive.
    explanation = explainer(inputs.loc[:, FEATURES], max_evals=(2 * len(FEATURES) + 1) * 8)
    values = np.asarray(explanation.values, dtype=float).reshape(-1)
    baseline = float(np.asarray(explanation.base_values, dtype=float).reshape(-1)[0])
    prediction = float(predict(inputs)[0])
    if len(values) != len(FEATURES) or not np.isfinite(values).all():
        raise ValueError("The explainer returned invalid feature contributions.")
    if not np.isfinite(baseline) or not np.isclose(baseline + values.sum(), prediction, atol=1e-4, rtol=1e-5):
        raise ValueError("The feature contributions did not reconcile with the prediction.")
    return baseline, values


def plot_contributions(values: np.ndarray) -> plt.Figure:
    """Draw signed contribution values in MPa for the eight model inputs."""
    order = np.argsort(np.abs(values))
    ordered = values[order]
    labels = [LABELS[FEATURES[index]] for index in order]
    colors = ["#18766d" if value >= 0 else "#c65d4e" for value in ordered]
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    fig.patch.set_facecolor("white")
    ax.barh(labels, ordered, color=colors, height=0.68)
    ax.axvline(0, color="#64748b", linewidth=0.8)
    ax.set_xlabel("Contribution to this prediction (MPa)")
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.grid(axis="x", color="#e2e8f0", linewidth=0.7)
    ax.set_axisbelow(True)
    return fig


def mix_controls() -> tuple[dict[str, float], int]:
    """Collect mix ingredients and the age/grade for the demonstration."""
    with st.sidebar:
        st.markdown("### Mix inputs")
        st.caption("Ingredient quantities per cubic metre of concrete.")
        cement = st.slider("Cement · kg/m³", 1.0, 800.0, 300.0, 1.0)
        slag = st.slider("Blast furnace slag · kg/m³", 0.0, 400.0, 100.0, 1.0)
        fly_ash = st.slider("Fly ash · kg/m³", 0.0, 300.0, 60.0, 1.0)
        water = st.slider("Water · kg/m³", 1.0, 300.0, 180.0, 1.0)
        superplasticizer = st.slider("Superplasticizer · kg/m³", 0.0, 50.0, 7.0, 0.5)
        coarse = st.slider("Coarse aggregate · kg/m³", 1.0, 1500.0, 1000.0, 1.0)
        fine = st.slider("Fine aggregate · kg/m³", 1.0, 1300.0, 800.0, 1.0)
        st.markdown("### Test conditions")
        age = st.slider("Age at strength prediction · days", 1, 730, 28, 1)
        grade = st.selectbox("Illustrative grade benchmark", [20, 25, 30, 35, 40], index=2, format_func=lambda value: f"C{value}")
        st.caption("The grade comparison uses a 28-day numerical benchmark.")
    return {
        "cement": cement,
        "slag": slag,
        "fly_ash": fly_ash,
        "water": water,
        "superplasticizer": superplasticizer,
        "coarse_aggregate": coarse,
        "fine_aggregate": fine,
        "age": age,
    }, grade


def main() -> None:
    """Render the application and perform only inference on trained artifacts."""
    st.set_page_config(page_title="Concrete strength screening", page_icon="🧱", layout="wide")
    st.markdown(
        """<style>
        .block-container {max-width: 1180px; padding-top: 4rem;}
        h1, h2, h3 {letter-spacing: -0.025em;}
        .eyebrow {font-size: .76rem; font-weight: 700; letter-spacing: .12em;
                  color: inherit; opacity: .75; text-transform: uppercase; margin-bottom: .4rem;}
        .subtitle {font-size: 1.05rem; color: inherit; opacity: .8; max-width: 780px;}
        [data-testid="stMetricValue"] {font-size: clamp(1.3rem, 2.5vw, 2rem);}
        </style>""",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="eyebrow">Concrete intelligence · Portfolio demonstration</div>', unsafe_allow_html=True)
    st.title("Concrete Mix Strength Predictor & QA/QC Screening Tool")
    st.markdown(
        '<div class="subtitle">Explore how a trained model responds to mix quantities and curing age, '
        'then review the result against an illustrative strength benchmark.</div>',
        unsafe_allow_html=True,
    )
    st.warning(
        "**Educational screening only.** A predicted strength and this screen do not establish "
        "grade compliance, replace laboratory testing, approve a mix design, or provide a safety margin. "
        "Use project specifications, qualified engineering judgment, and appropriate test results."
    )
    inputs, grade = mix_controls()

    try:
        pipeline = load_pipeline(*file_signature(MODEL_PATH))
    except FileNotFoundError:
        st.info("The trained model is not available yet. From the project root, run `python -m src.train`, then refresh this page.")
        st.stop()
    except Exception:
        LOGGER.exception("Could not load the trained concrete pipeline")
        st.error("The model could not be loaded. Check that training completed in this environment and rerun `python -m src.train` if needed.")
        st.stop()

    ranges = None
    try:
        ranges = load_training_ranges(*file_signature(RANGES_PATH))
    except (FileNotFoundError, ValueError, TypeError, KeyError, json.JSONDecodeError, OSError):
        st.warning("Training ranges are unavailable, so the app cannot assess whether inputs fall within observed training values. Rerun `python -m src.train`.")

    outliers = find_outside_ranges(inputs, ranges) if ranges is not None else []
    ratio = inputs["water"] / inputs["cement"]
    binder = inputs["cement"] + inputs["slag"] + inputs["fly_ash"]
    binder_ratio = inputs["water"] / binder
    ratio_flag = ratio < 0.2 or ratio > 1.0

    if outliers:
        st.warning("**Outside the observed training range:** " + "; ".join(outliers) + ". Predictions here are extrapolations and may be unreliable.")
    if ratio_flag:
        st.warning("The water-to-cement ratio is outside the app's illustrative 0.2–1.0 review range. Check the inputs and seek engineering review; this flag is not a code requirement.")

    frame = pd.DataFrame([inputs], columns=FEATURES)
    try:
        prediction = float(np.asarray(pipeline.predict(frame)).reshape(-1)[0])
        if not np.isfinite(prediction):
            raise ValueError("The model returned a non-finite prediction.")
    except Exception:
        LOGGER.exception("Concrete strength prediction failed")
        st.error("The model could not evaluate these inputs. Check the model and training artifacts, then rerun training if needed.")
        st.stop()

    st.markdown("### Prediction and screening")
    metric_a, metric_b = st.columns(2)
    metric_a.metric("Predicted strength", f"{prediction:.1f} MPa", help=f"Model estimate at {inputs['age']:g} days.")
    metric_b.metric("Selected benchmark", f"C{grade}", help=f"The numerical benchmark is {grade} MPa at 28 days for this demonstration; not a compliance criterion.")
    st.caption(f"Prediction age: {inputs['age']:g} days · benchmark: {grade} MPa at 28 days")

    if inputs["age"] != SCREENING_AGE:
        st.info("**No grade screen:** the selected benchmark is treated as a 28-day value, while this prediction is for a different age. Set the prediction age to 28 days for an illustrative comparison.")
    elif ranges is None or outliers or ratio_flag:
        st.info("**No grade screen:** training-range or input review is needed before this illustrative comparison can be shown. The prediction above remains a model estimate, not a test result.")
    else:
        status, message = screening_status(prediction, float(grade))
        display = {"PASS": st.success, "MARGINAL": st.warning, "FAIL": st.error}[status]
        display(f"**{status} — illustrative screen only.** {message}")
    st.caption(
        "Screening rule: PASS ≥ 110% of the selected number; MARGINAL ≥ 90% and < 110%; "
        "FAIL < 90%. The ±10% band is an arbitrary illustration, not a prediction interval, "
        "safety factor, standard tolerance, or acceptance rule. A single prediction does not "
        "establish characteristic strength or a concrete grade."
    )

    st.divider()
    st.markdown("### Mix proportions")
    ratio_a, ratio_b = st.columns(2)
    ratio_a.metric("Water / cement", f"{ratio:.2f}")
    ratio_b.metric("Water / total binder", f"{binder_ratio:.2f}")
    st.caption(f"Total binder: {binder:.0f} kg/m³")
    st.caption("Total binder here is cement + slag + fly ash. Ratios are descriptive; they do not validate workability, durability, or a mix design.")

    st.divider()
    st.markdown("### What moved this prediction?")
    st.write("Compare this prediction with the average prediction for a fixed sample of training mixes. The full pipeline is explained using the eight original inputs, including age.")
    st.caption("Contributions are approximate model attributions, not causal effects or instructions for changing a mix. Ingredient correlations mean substituted combinations may be unrealistic.")
    if st.button("Explain this prediction", type="secondary"):
        try:
            background = load_background(*file_signature(BACKGROUND_PATH))
            with st.spinner("Calculating feature contributions…"):
                baseline, values = explain_prediction(pipeline, background, frame)
            st.caption(f"Training-sample baseline: {baseline:.2f} MPa  ·  contributions sum to {values.sum():+.2f} MPa  ·  prediction: {prediction:.2f} MPa")
            figure = plot_contributions(values)
            st.pyplot(figure)
            plt.close(figure)
        except FileNotFoundError:
            st.info("The training background is unavailable. Run `python -m src.train` to create it, then try again.")
        except ImportError:
            st.info("SHAP is not installed in this environment. Install the project requirements to enable explanations.")
        except Exception:
            LOGGER.exception("Concrete prediction explanation failed")
            st.warning("The explanation could not be calculated for these artifacts. The prediction above is still available; check the app logs and training environment.")

    with st.expander("Model scope and data limits"):
        st.markdown(
            "The model was trained on the [UCI Concrete Compressive Strength dataset]"
            "(https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength). "
            "Its inputs are ingredient mass per cubic metre and specimen age; the output is compressive strength in MPa. "
            "It does not account for local materials, material variability, curing conditions, specimen geometry, "
            "testing procedures, durability, or site quality control. The dataset and model may not represent your project."
        )
        st.write("Individual training ranges are necessary context, not proof that a combination of inputs was represented in training. Grade conventions and specimen types vary; this simplified numerical screen is not a standards assessment.")
        if ranges is not None:
            table = pd.DataFrame(
                [{"Input": LABELS[name], "Training minimum": ranges[name]["min"], "Training maximum": ranges[name]["max"], "Unit": "days" if name == "age" else "kg/m³"} for name in FEATURES]
            )
            st.dataframe(table, hide_index=True, width="stretch")


if __name__ == "__main__":
    main()
