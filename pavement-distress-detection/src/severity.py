"""Rule-based civil engineering pavement distress severity & maintenance triage."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from src.config import CLASS_CODES, CLASS_DISPLAY_NAMES, CLASS_NAMES

# Engineering risk parameters per distress type.
# Higher weights reflect safety hazards (D40 potholes) and structural base fatigue
# (D20 alligator cracking) relative to linear surface cracks (D00, D10).
DISTRESS_WEIGHTS: dict[int, dict[str, Any]] = {
    0: {
        "code": "D00",
        "name": "longitudinal_crack",
        "display_name": CLASS_DISPLAY_NAMES[0],
        "base_weight": 2.0,
        "area_multiplier": 15.0,
        "treatment": "Routine crack sealing & wheel-path monitoring",
    },
    1: {
        "code": "D10",
        "name": "transverse_crack",
        "display_name": CLASS_DISPLAY_NAMES[1],
        "base_weight": 2.5,
        "area_multiplier": 15.0,
        "treatment": "Routing and hot-pour crack sealing before freeze/rain ingress",
    },
    2: {
        "code": "D20",
        "name": "alligator_crack",
        "display_name": CLASS_DISPLAY_NAMES[2],
        "base_weight": 6.5,
        "area_multiplier": 40.0,
        "treatment": "Base-layer evaluation & partial/full-depth structural patching",
    },
    3: {
        "code": "D40",
        "name": "pothole",
        "display_name": CLASS_DISPLAY_NAMES[3],
        "base_weight": 10.0,
        "area_multiplier": 35.0,
        "treatment": "Immediate safety make-safe & hot-mix pothole patching",
    },
}

PRIORITY_TIERS: tuple[tuple[str, float, str], ...] = (
    ("Critical", 65.0, "Dispatch urgent patching crew (safety / severe structural hazard)"),
    ("High", 40.0, "Schedule structural rehabilitation / base-layer patching"),
    ("Moderate", 15.0, "Plan preventive crack sealing in routine maintenance cycle"),
    ("Low", 0.0001, "Log for routine corridor monitoring"),
    ("None", 0.0, "No distress detected above threshold; continue routine patrol"),
)

DEFAULT_MIN_CONFIDENCE = 0.25
SATURATION_SCALE = 28.0
MAX_BOX_AREA_FOR_SCORING = 0.25
CRITICAL_POTHOLE_MIN_AREA = 0.015


@dataclass(frozen=True)
class DetectionRecord:
    """Normalized single bounding-box detection for pavement triage."""

    class_id: int
    confidence: float
    width: float
    height: float
    cx: float = 0.5
    cy: float = 0.5

    def __post_init__(self) -> None:
        if self.class_id not in DISTRESS_WEIGHTS:
            raise ValueError(f"Unsupported class_id={self.class_id}; expected one of {sorted(DISTRESS_WEIGHTS)}.")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"Confidence must be in [0, 1], got {self.confidence}.")
        if not (0.0 < self.width <= 1.0 and 0.0 < self.height <= 1.0):
            raise ValueError(f"Normalized width/height must be in (0, 1], got ({self.width}, {self.height}).")

    @property
    def area_ratio(self) -> float:
        """Fraction of image frame occupied by this bounding box."""
        return float(self.width * self.height)


@dataclass(frozen=True)
class FrameSeverityAssessment:
    """Pavement maintenance priority assessment for a single road image."""

    severity_index: float
    raw_score: float
    priority_tier: str
    recommended_action: str
    trigger_reason: str
    total_detections: int
    counts_by_code: dict[str, int]
    area_share_by_code: dict[str, float]
    dominant_distress: str


def normalize_detections(detections: Iterable[DetectionRecord | dict[str, Any]]) -> list[DetectionRecord]:
    """Convert mapping or DetectionRecord inputs into validated DetectionRecord objects."""
    records: list[DetectionRecord] = []
    for item in detections:
        if isinstance(item, DetectionRecord):
            records.append(item)
            continue
        if not isinstance(item, dict):
            raise TypeError(f"Expected DetectionRecord or dict, got {type(item).__name__}.")
        if "class_id" in item:
            class_id = int(item["class_id"])
        elif "class_name" in item and item["class_name"] in CLASS_NAMES:
            class_id = CLASS_NAMES.index(item["class_name"])
        else:
            raise ValueError("Detection mapping must include 'class_id' or valid 'class_name'.")
        records.append(
            DetectionRecord(
                class_id=class_id,
                confidence=float(item.get("confidence", 1.0)),
                width=float(item["width"]),
                height=float(item["height"]),
                cx=float(item.get("cx", 0.5)),
                cy=float(item.get("cy", 0.5)),
            )
        )
    return records


def _score_single_detection(det: DetectionRecord) -> float:
    spec = DISTRESS_WEIGHTS[det.class_id]
    capped_area = min(det.area_ratio, MAX_BOX_AREA_FOR_SCORING)
    area_factor = 1.0 + float(spec["area_multiplier"]) * capped_area
    confidence_factor = 0.6 + 0.4 * det.confidence
    return float(spec["base_weight"]) * area_factor * confidence_factor


def score_frame(
    detections: Iterable[DetectionRecord | dict[str, Any]],
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> FrameSeverityAssessment:
    """Compute weighted distress severity index (0-100) and maintenance tier for one frame.

    Note: This is an image-based screening triage index, not a field-measured ASTM D6433
    Pavement Condition Index (which requires physical distress length/area and depth in mm).
    """
    if not (0.0 <= min_confidence <= 1.0):
        raise ValueError(f"min_confidence must be in [0, 1], got {min_confidence}.")

    records = [d for d in normalize_detections(detections) if d.confidence >= min_confidence]
    counts_by_code = {code: 0 for code in CLASS_CODES.values()}
    area_share_by_code = {code: 0.0 for code in CLASS_CODES.values()}
    score_by_code = {code: 0.0 for code in CLASS_CODES.values()}

    if not records:
        return FrameSeverityAssessment(
            severity_index=0.0,
            raw_score=0.0,
            priority_tier="None",
            recommended_action=PRIORITY_TIERS[-1][2],
            trigger_reason="No detections >= confidence threshold",
            total_detections=0,
            counts_by_code=counts_by_code,
            area_share_by_code=area_share_by_code,
            dominant_distress="None",
        )

    raw_score = 0.0
    max_pothole_area = 0.0
    for det in records:
        code = CLASS_CODES[det.class_id]
        contrib = _score_single_detection(det)
        raw_score += contrib
        counts_by_code[code] += 1
        area_share_by_code[code] += det.area_ratio
        score_by_code[code] += contrib
        if code == "D40":
            max_pothole_area = max(max_pothole_area, det.area_ratio)

    severity_index = round(100.0 * (1.0 - math.exp(-raw_score / SATURATION_SCALE)), 1)
    area_share_by_code = {code: round(val, 4) for code, val in area_share_by_code.items()}

    dominant_code = max(score_by_code, key=lambda c: score_by_code[c])
    dominant_id = next(idx for idx, code in CLASS_CODES.items() if code == dominant_code)
    dominant_distress = CLASS_DISPLAY_NAMES[dominant_id]

    pothole_count = counts_by_code["D40"]
    alligator_count = counts_by_code["D20"]

    # Safety-critical pothole and structural-fatigue escalation rules.
    if pothole_count >= 2 or (pothole_count >= 1 and max_pothole_area >= CRITICAL_POTHOLE_MIN_AREA):
        priority_tier = "Critical"
        recommended_action = DISTRESS_WEIGHTS[3]["treatment"]
        trigger_reason = (
            f"Safety hazard override: {pothole_count} D40 pothole(s) "
            f"(max bbox area {max_pothole_area:.1%} of frame)"
        )
    elif severity_index >= 65.0:
        priority_tier = "Critical"
        recommended_action = DISTRESS_WEIGHTS[dominant_id]["treatment"]
        trigger_reason = f"Composite severity index {severity_index:.1f} >= 65.0"
    elif alligator_count >= 1 or severity_index >= 40.0:
        priority_tier = "High"
        recommended_action = (
            DISTRESS_WEIGHTS[2]["treatment"]
            if alligator_count >= 1
            else DISTRESS_WEIGHTS[dominant_id]["treatment"]
        )
        trigger_reason = (
            f"Structural fatigue override: {alligator_count} D20 alligator crack region(s)"
            if alligator_count >= 1 and severity_index < 40.0
            else f"Composite severity index {severity_index:.1f} >= 40.0"
        )
    elif severity_index >= 15.0:
        priority_tier = "Moderate"
        recommended_action = DISTRESS_WEIGHTS[dominant_id]["treatment"]
        trigger_reason = f"Composite severity index {severity_index:.1f} >= 15.0"
    else:
        priority_tier = "Low"
        recommended_action = DISTRESS_WEIGHTS[dominant_id]["treatment"]
        trigger_reason = f"Minor surface distress (index {severity_index:.1f} < 15.0)"

    return FrameSeverityAssessment(
        severity_index=severity_index,
        raw_score=round(raw_score, 3),
        priority_tier=priority_tier,
        recommended_action=recommended_action,
        trigger_reason=trigger_reason,
        total_detections=len(records),
        counts_by_code=counts_by_code,
        area_share_by_code=area_share_by_code,
        dominant_distress=dominant_distress,
    )


def score_road_segment(
    frame_assessments: Sequence[FrameSeverityAssessment],
    segment_id: str = "Segment-01",
) -> dict[str, Any]:
    """Aggregate multiple road-frame assessments into a corridor maintenance summary."""
    if not frame_assessments:
        return {
            "segment_id": segment_id,
            "frames_inspected": 0,
            "distressed_frames": 0,
            "mean_severity_index": 0.0,
            "p90_severity_index": 0.0,
            "max_severity_index": 0.0,
            "segment_priority_tier": "None",
            "total_counts_by_code": {code: 0 for code in CLASS_CODES.values()},
        }

    indices = sorted(a.severity_index for a in frame_assessments)
    n = len(indices)
    p90_pos = min(n - 1, math.ceil(0.9 * n) - 1)
    mean_idx = round(sum(indices) / n, 1)
    p90_idx = round(indices[p90_pos], 1)
    max_idx = round(indices[-1], 1)

    total_counts = {code: 0 for code in CLASS_CODES.values()}
    for assessment in frame_assessments:
        for code, count in assessment.counts_by_code.items():
            total_counts[code] += count

    tier_rank = {"None": 0, "Low": 1, "Moderate": 2, "High": 3, "Critical": 4}
    worst_tier = max(frame_assessments, key=lambda a: tier_rank[a.priority_tier]).priority_tier
    if worst_tier == "Critical" or p90_idx >= 65.0:
        segment_tier = "Critical"
    elif worst_tier == "High" or p90_idx >= 40.0:
        segment_tier = "High"
    elif mean_idx >= 15.0 or worst_tier == "Moderate":
        segment_tier = "Moderate"
    elif worst_tier == "Low":
        segment_tier = "Low"
    else:
        segment_tier = "None"

    return {
        "segment_id": segment_id,
        "frames_inspected": n,
        "distressed_frames": sum(1 for a in frame_assessments if a.total_detections > 0),
        "mean_severity_index": mean_idx,
        "p90_severity_index": p90_idx,
        "max_severity_index": max_idx,
        "segment_priority_tier": segment_tier,
        "total_counts_by_code": total_counts,
    }
