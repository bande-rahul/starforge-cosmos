"""
Centralized Feature Engineering Module (Single Source of Truth)
Used identically by dataset generation, model training, and FastAPI inference.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

SCHEMA_VERSION = "2.0.0"

ROLE_MAPPING: Dict[str, int] = {
    "Commander": 0,
    "Flight Engineer": 1,
    "Mission Specialist": 2,
    "Pilot": 3,
}

ORBITAL_PHASE_MAPPING: Dict[str, int] = {
    "eclipse": 0,
    "sunlight": 1,
}

LABEL_MAPPING: Dict[str, str] = {
    "0": "Low",
    "1": "Moderate",
    "2": "High",
}

# Ordered list of model input features (22 features)
FEATURE_COLUMNS: List[str] = [
    "role",
    "mission_day",
    "hr_bpm",
    "hr_delta_from_baseline",
    "hrv_rmssd",
    "hrv_delta_from_baseline",
    "actual_sleep_hrs",
    "sleep_efficiency",
    "deep_sleep_pct",
    "rem_sleep_pct",
    "daily_sleep_deficit",
    "sleep_debt_72h",
    "hours_awake",
    "circadian_phase_hrs",
    "circadian_dip",
    "cabin_co2_ppm",
    "light_exposure_lux",
    "blue_spectrum_ratio",
    "orbital_phase",
    "task_intensity",
    "eva_workload",
    "caffeine_mg",
    "light_toxicity_score",
    "sleep_recovery_index",
]

FEATURE_SPECS: Dict[str, Dict[str, Any]] = {
    "role": {"dtype": "int", "min": 0, "max": 3, "unit": "category", "desc": "Astronaut crew role"},
    "mission_day": {"dtype": "int", "min": 1, "max": 365, "unit": "days", "desc": "Positive mission day"},
    "hr_bpm": {"dtype": "float", "min": 35.0, "max": 200.0, "unit": "bpm", "desc": "Current heart rate"},
    "hr_delta_from_baseline": {"dtype": "float", "min": -40.0, "max": 120.0, "unit": "bpm", "desc": "HR minus personal resting baseline"},
    "hrv_rmssd": {"dtype": "float", "min": 5.0, "max": 180.0, "unit": "ms", "desc": "Heart rate variability RMSSD"},
    "hrv_delta_from_baseline": {"dtype": "float", "min": -100.0, "max": 100.0, "unit": "ms", "desc": "HRV minus personal baseline"},
    "actual_sleep_hrs": {"dtype": "float", "min": 0.0, "max": 16.0, "unit": "hours", "desc": "Last sleep episode duration"},
    "sleep_efficiency": {"dtype": "float", "min": 0.1, "max": 1.0, "unit": "ratio", "desc": "Sleep efficiency (0-1)"},
    "deep_sleep_pct": {"dtype": "float", "min": 0.0, "max": 60.0, "unit": "%", "desc": "Deep sleep percentage"},
    "rem_sleep_pct": {"dtype": "float", "min": 0.0, "max": 60.0, "unit": "%", "desc": "REM sleep percentage"},
    "daily_sleep_deficit": {"dtype": "float", "min": 0.0, "max": 12.0, "unit": "hours", "desc": "Max(0, requirement - actual_sleep)"},
    "sleep_debt_72h": {"dtype": "float", "min": 0.0, "max": 36.0, "unit": "hours", "desc": "Cumulative 72h sleep debt"},
    "hours_awake": {"dtype": "float", "min": 0.0, "max": 48.0, "unit": "hours", "desc": "Continuous hours awake"},
    "circadian_phase_hrs": {"dtype": "float", "min": 0.0, "max": 24.0, "unit": "hours", "desc": "Biological circadian clock hour (0-24)"},
    "circadian_dip": {"dtype": "float", "min": -1.0, "max": 1.0, "unit": "index", "desc": "cos((phase - 4) * 2pi / 24); +1 at 04:00 trough"},
    "cabin_co2_ppm": {"dtype": "float", "min": 300.0, "max": 8000.0, "unit": "ppm", "desc": "Cabin CO2 concentration"},
    "light_exposure_lux": {"dtype": "float", "min": 0.0, "max": 20000.0, "unit": "lux", "desc": "Cabin/ambient illuminance"},
    "blue_spectrum_ratio": {"dtype": "float", "min": 0.0, "max": 1.0, "unit": "ratio", "desc": "Melanopic blue light fraction (0-1)"},
    "orbital_phase": {"dtype": "int", "min": 0, "max": 1, "unit": "binary", "desc": "0=eclipse, 1=sunlight"},
    "task_intensity": {"dtype": "float", "min": 0.0, "max": 1.0, "unit": "ratio", "desc": "Normalized scheduled task intensity (0-1)"},
    "eva_workload": {"dtype": "float", "min": 0.0, "max": 1.0, "unit": "ratio", "desc": "EVA physical/cognitive workload (0-1)"},
    "caffeine_mg": {"dtype": "float", "min": 0.0, "max": 1000.0, "unit": "mg", "desc": "Recent caffeine intake"},
    "light_toxicity_score": {"dtype": "float", "min": 0.0, "max": 1.0, "unit": "index", "desc": "Normalized melanopic light load"},
    "sleep_recovery_index": {"dtype": "float", "min": 0.0, "max": 1.5, "unit": "index", "desc": "Composite sleep & autonomic recovery"},
}


def encode_role(role: Union[str, int, float]) -> int:
    if isinstance(role, (int, float)) and not isinstance(role, bool):
        val = int(role)
        if 0 <= val <= 3:
            return val
        raise ValueError(f"Role index out of range [0, 3]: {role}")
    norm = {k.lower(): v for k, v in ROLE_MAPPING.items()}
    key = str(role).strip().lower()
    if key in norm:
        return norm[key]
    raise ValueError(f"Unknown astronaut role: {role!r}. Expected one of {list(ROLE_MAPPING.keys())}")


def encode_orbital_phase(phase: Union[str, int, float]) -> int:
    if isinstance(phase, (int, float)) and not isinstance(phase, bool):
        val = int(phase)
        if val in (0, 1):
            return val
        raise ValueError(f"Orbital phase must be 0 or 1, got {phase}")
    key = str(phase).strip().lower()
    if key in ORBITAL_PHASE_MAPPING:
        return ORBITAL_PHASE_MAPPING[key]
    raise ValueError(f"Unknown orbital_phase: {phase!r}. Expected 'eclipse' or 'sunlight'.")


def compute_circadian_dip(circadian_phase_hrs: float) -> float:
    """Returns +1.0 at 04:00 circadian trough, -1.0 at 16:00 peak."""
    return float(math.cos((circadian_phase_hrs - 4.0) * 2.0 * math.pi / 24.0))


def compute_light_toxicity(light_exposure_lux: float, blue_spectrum_ratio: float) -> float:
    """Normalized melanopic light toxicity index in [0.0, 1.0]."""
    lux_norm = min(1.0, max(0.0, float(light_exposure_lux)) / 1000.0)
    blue_norm = min(1.0, max(0.0, float(blue_spectrum_ratio)))
    return round(lux_norm * blue_norm, 4)


def compute_sleep_recovery_index(
    actual_sleep_hrs: float,
    sleep_efficiency: float,
    hrv_rmssd: float,
    sleep_debt_72h: float,
    hrv_baseline: float = 48.0,
) -> float:
    """Composite recovery index in [0.0, 1.5] using only observable physiological inputs."""
    sleep_term = (max(0.0, actual_sleep_hrs) / 8.0) * max(0.1, min(1.0, sleep_efficiency))
    hrv_term = max(0.2, hrv_rmssd / max(20.0, hrv_baseline))
    debt_penalty = min(0.6, max(0.0, sleep_debt_72h) * 0.025)
    raw = (sleep_term * 0.65 + hrv_term * 0.35) - debt_penalty
    return round(max(0.0, min(1.5, raw)), 4)


def build_feature_row(raw: Dict[str, Any], sleep_requirement_hrs: float = 8.0) -> Dict[str, float]:
    """
    Canonical feature builder for a single observation.
    Raises ValueError if any required raw input is missing or invalid.
    """
    required = [
        "role",
        "mission_day",
        "hr_bpm",
        "hrv_rmssd",
        "actual_sleep_hrs",
        "sleep_efficiency",
        "deep_sleep_pct",
        "rem_sleep_pct",
        "sleep_debt_72h",
        "hours_awake",
        "circadian_phase_hrs",
        "cabin_co2_ppm",
        "light_exposure_lux",
        "blue_spectrum_ratio",
        "orbital_phase",
        "task_intensity",
        "eva_workload",
        "caffeine_mg",
    ]
    missing = [k for k in required if k not in raw or raw[k] is None]
    if missing:
        raise ValueError(f"Missing required features: {missing}")

    hr_bpm = float(raw["hr_bpm"])
    hr_baseline = float(raw.get("resting_hr_baseline", 64.0))
    hrv_rmssd = float(raw["hrv_rmssd"])
    hrv_baseline = float(raw.get("hrv_baseline", 48.0))
    actual_sleep = float(raw["actual_sleep_hrs"])
    sleep_eff = float(raw["sleep_efficiency"])
    sleep_debt_72h = float(raw["sleep_debt_72h"])
    circ_phase = float(raw["circadian_phase_hrs"]) % 24.0
    lux = float(raw["light_exposure_lux"])
    blue = float(raw["blue_spectrum_ratio"])

    row: Dict[str, float] = {
        "role": float(encode_role(raw["role"])),
        "mission_day": float(int(raw["mission_day"])),
        "hr_bpm": hr_bpm,
        "hr_delta_from_baseline": round(hr_bpm - hr_baseline, 3),
        "hrv_rmssd": hrv_rmssd,
        "hrv_delta_from_baseline": round(hrv_rmssd - hrv_baseline, 3),
        "actual_sleep_hrs": actual_sleep,
        "sleep_efficiency": sleep_eff,
        "deep_sleep_pct": float(raw["deep_sleep_pct"]),
        "rem_sleep_pct": float(raw["rem_sleep_pct"]),
        "daily_sleep_deficit": round(max(0.0, sleep_requirement_hrs - actual_sleep), 3),
        "sleep_debt_72h": sleep_debt_72h,
        "hours_awake": float(raw["hours_awake"]),
        "circadian_phase_hrs": circ_phase,
        "circadian_dip": round(compute_circadian_dip(circ_phase), 4),
        "cabin_co2_ppm": float(raw["cabin_co2_ppm"]),
        "light_exposure_lux": lux,
        "blue_spectrum_ratio": blue,
        "orbital_phase": float(encode_orbital_phase(raw["orbital_phase"])),
        "task_intensity": float(raw["task_intensity"]),
        "eva_workload": float(raw["eva_workload"]),
        "caffeine_mg": float(raw["caffeine_mg"]),
        "light_toxicity_score": compute_light_toxicity(lux, blue),
        "sleep_recovery_index": compute_sleep_recovery_index(
            actual_sleep, sleep_eff, hrv_rmssd, sleep_debt_72h, hrv_baseline
        ),
    }

    validate_feature_dict(row)
    return row


def validate_feature_dict(row: Dict[str, float]) -> None:
    """Validates all 24 features for NaN/Inf and physical bounds."""
    for col in FEATURE_COLUMNS:
        if col not in row:
            raise ValueError(f"Missing feature {col} in feature vector")
        val = float(row[col])
        if math.isnan(val) or math.isinf(val):
            raise ValueError(f"Invalid NaN/Inf value for feature {col}: {val}")
        spec = FEATURE_SPECS[col]
        if val < spec["min"] or val > spec["max"]:
            raise ValueError(
                f"Feature {col}={val} out of valid range [{spec['min']}, {spec['max']}] ({spec['unit']})"
            )


def to_feature_array(rows: List[Dict[str, float]]) -> np.ndarray:
    """Converts validated feature dicts into a 2D numpy array in exact FEATURE_COLUMNS order."""
    return np.array([[float(r[col]) for col in FEATURE_COLUMNS] for r in rows], dtype=np.float64)


def get_schema_metadata() -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "features": FEATURE_COLUMNS,
        "target": "fatigue_risk_level",
        "categorical_mappings": {
            "role": ROLE_MAPPING,
            "orbital_phase": ORBITAL_PHASE_MAPPING,
        },
        "label_mapping": LABEL_MAPPING,
        "feature_specs": FEATURE_SPECS,
    }


def verify_schema_compatibility(schema_dict: Dict[str, Any]) -> Tuple[bool, str]:
    if not isinstance(schema_dict, dict):
        return False, "Schema is not a JSON object"
    if schema_dict.get("schema_version") != SCHEMA_VERSION:
        return False, f"Schema version mismatch: expected {SCHEMA_VERSION}, got {schema_dict.get('schema_version')}"
    if schema_dict.get("features") != FEATURE_COLUMNS:
        return False, "Feature columns list does not match src/feature_engineering.py"
    return True, "OK"
