"""
COSMOS (AstroSleep) ML Predictor & 12-Hour Multi-Horizon Forecaster.
Uses src/feature_engineering.py as the single source of truth for feature schemas.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np

from src.feature_engineering import (
    FEATURE_COLUMNS,
    LABEL_MAPPING,
    build_feature_row,
    to_feature_array,
    verify_schema_compatibility,
)

BASE_DIR = Path(__file__).resolve().parent.parent
SCHEMA_PATH = BASE_DIR / "models" / "feature_columns.json"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"
FORECAST_METRICS_PATH = BASE_DIR / "models" / "forecast_metrics.json"
CLF_MODEL_PATH = BASE_DIR / "models" / "lgbm_model.joblib"
FORECAST_MODEL_PATH = BASE_DIR / "models" / "forecast_model.joblib"


def _load_artifacts():
    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(f"Schema file missing: {SCHEMA_PATH}")
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    ok, msg = verify_schema_compatibility(schema)
    if not ok:
        raise RuntimeError(f"Model schema incompatibility: {msg}")

    if not CLF_MODEL_PATH.exists():
        raise FileNotFoundError(f"Classifier model missing: {CLF_MODEL_PATH}")
    clf = joblib.load(CLF_MODEL_PATH)

    forecaster = joblib.load(FORECAST_MODEL_PATH) if FORECAST_MODEL_PATH.exists() else None
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}
    f_metrics = json.loads(FORECAST_METRICS_PATH.read_text(encoding="utf-8")) if FORECAST_METRICS_PATH.exists() else {}
    return schema, clf, forecaster, metrics, f_metrics


SCHEMA, MODEL, FORECAST_MODEL, METRICS, FORECAST_METRICS = _load_artifacts()


def predict_fatigue(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Runs 3-class LightGBM fatigue classification on a validated feature dictionary."""
    row_dict = build_feature_row(payload)
    X_single = to_feature_array([row_dict])
    probs = MODEL.predict(X_single)[0]
    pred_idx = int(np.argmax(probs))

    return {
        "predicted_risk_level": str(LABEL_MAPPING[str(pred_idx)]),
        "confidence": round(float(probs[pred_idx]), 4),
        "probabilities": {
            str(LABEL_MAPPING[str(i)]): round(float(probs[i]), 4)
            for i in range(len(probs))
        },
        "top_drivers": METRICS.get("top_features", {}),
    }


def _risk_category(readiness: float) -> str:
    if readiness < 58.0:
        return "High"
    if readiness < 72.0:
        return "Moderate"
    return "Low"


def predict_12h_trajectory(
    resting_hr: float,
    hrv_rmssd: float,
    prior_sleep_hours: float,
    sleep_debt_hours: float,
    orbital_phase_deg: float,
    scheduled_tasks: List[Dict[str, Any]],
    extra_sleep_loss: float = 0.0,
    shift_delay: int = 0,
    role: str = "Commander",
    mission_day: int = 12,
    cabin_co2_ppm: float = 2200.0,
    resting_hr_baseline: float = 64.0,
    hrv_baseline: float = 48.0,
    orbital_period_min: float = 90.0,
    start_time_utc: Optional[datetime] = None,
    blue_light_boost: bool = False,
    cabin_lux: Optional[float] = None,
    caffeine_mg: float = 0.0,
) -> Tuple[List[float], Dict[str, Any]]:
    """
    Generates a genuine 12-hour readiness forecast using the horizon-aware LightGBM
    regression model (with classifier risk summary) and 90-minute orbital progression.
    """
    now_utc = start_time_utc or datetime.now(timezone.utc)
    effective_sleep = max(0.0, float(prior_sleep_hours) - float(extra_sleep_loss))
    total_debt_72h = max(0.0, float(sleep_debt_hours) + float(extra_sleep_loss))

    task_by_hour: Dict[int, Dict[str, Any]] = {}
    for t in scheduled_tasks:
        hr = int(t.get("hour_offset", -1))
        if 0 <= hr < 12:
            task_by_hour[hr] = t

    has_eva = 1.0 if any("eva" in str(t.get("task_name", t.get("name", ""))).lower() for t in scheduled_tasks) else 0.0

    # Build current-state feature vector for horizon-aware forecasting
    # Orbital phase at t=0
    orb_deg_0 = float(orbital_phase_deg) % 360.0
    orb_phase_0 = "sunlight" if orb_deg_0 < 216.0 else "eclipse"
    circ_0 = (now_utc.hour + float(shift_delay)) % 24.0
    t0_task = task_by_hour.get(0, {})
    t0_workload = str(t0_task.get("workload", "MODERATE")).lower()
    t0_intensity = 0.85 if t0_workload == "high" else (0.55 if t0_workload == "moderate" else 0.25)

    base_raw = {
        "role": role,
        "mission_day": max(1, int(mission_day)),
        "hr_bpm": float(resting_hr),
        "resting_hr_baseline": float(resting_hr_baseline),
        "hrv_rmssd": float(hrv_rmssd),
        "hrv_baseline": float(hrv_baseline),
        "actual_sleep_hrs": effective_sleep,
        "sleep_efficiency": 0.84,
        "deep_sleep_pct": max(6.0, 18.0 - total_debt_72h * 0.4),
        "rem_sleep_pct": max(8.0, 21.0 - total_debt_72h * 0.35),
        "sleep_debt_72h": min(36.0, total_debt_72h),
        "hours_awake": min(36.0, max(0.5, 4.0 + float(shift_delay) + max(0.0, 8.0 - effective_sleep) * 1.8)),
        "circadian_phase_hrs": circ_0,
        "cabin_co2_ppm": float(cabin_co2_ppm),
        "light_exposure_lux": 2500.0 if blue_light_boost else (float(cabin_lux) if cabin_lux is not None else (600.0 if orb_phase_0 == "sunlight" else 180.0)),
        "blue_spectrum_ratio": 0.85 if blue_light_boost else (0.60 if orb_phase_0 == "sunlight" else 0.30),
        "orbital_phase": orb_phase_0,
        "task_intensity": t0_intensity,
        "eva_workload": 0.65 if has_eva else 0.0,
        "caffeine_mg": float(caffeine_mg),
    }
    base_feat = build_feature_row(base_raw)
    X_clf = to_feature_array([base_feat])
    clf_probs = MODEL.predict(X_clf)[0]
    clf_idx = int(np.argmax(clf_probs))

    # Predict 12 hourly horizons in a single batched LightGBM call
    curve: List[float] = []
    hourly_details: List[Dict[str, Any]] = []
    per_h_metrics = FORECAST_METRICS.get("per_horizon_metrics", {})

    clf_readiness = float(clf_probs[0] * 86.0 + clf_probs[1] * 65.0 + clf_probs[2] * 46.0)
    if FORECAST_MODEL is not None:
        base_vec = [base_feat[c] for c in FEATURE_COLUMNS]
        X_batch = np.array([base_vec + [float(h + 1)] for h in range(12)], dtype=np.float64)
        raw_preds = np.clip(0.5 * FORECAST_MODEL.predict(X_batch) + 0.5 * clf_readiness, 5.0, 99.0)
    else:
        raw_preds = np.full(12, float(np.clip(clf_readiness, 5.0, 99.0)), dtype=np.float64)

    for h in range(12):
        horizon_num = h + 1
        ts_h = now_utc + timedelta(hours=h)
        # Orbital progression: 360 deg per orbital_period_min
        orb_deg_h = (orbital_phase_deg + (h * 60.0 / max(1.0, orbital_period_min)) * 360.0) % 360.0
        orb_phase_h = "sunlight" if orb_deg_h < 216.0 else "eclipse"

        pred_r = float(raw_preds[h])

        # Apply known future scheduled task / shift / rest context
        task_h = task_by_hour.get(h)
        sched_workload = str(task_h.get("workload", "LOW")).upper() if task_h else "NONE"
        if task_h and sched_workload == "HIGH":
            pred_r = max(5.0, pred_r - 2.5)

        pred_r = round(pred_r, 1)
        curve.append(pred_r)
        mae_h = per_h_metrics.get(f"h+{horizon_num}", {}).get("mae", FORECAST_METRICS.get("test_mae", 6.3))

        hourly_details.append({
            "timestamp": ts_h.isoformat(),
            "hour_offset": h,
            "hour_label": f"+{h}h",
            "readiness": pred_r,
            "fatigue_risk_category": _risk_category(pred_r),
            "orbital_phase": orb_phase_h,
            "cabin_co2_ppm": round(float(cabin_co2_ppm) + h * 15.0, 1),
            "light_exposure_lux": 600.0 if orb_phase_h == "sunlight" else 180.0,
            "scheduled_workload": sched_workload,
            "uncertainty_mae": round(float(mae_h), 2),
        })

    summary = {
        "predicted_risk_level": str(LABEL_MAPPING[str(clf_idx)]),
        "confidence": round(float(clf_probs[clf_idx]), 4),
        "probabilities": {
            str(LABEL_MAPPING[str(i)]): round(float(clf_probs[i]), 4)
            for i in range(len(clf_probs))
        },
        "model_source": "lightgbm_horizon_forecaster" if FORECAST_MODEL is not None else "lightgbm_classifier_fallback",
        "hourly_details": hourly_details,
        "top_drivers": METRICS.get("top_features", {}),
    }
    return curve, summary
