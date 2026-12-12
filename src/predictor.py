import json
import math
from typing import List, Dict, Any, Tuple
import joblib
import numpy as np

with open("models/feature_columns.json", "r", encoding="utf-8") as f:
    SCHEMA = json.load(f)

with open("models/metrics.json", "r", encoding="utf-8") as f:
    METRICS = json.load(f)

MODEL = joblib.load("models/lgbm_model.joblib")
FEATURES = SCHEMA["features"]
ROLE_MAP = METRICS["role_mapping"]
LABEL_MAP = METRICS["label_mapping"]


def predict_fatigue(payload: dict) -> dict:
    """Runs 3-class LightGBM fatigue classification on a full 19-feature dictionary."""
    row = []
    for feat in FEATURES:
        if feat not in payload:
            raise ValueError(f"Missing required feature: {feat}")
        val = payload[feat]
        if feat == "role" and isinstance(val, str):
            val = ROLE_MAP.get(val, 0)
        row.append(float(val))

    X_single = np.array([row], dtype=np.float64)
    probs = MODEL.predict(X_single)[0]
    pred_idx = int(np.argmax(probs))

    return {
        "predicted_risk_level": str(LABEL_MAP[str(pred_idx)]),
        "confidence": round(float(probs[pred_idx]), 4),
        "probabilities": {
            str(LABEL_MAP[str(i)]): round(float(probs[i]), 4)
            for i in range(len(probs))
        },
        "top_drivers": METRICS.get("top_features", {}),
    }


def predict_12h_trajectory(
    resting_hr: float,
    hrv_rmssd: float,
    prior_sleep_hours: float,
    sleep_debt_hours: float,
    orbital_phase_deg: float,
    scheduled_tasks: List[Dict[str, Any]],
    extra_sleep_loss: float = 0.0,
    shift_delay: int = 0,
) -> Tuple[List[float], Dict[str, Any]]:
    """
    Maps 12 hourly LEO states into the locked 19-feature schema, runs LightGBM
    multiclass inference, and returns (12h_readiness_curve, lgbm_risk_summary).
    """
    total_debt = sleep_debt_hours + extra_sleep_loss
    effective_sleep = max(2.5, prior_sleep_hours - extra_sleep_loss)
    daily_deficit = max(0.0, 8.0 - effective_sleep)
    debt_72h = max(0.0, total_debt * 2.4)
    task_hours = {int(t.get("hour_offset", -1)): t.get("name", "") for t in scheduled_tasks}
    has_eva = 1 if any("eva" in str(t.get("name", "")).lower() for t in scheduled_tasks) else 0

    rows = []
    orbital_ripples = []
    for h in range(12):
        orbital_angle = (orbital_phase_deg + h * 40.0) % 360.0
        in_sunlight = 1 if orbital_angle < 180.0 else 0
        orbital_ripples.append(3.0 * math.sin(math.radians(orbital_angle)))

        # Derive physiological & circadian features aligned with processed_features.csv
        is_alert_night = 1 if ((h + shift_delay) % 24) in (0, 1, 2, 3, 4, 22, 23) else 0
        task_intensity = 0.85 if h in task_hours else (0.55 if in_sunlight else 0.35)
        pre_sleep_lux = 220.0 if in_sunlight else 45.0
        blue_ratio = 0.68 if in_sunlight else 0.32
        circadian_drift = abs(float(shift_delay)) + (0.18 * h) + (0.25 if not in_sunlight else 0.0)
        light_toxicity = round(min(1.0, (pre_sleep_lux / 300.0) * blue_ratio), 3)
        sleep_recovery = round(
            max(0.1, min(1.0, (effective_sleep / 8.0) * (hrv_rmssd / 55.0) - (total_debt * 0.05))),
            3,
        )

        feature_dict = {
            "role": 0.0,
            "mission_day": 12.0,
            "cabin_co2_ppm": 850.0 + (h * 12.0),
            "is_eva_day": float(has_eva),
            "is_alert_night": float(is_alert_night),
            "task_intensity": float(task_intensity),
            "caffeine_mg": 100.0 if h in (1, 5) else 0.0,
            "schedule_shift_hrs": float(abs(shift_delay)),
            "scheduled_sleep_hrs": 8.0,
            "actual_sleep_hrs": float(effective_sleep),
            "deep_sleep_pct": max(8.0, 18.0 - total_debt * 1.1),
            "rem_sleep_pct": max(10.0, 22.0 - total_debt * 0.9),
            "pre_sleep_lux": float(pre_sleep_lux),
            "blue_spectrum_ratio": float(blue_ratio),
            "daily_sleep_deficit": float(daily_deficit),
            "sleep_debt_72h": float(debt_72h + h * 0.25),
            "circadian_drift_hrs": float(circadian_drift),
            "light_toxicity_score": float(light_toxicity),
            "sleep_recovery_index": float(sleep_recovery),
        }
        rows.append([feature_dict[col] for col in FEATURES])

    X_12h = np.array(rows, dtype=np.float64)
    # probs columns match LABEL_MAP: 0 -> High, 1 -> Low, 2 -> Moderate
    probs_12h = MODEL.predict(X_12h)

    # Convert class probabilities into expected readiness score (0-100) + homeostatic/orbital curve
    curve = []
    for h in range(12):
        p_high, p_low, p_mod = probs_12h[h]
        lgbm_expected_score = (p_low * 86.0) + (p_mod * 67.5) + (p_high * 44.0)
        homeostatic_drop = (total_debt * 1.8) + (h * 1.1)
        hrv_adj = (hrv_rmssd - 45.0) * 0.15
        blended = (0.65 * lgbm_expected_score) + (0.35 * (85.0 - homeostatic_drop + hrv_adj)) + orbital_ripples[h]
        curve.append(round(float(max(12.0, min(98.0, blended))), 1))

    # Peak risk summary across the 12-hour window (worst-case hour)
    worst_hour = int(np.argmin(curve))
    worst_probs = probs_12h[worst_hour]
    pred_idx = int(np.argmax(worst_probs))
    summary = {
        "peak_risk_hour": f"+{worst_hour}h",
        "predicted_risk_level": str(LABEL_MAP[str(pred_idx)]),
        "confidence": round(float(worst_probs[pred_idx]), 4),
        "probabilities": {
            str(LABEL_MAP[str(i)]): round(float(worst_probs[i]), 4)
            for i in range(len(worst_probs))
        },
        "top_drivers": METRICS.get("top_features", {}),
    }
    return curve, summary
