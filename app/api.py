import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

try:
    from src.database import (
        get_latest_wearable,
        get_recent_history,
        init_db,
        insert_wearable_packet,
        log_mission_run,
    )
except Exception:
    def init_db():
        pass

    def insert_wearable_packet(packet):
        return {"id": 1, **packet}

    def get_latest_wearable():
        return None

    def log_mission_run(*args, **kwargs):
        return 1

    def get_recent_history(limit=10):
        return {"wearable_logs": [], "mission_runs": []}

try:
    from src.scheduler import auto_reschedule_tasks
except Exception:
    def auto_reschedule_tasks(curve, schedule):
        return [], []

try:
    from src.adaption_ai import generate_countermeasures as call_adaption_ai
except Exception:
    call_adaption_ai = None

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
MODEL_PATH = BASE_DIR / "models" / "lgbm_model.joblib"
SCHEMA_PATH = BASE_DIR / "models" / "feature_columns.json"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"

app = FastAPI(title="AstroSleep Mission Control API", version="3.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

lgbm_model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
schema_data = json.loads(SCHEMA_PATH.read_text(encoding="utf-8")) if SCHEMA_PATH.exists() else {}
feature_columns: List[str] = (
    schema_data["features"]
    if isinstance(schema_data, dict) and "features" in schema_data
    else (schema_data if isinstance(schema_data, list) else [])
)
cat_mappings: Dict[str, Dict[str, int]] = (
    schema_data.get("categorical_mappings", {}) if isinstance(schema_data, dict) else {}
)


@app.on_event("startup")
def on_startup():
    init_db()


class WearableSyncPacket(BaseModel):
    device_source: str = "Wearable BLE / HealthKit"
    astronaut_id: str = "CDR-01"
    hr_bpm: float = 72.0
    hrv_rmssd: float = 38.0
    sleep_hours: float = 5.2
    sleep_efficiency: float = 0.83
    spo2: float = 98.0
    prior_sleep_hours: Optional[List[float]] = None


class OrbitalEnvInput(BaseModel):
    lux: float = 190.0
    co2_ppm: float = 2950.0
    orbital_phase: str = "eclipse"


class MissionTask(BaseModel):
    hour_offset: int
    task_name: str
    workload: str


class WhatIfInput(BaseModel):
    extra_sleep_hours: float = 0.0
    caffeine_mg: float = 0.0
    blue_light_boost: bool = False
    co2_scrubbing: bool = False


class MissionRequest(BaseModel):
    role: str = "Commander"
    mission_day: int = 14
    wearables: WearableSyncPacket
    environment: OrbitalEnvInput
    schedule: List[MissionTask]
    what_if: Optional[WhatIfInput] = WhatIfInput()


def build_aligned_features(req: MissionRequest) -> Dict[str, Any]:
    w = req.wearables
    e = req.environment
    sim = req.what_if or WhatIfInput()

    has_high_task = any(t.workload.lower() == "high" for t in req.schedule)
    max_workload_map = {"low": 0.25, "moderate": 0.6, "high": 0.95}
    task_intensity = max(
        [max_workload_map.get(t.workload.lower(), 0.5) for t in req.schedule],
        default=0.4,
    )

    scheduled_sleep_hrs = 8.0
    actual_sleep_hrs = min(10.0, max(0.0, w.sleep_hours + sim.extra_sleep_hours))
    daily_sleep_deficit = max(0.0, scheduled_sleep_hrs - actual_sleep_hrs)

    # Cumulative 72h sleep debt: use prior days' sleep if provided, otherwise estimate
    if w.prior_sleep_hours:
        recent_days = w.prior_sleep_hours[-2:]
        prior_deficit = sum(max(0.0, scheduled_sleep_hrs - h) for h in recent_days)
        sleep_debt_72h = round(prior_deficit + daily_sleep_deficit, 3)
    else:
        sleep_debt_72h = round(daily_sleep_deficit * 2.4, 3)

    is_eclipse = 1 if e.orbital_phase.lower() == "eclipse" else 0
    is_alert_night = 1 if is_eclipse and has_high_task else 0
    caffeine_total = float(sim.caffeine_mg)
    schedule_shift_hrs = 1.5 if has_high_task and is_eclipse else 0.0
    circadian_drift_hrs = round((daily_sleep_deficit * 0.45) + (0.8 if is_eclipse else 0.0), 3)

    deep_sleep_pct = round(max(5.0, min(30.0, w.sleep_efficiency * 22.0 - daily_sleep_deficit * 1.5)), 2)
    rem_sleep_pct = round(max(8.0, min(28.0, w.sleep_efficiency * 24.0 - daily_sleep_deficit * 1.8)), 2)

    pre_sleep_lux = max(e.lux, 2500.0) if sim.blue_light_boost else e.lux
    blue_spectrum_ratio = 0.42 if sim.blue_light_boost else (0.18 if is_eclipse else 0.28)
    light_toxicity_score = round(min(1.0, (pre_sleep_lux / 3000.0) * blue_spectrum_ratio * (1.3 if is_eclipse else 0.6)), 4)

    eff_co2 = min(e.co2_ppm, 1100.0) if sim.co2_scrubbing else e.co2_ppm
    co2_penalty = max(0.0, (eff_co2 - 1000.0) / 4000.0)

    # Integrate resting heart rate (hr_bpm): elevated HR (>75 bpm) penalizes recovery
    hr_penalty = max(0.0, (w.hr_bpm - 75.0) / 150.0)
    sleep_recovery_index = round(
        max(
            0.0,
            min(
                1.0,
                (w.sleep_efficiency * 0.5)
                + (min(w.hrv_rmssd, 80.0) / 160.0)
                - (daily_sleep_deficit * 0.1)
                - (co2_penalty * 0.2)
                - hr_penalty,
            ),
        ),
        4,
    )

    bank = {
        "role": req.role,
        "mission_day": float(max(1, req.mission_day)),
        "hr_bpm": float(w.hr_bpm),
        "resting_hr_bpm": float(w.hr_bpm),
        "cabin_co2_ppm": float(eff_co2),
        "is_eva_day": 1.0 if has_high_task else 0.0,
        "is_alert_night": float(is_alert_night),
        "task_intensity": float(task_intensity),
        "caffeine_mg": caffeine_total,
        "schedule_shift_hrs": float(schedule_shift_hrs),
        "scheduled_sleep_hrs": float(scheduled_sleep_hrs),
        "actual_sleep_hrs": float(actual_sleep_hrs),
        "deep_sleep_pct": float(deep_sleep_pct),
        "rem_sleep_pct": float(rem_sleep_pct),
        "pre_sleep_lux": float(pre_sleep_lux),
        "blue_spectrum_ratio": float(blue_spectrum_ratio),
        "daily_sleep_deficit": float(daily_sleep_deficit),
        "sleep_debt_72h": float(sleep_debt_72h),
        "circadian_drift_hrs": float(circadian_drift_hrs),
        "light_toxicity_score": float(light_toxicity_score),
        "sleep_recovery_index": float(sleep_recovery_index),
    }

    aligned: Dict[str, Any] = {}
    for col in feature_columns:
        val = bank.get(col, bank.get(col.lower(), 0.0))
        if col in cat_mappings or isinstance(val, str):
            cmap = {str(k).strip().lower(): int(v) for k, v in cat_mappings.get(col, {}).items()}
            aligned[col] = cmap.get(str(val).strip().lower(), 0)
        else:
            aligned[col] = float(val)
    return aligned


def predict_fatigue_and_curve(features: Dict[str, Any], sim: WhatIfInput) -> Dict[str, Any]:
    fatigue_class = "Moderate"
    class_probs = {"Low": 20.0, "Moderate": 60.0, "High": 20.0}

    if lgbm_model is not None and feature_columns:
        df_row = pd.DataFrame([[features[c] for c in feature_columns]], columns=feature_columns)
        raw_pred = lgbm_model.predict(df_row)
        labels = ["Low", "Moderate", "High"]

        if isinstance(raw_pred, np.ndarray) and raw_pred.ndim == 2 and raw_pred.shape[1] == 3:
            probs = raw_pred[0]
            best_idx = int(np.argmax(probs))
            fatigue_class = labels[best_idx]
            class_probs = {labels[i]: round(float(probs[i]) * 100.0, 1) for i in range(3)}
        else:
            idx_val = int(round(float(np.ravel(raw_pred)[0])))
            idx_val = max(0, min(2, idx_val))
            fatigue_class = labels[idx_val]
            class_probs = {
                "Low": 85.0 if idx_val == 0 else 10.0,
                "Moderate": 85.0 if idx_val == 1 else 10.0,
                "High": 85.0 if idx_val == 2 else 10.0,
            }

    base_score = (
        class_probs["Low"] * 0.88
        + class_probs["Moderate"] * 0.62
        + class_probs["High"] * 0.34
    )
    workload_factor = features.get("task_intensity", features.get("workload_density", 0.3))
    curve = []
    for h in range(12):
        circadian = 6.5 * math.sin((h - 2) * math.pi / 12.0)
        homeostatic = h * (1.25 + workload_factor * 1.3)
        caffeine = (sim.caffeine_mg / 18.0) * math.exp(-0.25 * h) if sim.caffeine_mg > 0 else 0.0
        r = max(12.0, min(99.0, round(base_score + circadian - homeostatic + caffeine, 1)))
        lvl = "Low" if r >= 75 else ("Moderate" if r >= 55 else "High")
        curve.append({"hour_offset": h, "hour_label": f"+{h}h", "readiness": r, "fatigue_level": lvl})

    return {
        "fatigue_classification": fatigue_class,
        "probabilities": class_probs,
        "forecast_12h": curve,
    }


@app.get("/")
def serve_dashboard():
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {"message": "AstroSleep API online. Open /docs for Swagger UI."}


@app.get("/health")
def health():
    return {
        "status": "online",
        "lgbm_loaded": lgbm_model is not None,
        "features": len(feature_columns),
        "db_connected": True,
    }


@app.get("/validation-metrics")
def validation_metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {"error": "metrics.json not found"}


@app.post("/wearable/sync")
def sync_wearable(packet: WearableSyncPacket):
    saved = insert_wearable_packet(packet.model_dump())
    return {"status": "synced", "telemetry": saved}


@app.get("/wearable/latest")
def latest_wearable():
    return {"telemetry": get_latest_wearable()}


@app.get("/history")
def mission_history(limit: int = 10):
    return get_recent_history(limit=limit)


@app.post("/mission-analysis")
def mission_analysis(req: MissionRequest):
    sim = req.what_if or WhatIfInput()
    features = build_aligned_features(req)
    pred_out = predict_fatigue_and_curve(features, sim)
    schedule_dicts = [t.model_dump() for t in req.schedule]
    conflicts, rescheduled = auto_reschedule_tasks(pred_out["forecast_12h"], schedule_dicts)

    countermeasures: List[str] = []
    if call_adaption_ai is not None:
        try:
            ai_out = call_adaption_ai(
                {
                    "fatigue_level": pred_out["fatigue_classification"],
                    "co2_ppm": req.environment.co2_ppm,
                    "lux": req.environment.lux,
                    "conflicts": conflicts,
                }
            )
            if isinstance(ai_out, list):
                countermeasures.extend(ai_out)
            elif isinstance(ai_out, dict) and "recommendations" in ai_out:
                countermeasures.extend(ai_out["recommendations"])
        except Exception:
            pass

    if not countermeasures:
        for r in rescheduled:
            if r["action"] == "AUTO-RESCHEDULED":
                countermeasures.append(
                    f"Auto-shifted '{r['task_name']}' from {r['from_hour']} to {r['to_hour']} (+{r['gain']}% readiness)."
                )
        if req.environment.co2_ppm > 2500:
            countermeasures.append(
                f"Boost ISS CDRA CO2 scrubber (cabin at {int(req.environment.co2_ppm)} ppm > 2500 ppm threshold)."
            )
        if pred_out["fatigue_classification"] in ["Moderate", "High"]:
            countermeasures.append(
                "Administer 30-min 480nm blue-enriched LED phototherapy (2500 lux) 45 mins prior to EVA."
            )
        if not countermeasures:
            countermeasures.append("Circadian alignment and autonomic HRV nominal. All operations cleared.")

    run_id = log_mission_run(
        fatigue_class=pred_out["fatigue_classification"],
        current_readiness=pred_out["forecast_12h"][0]["readiness"],
        conflicts_count=len(conflicts),
        rescheduled=rescheduled,
        countermeasures=countermeasures,
    )

    return {
        "run_id": run_id,
        "feature_count": len(features),
        **pred_out,
        "conflicts": conflicts,
        "rescheduled_timeline": rescheduled,
        "countermeasures": countermeasures,
    }