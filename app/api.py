import os
import json
import math
from typing import List, Dict, Any
import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.adaption_ai import generate_countermeasures

app = FastAPI(
    title="COSMOS Orbital Alertness & Countermeasure API",
    description="12-hour LEO cognitive readiness forecasting and Adaption Labs flight-surgeon copilot",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = os.path.join("models", "lgbm_model.joblib")
COLS_PATH = os.path.join("models", "feature_columns.json")


class ScheduledTask(BaseModel):
    name: str = Field(..., example="EVA Spacewalk - Solar Array")
    hour_offset: int = Field(..., ge=0, le=11, example=4)


class ForecastRequest(BaseModel):
    astronaut_id: str = Field(default="AST-01")
    resting_hr: float = Field(default=62.0)
    hrv_rmssd: float = Field(default=48.0)
    prior_sleep_hours: float = Field(default=6.5)
    sleep_debt_hours: float = Field(default=1.5)
    orbital_phase_deg: float = Field(default=0.0)
    scheduled_tasks: List[ScheduledTask] = Field(default_factory=list)


class SimulateRequest(ForecastRequest):
    extra_sleep_loss_hours: float = Field(default=2.0, ge=0.0, le=8.0)
    shift_delay_hours: int = Field(default=0, ge=-6, le=6)


def _predict_12h_trajectory(
    req: ForecastRequest, extra_sleep_loss: float = 0.0, shift_delay: int = 0
) -> List[float]:
    """Uses trained LightGBM model if exported in models/, otherwise Borbely + 90-min orbital baseline."""
    total_debt = req.sleep_debt_hours + extra_sleep_loss

    if os.path.exists(MODEL_PATH) and os.path.exists(COLS_PATH):
        model = joblib.load(MODEL_PATH)
        with open(COLS_PATH, "r", encoding="utf-8") as f:
            feature_cols = json.load(f)

        rows = []
        for h in range(12):
            orbital_angle = (req.orbital_phase_deg + h * 40.0) % 360.0
            in_sunlight = 1 if orbital_angle < 180.0 else 0
            row = {
                "hour_offset": h,
                "resting_hr": req.resting_hr + (h * 0.4),
                "hrv_rmssd": max(15.0, req.hrv_rmssd - (total_debt * 2.1) - (h * 0.5)),
                "prior_sleep_hours": max(0.0, req.prior_sleep_hours - extra_sleep_loss),
                "sleep_debt_hours": total_debt + (h * 0.15),
                "orbital_sin": math.sin(math.radians(orbital_angle)),
                "orbital_cos": math.cos(math.radians(orbital_angle)),
                "in_orbital_sunlight": in_sunlight,
                "circadian_sin": math.sin(2 * math.pi * ((h + shift_delay) % 24) / 24.0),
                "circadian_cos": math.cos(2 * math.pi * ((h + shift_delay) % 24) / 24.0),
            }
            aligned = {col: row.get(col, 0.0) for col in feature_cols}
            rows.append(aligned)

        preds = model.predict(pd.DataFrame(rows))
        return [round(float(max(5.0, min(100.0, p))), 1) for p in preds]

    trajectory = []
    for h in range(12):
        process_s = (total_debt * 4.2) + (h * 1.45)
        process_c = 8.5 * math.cos(2 * math.pi * ((h + shift_delay - 3) % 24) / 24.0)
        orbital_ripple = 3.0 * math.sin(math.radians(req.orbital_phase_deg + h * 40.0))
        hrv_bonus = (req.hrv_rmssd - 45.0) * 0.25
        score = 88.0 - process_s + process_c + orbital_ripple + hrv_bonus
        trajectory.append(round(max(10.0, min(99.0, score)), 1))
    return trajectory


@app.get("/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "lgbm_model_loaded": os.path.exists(MODEL_PATH),
        "adaption_key_configured": bool(os.getenv("ADAPTION_API_KEY")),
    }


@app.post("/predict")
def predict_readiness(req: ForecastRequest) -> Dict[str, Any]:
    curve = _predict_12h_trajectory(req)
    tasks_dict = [t.model_dump() for t in req.scheduled_tasks]
    countermeasures = generate_countermeasures(
        astronaut_id=req.astronaut_id,
        forecast_curve=curve,
        scheduled_tasks=tasks_dict,
        sleep_debt_hours=req.sleep_debt_hours,
    )
    return {
        "astronaut_id": req.astronaut_id,
        "hours": [f"+{h}h" for h in range(12)],
        "alertness_forecast": curve,
        "fatigue_threshold": 70.0,
        "model_mode": "lightgbm" if os.path.exists(MODEL_PATH) else "borbely_orbital_engine",
        "countermeasures": countermeasures,
    }


@app.post("/simulate")
def simulate_what_if(req: SimulateRequest) -> Dict[str, Any]:
    baseline_curve = _predict_12h_trajectory(req, extra_sleep_loss=0.0, shift_delay=0)
    simulated_curve = _predict_12h_trajectory(
        req,
        extra_sleep_loss=req.extra_sleep_loss_hours,
        shift_delay=req.shift_delay_hours,
    )
    tasks_dict = [t.model_dump() for t in req.scheduled_tasks]
    recovery_plan = generate_countermeasures(
        astronaut_id=req.astronaut_id,
        forecast_curve=simulated_curve,
        scheduled_tasks=tasks_dict,
        sleep_debt_hours=req.sleep_debt_hours + req.extra_sleep_loss_hours,
    )
    return {
        "astronaut_id": req.astronaut_id,
        "hours": [f"+{h}h" for h in range(12)],
        "baseline_forecast": baseline_curve,
        "simulated_forecast": simulated_curve,
        "recovery_plan": recovery_plan,
    }