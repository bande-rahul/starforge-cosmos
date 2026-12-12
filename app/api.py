import os
from typing import List, Dict, Any
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.adaption_ai import generate_countermeasures
from src.predictor import predict_12h_trajectory, predict_fatigue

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


class TelemetryRequest(BaseModel):
    role: str = Field(default="Commander")
    mission_day: int = Field(default=14)
    cabin_co2_ppm: float = Field(default=980.0)
    is_eva_day: int = Field(default=1)
    is_alert_night: int = Field(default=1)
    task_intensity: float = Field(default=0.88)
    caffeine_mg: float = Field(default=200.0)
    schedule_shift_hrs: float = Field(default=3.5)
    scheduled_sleep_hrs: float = Field(default=8.0)
    actual_sleep_hrs: float = Field(default=5.1)
    deep_sleep_pct: float = Field(default=12.5)
    rem_sleep_pct: float = Field(default=15.0)
    pre_sleep_lux: float = Field(default=240.0)
    blue_spectrum_ratio: float = Field(default=0.72)
    daily_sleep_deficit: float = Field(default=2.9)
    sleep_debt_72h: float = Field(default=7.4)
    circadian_drift_hrs: float = Field(default=3.2)
    light_toxicity_score: float = Field(default=0.81)
    sleep_recovery_index: float = Field(default=0.42)


@app.get("/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "lgbm_model_loaded": os.path.exists(MODEL_PATH),
        "adaption_key_configured": bool(os.getenv("ADAPTION_API_KEY")),
    }


@app.post("/predict")
def predict_readiness(req: ForecastRequest) -> Dict[str, Any]:
    tasks_dict = [t.model_dump() for t in req.scheduled_tasks]
    curve, lgbm_summary = predict_12h_trajectory(
        resting_hr=req.resting_hr,
        hrv_rmssd=req.hrv_rmssd,
        prior_sleep_hours=req.prior_sleep_hours,
        sleep_debt_hours=req.sleep_debt_hours,
        orbital_phase_deg=req.orbital_phase_deg,
        scheduled_tasks=tasks_dict,
    )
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
        "model_mode": "lightgbm_booster",
        "lgbm_assessment": lgbm_summary,
        "countermeasures": countermeasures,
    }


@app.post("/simulate")
def simulate_what_if(req: SimulateRequest) -> Dict[str, Any]:
    tasks_dict = [t.model_dump() for t in req.scheduled_tasks]
    baseline_curve, _ = predict_12h_trajectory(
        resting_hr=req.resting_hr,
        hrv_rmssd=req.hrv_rmssd,
        prior_sleep_hours=req.prior_sleep_hours,
        sleep_debt_hours=req.sleep_debt_hours,
        orbital_phase_deg=req.orbital_phase_deg,
        scheduled_tasks=tasks_dict,
    )
    simulated_curve, sim_lgbm_summary = predict_12h_trajectory(
        resting_hr=req.resting_hr,
        hrv_rmssd=req.hrv_rmssd,
        prior_sleep_hours=req.prior_sleep_hours,
        sleep_debt_hours=req.sleep_debt_hours,
        orbital_phase_deg=req.orbital_phase_deg,
        scheduled_tasks=tasks_dict,
        extra_sleep_loss=req.extra_sleep_loss_hours,
        shift_delay=req.shift_delay_hours,
    )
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
        "lgbm_assessment": sim_lgbm_summary,
        "recovery_plan": recovery_plan,
    }


@app.post("/predict-telemetry")
def predict_from_telemetry(req: TelemetryRequest) -> Dict[str, Any]:
    return predict_fatigue(req.model_dump())
