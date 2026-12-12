from fastapi import FastAPI, HTTPException
import os
import math
from typing import List, Dict, Any, Tuple
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from src.adaption_ai import generate_countermeasures

try:
    from src.predictor import (
        predict_12h_trajectory as lgbm_predict_12h,
        predict_fatigue as lgbm_predict_raw,
    )
    LGBM_AVAILABLE = True
except Exception:
    lgbm_predict_12h = None
    lgbm_predict_raw = None
    LGBM_AVAILABLE = False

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


def _borbely_fallback_12h(
    req: ForecastRequest, extra_sleep_loss: float = 0.0, shift_delay: int = 0
) -> Tuple[List[float], Dict[str, Any]]:
    total_debt = req.sleep_debt_hours + extra_sleep_loss
    trajectory = []
    for h in range(12):
        process_s = (total_debt * 4.2) + (h * 1.45)
        process_c = 8.5 * math.cos(2 * math.pi * ((h + shift_delay - 3) % 24) / 24.0)
        orbital_ripple = 3.0 * math.sin(math.radians(req.orbital_phase_deg + h * 40.0))
        hrv_bonus = (req.hrv_rmssd - 45.0) * 0.25
        score = 88.0 - process_s + process_c + orbital_ripple + hrv_bonus
        trajectory.append(round(max(10.0, min(99.0, score)), 1))
    return trajectory, {"engine": "borbely_orbital_fallback"}


def _run_forecast(
    req: ForecastRequest, extra_sleep_loss: float = 0.0, shift_delay: int = 0
) -> Tuple[List[float], Dict[str, Any], str]:
    tasks_dict = [t.model_dump() for t in req.scheduled_tasks]
    if LGBM_AVAILABLE and lgbm_predict_12h is not None:
        curve, summary = lgbm_predict_12h(
            resting_hr=req.resting_hr,
            hrv_rmssd=req.hrv_rmssd,
            prior_sleep_hours=req.prior_sleep_hours,
            sleep_debt_hours=req.sleep_debt_hours,
            orbital_phase_deg=req.orbital_phase_deg,
            scheduled_tasks=tasks_dict,
            extra_sleep_loss=extra_sleep_loss,
            shift_delay=shift_delay,
        )
        return curve, summary, "lightgbm"

    curve, summary = _borbely_fallback_12h(req, extra_sleep_loss, shift_delay)
    return curve, summary, "borbely_orbital_engine"


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "lgbm_model_loaded": LGBM_AVAILABLE,
        "adaption_key_configured": bool(os.getenv("ADAPTION_API_KEY")),
    }


@app.post("/predict")
def predict_readiness(req: ForecastRequest) -> Dict[str, Any]:
    curve, diagnostics, mode = _run_forecast(req)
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
        "model_mode": mode,
        "lgbm_diagnostics": diagnostics,
        "countermeasures": countermeasures,
    }


@app.post("/simulate")
def simulate_what_if(req: SimulateRequest) -> Dict[str, Any]:
    baseline_curve, _, _ = _run_forecast(req, extra_sleep_loss=0.0, shift_delay=0)
    simulated_curve, sim_diagnostics, mode = _run_forecast(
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
        "model_mode": mode,
        "lgbm_diagnostics": sim_diagnostics,
        "recovery_plan": recovery_plan,
    }


class RawFeaturesRequest(BaseModel):
    role: str = Field(default="Commander")
    mission_day: float = Field(default=12.0)
    cabin_co2_ppm: float = Field(default=920.0)
    is_eva_day: float = Field(default=1.0)
    is_alert_night: float = Field(default=0.0)
    task_intensity: float = Field(default=0.8)
    caffeine_mg: float = Field(default=100.0)
    schedule_shift_hrs: float = Field(default=2.0)
    scheduled_sleep_hrs: float = Field(default=8.0)
    actual_sleep_hrs: float = Field(default=5.5)
    deep_sleep_pct: float = Field(default=14.0)
    rem_sleep_pct: float = Field(default=18.0)
    pre_sleep_lux: float = Field(default=210.0)
    blue_spectrum_ratio: float = Field(default=0.65)
    daily_sleep_deficit: float = Field(default=2.5)
    sleep_debt_72h: float = Field(default=6.0)
    circadian_drift_hrs: float = Field(default=2.2)
    light_toxicity_score: float = Field(default=0.45)
    sleep_recovery_index: float = Field(default=0.52)


@app.post("/predict-raw")
def predict_raw_features(req: RawFeaturesRequest) -> Dict[str, Any]:
    if not LGBM_AVAILABLE or lgbm_predict_raw is None:
        raise HTTPException(status_code=503, detail="LightGBM predictor not loaded")
    try:
        return lgbm_predict_raw(req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))