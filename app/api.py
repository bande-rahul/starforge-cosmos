"""
COSMOS (AstroSleep) Mission Control FastAPI Backend.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.adaption_ai import generate_countermeasures
from src.database import (
    calculate_72h_sleep_debt,
    check_db_health,
    get_latest_wearable,
    get_recent_history,
    init_db,
    insert_sleep_session,
    insert_wearable_packet,
    log_mission_run,
)
from src.feature_engineering import FEATURE_COLUMNS, SCHEMA_VERSION, verify_schema_compatibility
from src.predictor import (
    FORECAST_METRICS,
    FORECAST_MODEL,
    METRICS,
    MODEL,
    SCHEMA,
    predict_12h_trajectory,
)
from src.scheduler import auto_reschedule_tasks

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("cosmos.api")

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(title="COSMOS (AstroSleep) Mission Control API", version="3.2")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    logger.info("COSMOS API started. Schema version: %s", SCHEMA_VERSION)


class WearableSyncPacket(BaseModel):
    device_source: str = "Simulated Wearable BLE / HealthKit"
    astronaut_id: str = Field("CDR-01", min_length=2, max_length=32)
    hr_bpm: float = Field(72.0, ge=35.0, le=200.0)
    hrv_rmssd: float = Field(38.0, ge=5.0, le=180.0)
    sleep_hours: float = Field(5.2, ge=0.0, le=16.0)
    sleep_efficiency: float = Field(0.83, ge=0.1, le=1.0)
    spo2: float = Field(98.0, ge=70.0, le=100.0)
    mission_day: int = Field(12, ge=1, le=365)
    is_simulation: bool = False


class OrbitalEnvInput(BaseModel):
    lux: float = Field(190.0, ge=0.0, le=20000.0)
    co2_ppm: float = Field(2950.0, ge=300.0, le=8000.0)
    orbital_phase: Literal["eclipse", "sunlight"] = "eclipse"
    orbital_phase_deg: float = Field(220.0, ge=0.0, le=360.0)


class ScheduledTaskInput(BaseModel):
    task_name: str = Field(..., min_length=1, max_length=100)
    hour_offset: int = Field(..., ge=0, le=11)
    workload: Literal["LOW", "MODERATE", "HIGH", "low", "moderate", "high"] = "MODERATE"
    duration_minutes: int = Field(60, ge=15, le=480)
    fixed: bool = False
    priority: int = Field(1, ge=1, le=5)
    earliest_hour: int = Field(0, ge=0, le=11)


class WhatIfInput(BaseModel):
    extra_sleep_loss: float = Field(0.0, ge=-4.0, le=8.0)
    extra_sleep_hours: float = Field(0.0, ge=0.0, le=8.0)
    shift_delay: int = Field(0, ge=-12, le=12)
    caffeine_mg: float = Field(0.0, ge=0.0, le=1000.0)
    blue_light_boost: bool = False
    co2_scrubbing: bool = False


class MissionRequest(BaseModel):
    astronaut_id: str = Field("CDR-01", min_length=2, max_length=32)
    role: Literal["Commander", "Flight Engineer", "Mission Specialist", "Pilot"] = "Commander"
    mission_day: int = Field(12, ge=1, le=365)
    wearable: WearableSyncPacket = Field(default_factory=WearableSyncPacket)
    environment: OrbitalEnvInput = Field(default_factory=OrbitalEnvInput)
    schedule: List[ScheduledTaskInput] = Field(default_factory=list)
    what_if: Optional[WhatIfInput] = None
    preview: bool = False
    skip_ai: bool = False


@app.get("/")
def serve_dashboard():
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {"message": "COSMOS (AstroSleep) API online. Open /docs for Swagger UI."}


@app.get("/health")
def health():
    db_ok = check_db_health()
    schema_ok, schema_msg = verify_schema_compatibility(SCHEMA)
    return {
        "status": "online" if (db_ok and MODEL is not None and schema_ok) else "degraded",
        "lgbm_loaded": MODEL is not None,
        "forecaster_loaded": FORECAST_MODEL is not None,
        "schema_compatible": schema_ok,
        "schema_message": schema_msg,
        "schema_version": SCHEMA_VERSION,
        "features": len(FEATURE_COLUMNS),
        "db_connected": db_ok,
        "ai_configured": bool(os.getenv("ADAPTION_API_KEY")),
    }


@app.get("/validation-metrics")
def validation_metrics():
    return {
        "classifier": METRICS,
        "forecaster": FORECAST_METRICS,
        "disclaimer": "Metrics evaluated on synthetic astronaut telemetry; not flight-certified.",
    }


@app.post("/wearable/sync")
def sync_wearable(packet: WearableSyncPacket):
    saved = insert_wearable_packet(packet.model_dump())
    if packet.sleep_hours > 0:
        end_dt = datetime.now(timezone.utc)
        start_dt = end_dt - timedelta(hours=packet.sleep_hours)
        insert_sleep_session(
            astronaut_id=packet.astronaut_id,
            sleep_start_utc=start_dt.isoformat(),
            sleep_end_utc=end_dt.isoformat(),
            sleep_duration_hrs=packet.sleep_hours,
            sleep_efficiency=packet.sleep_efficiency,
            mission_day=packet.mission_day,
            record_source=packet.device_source,
            is_simulation=packet.is_simulation,
        )
    return {"status": "synced", "telemetry": saved}


@app.get("/wearable/latest")
def latest_wearable():
    return {"telemetry": get_latest_wearable()}


@app.get("/history")
def mission_history(limit: int = 10):
    if limit < 1 or limit > 100:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 100")
    return get_recent_history(limit=limit)


@app.post("/mission-analysis")
def mission_analysis(req: MissionRequest):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="ML classifier model is not loaded.")

    sim = req.what_if or WhatIfInput()
    sleep_info = calculate_72h_sleep_debt(
        astronaut_id=req.astronaut_id,
        fallback_daily_sleep_hrs=req.wearable.sleep_hours,
    )
    schedule_dicts = [t.model_dump() for t in req.schedule]

    effective_sleep_loss = sim.extra_sleep_loss - sim.extra_sleep_hours
    effective_co2 = max(400.0, req.environment.co2_ppm - (1200.0 if sim.co2_scrubbing else 0.0))

    curve, summary = predict_12h_trajectory(
        resting_hr=req.wearable.hr_bpm,
        hrv_rmssd=req.wearable.hrv_rmssd,
        prior_sleep_hours=req.wearable.sleep_hours,
        sleep_debt_hours=sleep_info["sleep_debt_72h"],
        orbital_phase_deg=req.environment.orbital_phase_deg,
        scheduled_tasks=schedule_dicts,
        extra_sleep_loss=effective_sleep_loss,
        shift_delay=sim.shift_delay,
        role=req.role,
        mission_day=req.mission_day,
        cabin_co2_ppm=effective_co2,
        blue_light_boost=sim.blue_light_boost,
        cabin_lux=req.environment.lux,
        caffeine_mg=sim.caffeine_mg,
    )

    forecast_12h = summary["hourly_details"]
    conflicts, rescheduled = auto_reschedule_tasks(forecast_12h, schedule_dicts)

    if req.skip_ai or req.preview:
        from src.adaption_ai import _rule_based_fallback
        min_a = min(curve) if curve else 75.0
        peak_hr = int(curve.index(min_a)) if curve else 0
        ai_result = _rule_based_fallback(req.astronaut_id, min_a, peak_hr, [])
    else:
        ai_result = generate_countermeasures(
            astronaut_id=req.astronaut_id,
            forecast_curve=curve,
            scheduled_tasks=schedule_dicts,
            sleep_debt_hours=sleep_info["sleep_debt_72h"],
        )

    countermeasures: List[str] = [
        ai_result.get("schedule_recommendation", ""),
        f"Lighting: {ai_result.get('blue_light_protocol', '')}",
        f"Nap: {ai_result.get('nap_prescription', '')}",
        f"Caffeine: {ai_result.get('caffeine_cutoff', '')}",
    ]
    countermeasures = [c for c in countermeasures if c.strip()]

    detected_conflicts_count = sum(1 for r in rescheduled if r["action"] != "CLEARED")
    run_id = None
    if not req.preview:
        run_id = log_mission_run(
            fatigue_class=summary["predicted_risk_level"],
            current_readiness=forecast_12h[0]["readiness"],
            conflicts_count=detected_conflicts_count,
            rescheduled=rescheduled,
            countermeasures=countermeasures,
        )

    return {
        "run_id": run_id,
        "preview": req.preview,
        "feature_count": len(FEATURE_COLUMNS),
        "schema_version": SCHEMA_VERSION,
        "fatigue_classification": summary["predicted_risk_level"],
        "confidence": summary["confidence"],
        "probabilities": summary["probabilities"],
        "model_source": summary["model_source"],
        "forecast_12h": forecast_12h,
        "sleep_debt_info": sleep_info,
        "conflicts": conflicts,
        "rescheduled_timeline": rescheduled,
        "schedule_approval_required": any(r["action"] == "AUTO-RESCHEDULED" for r in rescheduled),
        "recommendation_source": ai_result.get("source", "Rule-Based Fallback"),
        "ai_countermeasures": ai_result,
        "countermeasures": countermeasures,
    }
