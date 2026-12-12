"""
Adaption Labs AI Countermeasures Integration with Pydantic validation,
timeouts, structured logging, and deterministic rule-based fallback.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Literal

from adaption import APIConnectionError, APIStatusError, Adaption
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

load_dotenv()
logger = logging.getLogger("cosmos.adaption_ai")


class CountermeasureSchema(BaseModel):
    risk_level: Literal["NOMINAL", "ELEVATED", "CRITICAL"]
    blue_light_protocol: str = Field(..., min_length=3)
    nap_prescription: str = Field(..., min_length=3)
    caffeine_cutoff: str = Field(..., min_length=3)
    schedule_recommendation: str = Field(..., min_length=3)
    recovery_suggestions: List[str] = Field(default_factory=list)
    sleep_recommendations: List[str] = Field(default_factory=list)


def _rule_based_fallback(
    astronaut_id: str,
    min_alertness: float,
    peak_fatigue_hour: int,
    conflicts: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Deterministic aerospace fallback if Adaption Labs API is unavailable or invalid."""
    if min_alertness < 55:
        nap = "26-minute strategic power nap 90 minutes prior to critical window (illustrative)"
        blue_light = "10,000-lux 480nm blue-enriched light for 30 minutes upon waking"
        caffeine = "200 mg caffeine 45 minutes pre-EVA; strict cutoff 6 hours before sleep block"
        risk_level = "CRITICAL"
        recovery = ["Prioritize immediate post-EVA rest block", "Reduce non-essential cognitive load"]
        sleep_recs = ["Protect 8-hour consolidated sleep opportunity", "Dim cabin lighting 60 min pre-sleep"]
    elif min_alertness < 70:
        nap = "20-minute prophylactic power nap during orbital night pass (illustrative)"
        blue_light = "5,000-lux blue-enriched light exposure for 20 minutes at shift start"
        caffeine = "100 mg caffeine 30 minutes before task; no caffeine within 5 hours of sleep"
        risk_level = "ELEVATED"
        recovery = ["Schedule 15-minute hydration and CO2 check break"]
        sleep_recs = ["Maintain consistent sleep-wake anchor", "Limit blue-spectrum exposure before sleep"]
    else:
        nap = "No nap required; maintain standard 90-minute orbital sleep hygiene"
        blue_light = "Standard cabin ambient lighting aligned with mission elapsed time"
        caffeine = "Optional <=100 mg; maintain 6-hour pre-sleep cutoff"
        risk_level = "NOMINAL"
        recovery = ["Continue nominal workload pacing"]
        sleep_recs = ["Maintain 7-9 hour target sleep window"]

    shift_advice = (
        f"Defer {conflicts[0]['task']} out of hour +{peak_fatigue_hour} window (<70% readiness)."
        if conflicts
        else "Current EVA/docking schedule aligns with >=70% cognitive readiness."
    )

    return {
        "source": "Rule-Based Fallback",
        "astronaut_id": astronaut_id,
        "risk_level": risk_level,
        "blue_light_protocol": blue_light,
        "nap_prescription": nap,
        "caffeine_cutoff": caffeine,
        "schedule_recommendation": shift_advice,
        "recovery_suggestions": recovery,
        "sleep_recommendations": sleep_recs,
        "conflicts": conflicts,
        "disclaimer": "Illustrative decision-support only; subject to Flight Surgeon / human review.",
    }


def generate_countermeasures(
    astronaut_id: str,
    forecast_curve: List[float],
    scheduled_tasks: List[Dict[str, Any]],
    sleep_debt_hours: float = 0.0,
    timeout_seconds: float = 2.0,
) -> Dict[str, Any]:
    """Calls Adaption Labs to generate structured flight-surgeon countermeasures."""
    min_alertness = min(forecast_curve) if forecast_curve else 75.0
    peak_fatigue_hour = int(forecast_curve.index(min_alertness)) if forecast_curve else 0

    conflicts = []
    for task in scheduled_tasks:
        hr = int(task.get("hour_offset", 0))
        t_name = task.get("task_name") or task.get("name") or "Mission Task"
        if 0 <= hr < len(forecast_curve) and forecast_curve[hr] < 70.0:
            conflicts.append(
                {
                    "task": str(t_name),
                    "hour_offset": hr,
                    "predicted_alertness": round(float(forecast_curve[hr]), 1),
                }
            )

    api_key = os.getenv("ADAPTION_API_KEY")
    if not api_key:
        logger.info("ADAPTION_API_KEY not set; using Rule-Based Fallback.")
        return _rule_based_fallback(astronaut_id, min_alertness, peak_fatigue_hour, conflicts)

    prompt = f"""You are a Flight Surgeon decision-support AI for Low Earth Orbit (90-minute sunrise/sunset cycles).
Analyze this 12-hour astronaut cognitive readiness forecast and return ONLY valid JSON with keys:
"risk_level" ("NOMINAL", "ELEVATED", or "CRITICAL"),
"blue_light_protocol" (string),
"nap_prescription" (string),
"caffeine_cutoff" (string),
"schedule_recommendation" (string),
"recovery_suggestions" (array of strings),
"sleep_recommendations" (array of strings).

Telemetry Summary:
- Astronaut ID: {astronaut_id}
- Acute Sleep Debt: {sleep_debt_hours} hours
- 12-Hour Readiness Trajectory (%): {[round(float(x), 1) for x in forecast_curve]}
- Lowest Readiness: {round(float(min_alertness), 1)}% at Hour +{peak_fatigue_hour}
- Detected Task Conflicts (<70% threshold): {json.dumps(conflicts)}
"""

    try:
        client = Adaption(api_key=api_key, timeout=timeout_seconds, max_retries=0)
        response = client.responses.create(
            model="qwen3.5-397b",
            input=prompt,
        )
        raw_text = response.output_text.strip()
        if raw_text.startswith("```"):
            raw_text = raw_text.strip("`").replace("json", "", 1).strip()
        parsed_raw = json.loads(raw_text)
        validated = CountermeasureSchema.model_validate(parsed_raw)
        result = validated.model_dump()
        result["source"] = "AI Generated"
        result["astronaut_id"] = astronaut_id
        result["conflicts"] = conflicts
        result["disclaimer"] = "Illustrative AI decision-support only; subject to Flight Surgeon / human review."
        return result
    except (APIStatusError, APIConnectionError, TimeoutError) as exc:
        logger.warning("Adaption AI request failed (%s); falling back to rule-based.", type(exc).__name__)
        return _rule_based_fallback(astronaut_id, min_alertness, peak_fatigue_hour, conflicts)
    except (json.JSONDecodeError, ValidationError) as exc:
        logger.warning("Adaption AI returned invalid JSON/schema (%s); falling back to rule-based.", type(exc).__name__)
        return _rule_based_fallback(astronaut_id, min_alertness, peak_fatigue_hour, conflicts)
    except Exception as exc:
        logger.error("Unexpected error in Adaption AI integration: %s", type(exc).__name__)
        return _rule_based_fallback(astronaut_id, min_alertness, peak_fatigue_hour, conflicts)
