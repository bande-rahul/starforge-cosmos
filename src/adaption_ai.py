import os
import json
from typing import List, Dict, Any
from dotenv import load_dotenv
from adaption import Adaption, APIStatusError, APIConnectionError

load_dotenv()


def _rule_based_fallback(
    astronaut_id: str,
    min_alertness: float,
    peak_fatigue_hour: int,
    conflicts: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Deterministic aerospace fallback if Adaption Labs API times out or errors."""
    if min_alertness < 55:
        nap = "26-minute NASA strategic power nap 90 minutes prior to critical window"
        blue_light = "10,000-lux 480nm blue-enriched light for 30 minutes upon waking"
        caffeine = "200 mg caffeine 45 minutes pre-EVA; strict cutoff 6 hours before sleep block"
        risk_level = "CRITICAL"
    elif min_alertness < 70:
        nap = "20-minute prophylactic power nap during orbital night pass"
        blue_light = "5,000-lux blue-enriched light exposure for 20 minutes at shift start"
        caffeine = "100 mg caffeine 30 minutes before task; no caffeine within 5 hours of sleep"
        risk_level = "ELEVATED"
    else:
        nap = "No nap required; maintain standard 90-minute orbital sleep hygiene"
        blue_light = "Standard cabin ambient lighting aligned with mission elapsed time"
        caffeine = "Optional <=100 mg; maintain 6-hour pre-sleep cutoff"
        risk_level = "NOMINAL"

    shift_advice = (
        f"Defer {conflicts[0]['task']} out of hour +{peak_fatigue_hour} window (<70% readiness)."
        if conflicts
        else "Current EVA/docking schedule aligns with >=70% cognitive readiness."
    )

    return {
        "source": "deterministic_aerospace_fallback",
        "astronaut_id": astronaut_id,
        "risk_level": risk_level,
        "blue_light_protocol": blue_light,
        "nap_prescription": nap,
        "caffeine_cutoff": caffeine,
        "schedule_recommendation": shift_advice,
    }


def generate_countermeasures(
    astronaut_id: str,
    forecast_curve: List[float],
    scheduled_tasks: List[Dict[str, Any]],
    sleep_debt_hours: float = 0.0,
) -> Dict[str, Any]:
    """Calls Adaption Labs to generate structured flight-surgeon countermeasures."""
    min_alertness = min(forecast_curve) if forecast_curve else 75.0
    peak_fatigue_hour = int(forecast_curve.index(min_alertness)) if forecast_curve else 0

    conflicts = []
    for task in scheduled_tasks:
        hr = int(task.get("hour_offset", 0))
        if 0 <= hr < len(forecast_curve) and forecast_curve[hr] < 70.0:
            conflicts.append(
                {
                    "task": task.get("name", "Mission Task"),
                    "hour_offset": hr,
                    "predicted_alertness": round(forecast_curve[hr], 1),
                }
            )

    api_key = os.getenv("ADAPTION_API_KEY")
    if not api_key:
        fallback = _rule_based_fallback(astronaut_id, min_alertness, peak_fatigue_hour, conflicts)
        fallback["conflicts"] = conflicts
        return fallback

    prompt = f"""You are a NASA Flight Surgeon AI for Low Earth Orbit (90-minute sunrise/sunset cycles).
Analyze this 12-hour astronaut cognitive readiness forecast and return ONLY valid JSON with keys:
"risk_level" ("NOMINAL", "ELEVATED", or "CRITICAL"),
"blue_light_protocol" (exact lux/wavelength & timing),
"nap_prescription" (exact NASA power-nap duration & timing),
"caffeine_cutoff" (exact dose & pre-sleep cutoff window),
"schedule_recommendation" (specific action for EVA/docking conflicts).

Telemetry Summary:
- Astronaut ID: {astronaut_id}
- Acute Sleep Debt: {sleep_debt_hours} hours
- 12-Hour Readiness Trajectory (%): {[round(x, 1) for x in forecast_curve]}
- Lowest Readiness: {round(min_alertness, 1)}% at Hour +{peak_fatigue_hour}
- Detected Task Conflicts (<70% threshold): {json.dumps(conflicts)}
"""

    try:
        client = Adaption()
        response = client.responses.create(
            model="qwen3.5-397b",
            input=prompt,
        )
        raw_text = response.output_text.strip()
        if raw_text.startswith("```"):
            raw_text = raw_text.strip("`").replace("json", "", 1).strip()
        parsed = json.loads(raw_text)
        parsed["source"] = "adaption_labs_ai"
        parsed["astronaut_id"] = astronaut_id
        parsed["conflicts"] = conflicts
        return parsed
    except (APIStatusError, APIConnectionError, json.JSONDecodeError, Exception):
        fallback = _rule_based_fallback(astronaut_id, min_alertness, peak_fatigue_hour, conflicts)
        fallback["conflicts"] = conflicts
        return fallback