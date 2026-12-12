from fastapi.testclient import TestClient
from app.api import app

client = TestClient(app)


def test_health_endpoint():
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "online"
    assert data["lgbm_loaded"] is True
    assert data["forecaster_loaded"] is True
    assert data["schema_compatible"] is True
    assert data["db_connected"] is True


def test_mission_analysis_baseline_vs_simulated():
    base_payload = {
        "astronaut_id": "CDR-01",
        "role": "Commander",
        "mission_day": 12,
        "wearable": {"hr_bpm": 72.0, "hrv_rmssd": 45.0, "sleep_hours": 7.5, "sleep_efficiency": 0.88},
        "environment": {"lux": 400.0, "co2_ppm": 2000.0, "orbital_phase": "sunlight", "orbital_phase_deg": 90.0},
        "schedule": [{"task_name": "EVA Prep", "hour_offset": 2, "workload": "HIGH"}],
        "preview": True,
    }
    r1 = client.post("/mission-analysis", json=base_payload)
    assert r1.status_code == 200
    d1 = r1.json()
    assert len(d1["forecast_12h"]) == 12
    assert d1["run_id"] is None  # preview=True does not write to DB
    assert d1["recommendation_source"] in ("AI Generated", "Rule-Based Fallback")

    sim_payload = {**base_payload, "what_if": {"extra_sleep_loss": 3.0, "shift_delay": 4}}
    r2 = client.post("/mission-analysis", json=sim_payload)
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["forecast_12h"][0]["readiness"] != d1["forecast_12h"][0]["readiness"]


def test_invalid_telemetry_rejected():
    r = client.post("/mission-analysis", json={"wearable": {"hr_bpm": 999.0}})
    assert r.status_code == 422
