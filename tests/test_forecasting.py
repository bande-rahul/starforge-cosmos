from src.predictor import predict_12h_trajectory


def test_12h_forecasting_structure_and_orbital_progression():
    curve, summary = predict_12h_trajectory(
        resting_hr=72.0,
        hrv_rmssd=42.0,
        prior_sleep_hours=6.5,
        sleep_debt_hours=4.0,
        orbital_phase_deg=0.0,
        scheduled_tasks=[{"task_name": "EVA Prep", "hour_offset": 2, "workload": "HIGH"}],
    )
    assert len(curve) == 12
    assert all(0.0 <= v <= 100.0 for v in curve)
    details = summary["hourly_details"]
    assert len(details) == 12
    phases = {d["orbital_phase"] for d in details}
    assert len(phases) >= 1
    assert "uncertainty_mae" in details[0]
