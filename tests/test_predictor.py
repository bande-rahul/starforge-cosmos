from src.predictor import predict_fatigue


def _base_payload(hr=64.0, hrv=55.0, sleep=8.0, debt=0.0, co2=1500.0):
    return {
        "role": "Commander",
        "mission_day": 10,
        "hr_bpm": hr,
        "resting_hr_baseline": 64.0,
        "hrv_rmssd": hrv,
        "hrv_baseline": 50.0,
        "actual_sleep_hrs": sleep,
        "sleep_efficiency": 0.88,
        "deep_sleep_pct": 19.0,
        "rem_sleep_pct": 22.0,
        "sleep_debt_72h": debt,
        "hours_awake": 4.0,
        "circadian_phase_hrs": 14.0,
        "cabin_co2_ppm": co2,
        "light_exposure_lux": 400.0,
        "blue_spectrum_ratio": 0.5,
        "orbital_phase": "sunlight",
        "task_intensity": 0.4,
        "eva_workload": 0.0,
        "caffeine_mg": 0.0,
    }


def test_well_rested_vs_elevated_hr_low_hrv():
    rested = predict_fatigue(_base_payload(hr=62.0, hrv=60.0, sleep=8.0, debt=0.0))
    strained = predict_fatigue(_base_payload(hr=125.0, hrv=22.0, sleep=4.0, debt=12.0))
    assert rested["probabilities"] != strained["probabilities"]
    assert strained["probabilities"]["High"] > rested["probabilities"]["High"]
