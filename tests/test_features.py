import pytest
from src.feature_engineering import (
    FEATURE_COLUMNS,
    SCHEMA_VERSION,
    build_feature_row,
    verify_schema_compatibility,
)


def _sample_raw():
    return {
        "role": "Commander",
        "mission_day": 5,
        "hr_bpm": 72.0,
        "hrv_rmssd": 45.0,
        "actual_sleep_hrs": 7.5,
        "sleep_efficiency": 0.88,
        "deep_sleep_pct": 18.0,
        "rem_sleep_pct": 22.0,
        "sleep_debt_72h": 1.5,
        "hours_awake": 6.0,
        "circadian_phase_hrs": 14.0,
        "cabin_co2_ppm": 2000.0,
        "light_exposure_lux": 400.0,
        "blue_spectrum_ratio": 0.5,
        "orbital_phase": "sunlight",
        "task_intensity": 0.6,
        "eva_workload": 0.2,
        "caffeine_mg": 100.0,
    }


def test_build_feature_row_valid():
    row = build_feature_row(_sample_raw())
    assert len(row) == len(FEATURE_COLUMNS)
    assert row["role"] == 0.0
    assert row["orbital_phase"] == 1.0


def test_missing_feature_raises():
    raw = _sample_raw()
    del raw["hr_bpm"]
    with pytest.raises(ValueError, match="Missing required features"):
        build_feature_row(raw)


def test_schema_compatibility():
    ok, _ = verify_schema_compatibility({"schema_version": SCHEMA_VERSION, "features": FEATURE_COLUMNS})
    assert ok
    ok_bad, _ = verify_schema_compatibility({"schema_version": "0.0.0", "features": FEATURE_COLUMNS})
    assert not ok_bad
