import numpy as np
import pandas as pd
from pathlib import Path
from src.feature_engineering import FEATURE_COLUMNS


def test_dataset_exists_and_no_leakage():
    csv_path = Path("data/processed_features_50k.csv")
    assert csv_path.exists(), "50k dataset missing"
    df = pd.read_csv(csv_path)
    assert len(df) >= 50000
    for col in FEATURE_COLUMNS:
        assert col in df.columns
        assert not df[col].isna().any()
        assert np.isfinite(df[col]).all()
        corr = abs(float(df[col].corr(df["readiness_score"])))
        assert corr < 0.95, f"Potential leakage in {col}: corr={corr}"
    assert (df["mission_day"] >= 1).all()
    assert set(df["orbital_phase"].unique()).issubset({0, 1, 0.0, 1.0})
    assert (df["caffeine_mg"] >= 0).all()
    assert (df["actual_sleep_hrs"] >= 0).all()
    assert (df["light_exposure_lux"] >= 0).all()
