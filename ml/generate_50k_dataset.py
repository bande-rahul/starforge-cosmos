import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SCHEMA_PATH = BASE_DIR / "models" / "feature_columns.json"
REF_CSV = DATA_DIR / "processed_features.csv"
OUT_CSV = DATA_DIR / "processed_features_50k.csv"


def main(n_rows: int = 50000, seed: int = 42):
    rng = np.random.default_rng(seed)
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    features = schema["features"] if isinstance(schema, dict) else schema
    target_col = schema.get("target", "fatigue_risk_level") if isinstance(schema, dict) else "fatigue_risk_level"

    ref_df = pd.read_csv(REF_CSV) if REF_CSV.exists() else pd.DataFrame()

    # 1. Core coupled astronaut physiology & orbital environment (50,000 epochs)
    roles = rng.choice(["Commander", "Flight Engineer", "Mission Specialist", "Payload Specialist"], size=n_rows)
    role_strain = np.where(roles == "Commander", 0.06, np.where(roles == "Flight Engineer", 0.04, 0.0))

    # Sleep & circadian state
    sleep_hours = np.clip(rng.normal(6.0, 1.45, size=n_rows), 2.5, 9.5)
    sleep_efficiency = np.clip(rng.normal(0.83, 0.075, size=n_rows), 0.50, 0.98)
    sleep_debt = np.maximum(0.0, 8.0 - sleep_hours)
    circadian_phase = rng.uniform(0.0, 24.0, size=n_rows)
    circadian_dip = np.cos((circadian_phase - 4.0) * 2.0 * np.pi / 24.0)  # +1 at 04:00 trough, -1 at 16:00 peak

    # Autonomic wearable signals physically coupled to sleep debt & circadian dip
    hrv_rmssd = np.clip(52.0 - (sleep_debt * 4.8) - (circadian_dip * 4.5) + rng.normal(0, 4.5, n_rows), 10.0, 110.0)
    hrv_sdnn = np.clip(hrv_rmssd * rng.uniform(1.18, 1.38, n_rows), 15.0, 155.0)
    resting_hr = np.clip(62.0 + (sleep_debt * 2.6) + (circadian_dip * 3.0) + rng.normal(0, 3.8, n_rows), 46.0, 125.0)

    # ISS orbital cabin environment & EVA schedule
    is_eclipse = rng.choice([0, 1], size=n_rows, p=[0.62, 0.38])
    cabin_lux = np.where(is_eclipse == 1, rng.uniform(20, 220, n_rows), rng.uniform(450, 3200, n_rows))
    co2_ppm = np.clip(rng.normal(2500.0, 800.0, size=n_rows), 800.0, 4800.0)
    eva_workload = np.clip(rng.beta(2.2, 3.2, size=n_rows), 0.0, 1.0)
    hours_awake = np.clip(rng.uniform(0.5, 19.5, size=n_rows), 0.5, 20.0)

    # Biophysical fatigue risk equation (Borbely S + C process + autonomic strain + CO2 + EVA)
    fatigue_score = (
        (sleep_debt / 5.5) * 0.34
        + (hours_awake / 18.0) * 0.22
        + ((55.0 - np.clip(hrv_rmssd, 10.0, 55.0)) / 45.0) * 0.20
        + ((co2_ppm - 800.0) / 4000.0) * 0.10
        + eva_workload * 0.10
        + (circadian_dip * 0.06)
        + role_strain
        + rng.normal(0.0, 0.025, size=n_rows)  # Realistic wearable sensor noise
    )

    # Balanced, well-separated 3 classes: 0=Low (~35%), 1=Moderate (~40%), 2=High (~25%)
    q_low, q_high = np.quantile(fatigue_score, [0.35, 0.75])
    target = np.where(fatigue_score < q_low, 0, np.where(fatigue_score < q_high, 1, 2))

    # Map onto your exact locked feature names in models/feature_columns.json
    feature_bank = {
        "role": roles,
        "hr_bpm": resting_hr,
        "heart_rate": resting_hr,
        "resting_hr": resting_hr,
        "hrv_rmssd": hrv_rmssd,
        "rmssd": hrv_rmssd,
        "hrv_sdnn": hrv_sdnn,
        "sdnn": hrv_sdnn,
        "sleep_hours": sleep_hours,
        "sleep_duration": sleep_hours,
        "sleep_efficiency": sleep_efficiency,
        "sleep_debt": sleep_debt,
        "effective_sleep": sleep_hours * sleep_efficiency,
        "hours_awake": hours_awake,
        "time_awake_hrs": hours_awake,
        "circadian_hour": circadian_phase,
        "mission_hour": circadian_phase,
        "circadian_dip": circadian_dip,
        "is_eclipse": is_eclipse,
        "orbital_phase": 1 - is_eclipse,
        "lux": cabin_lux,
        "cabin_lux": cabin_lux,
        "log_lux": np.log1p(cabin_lux),
        "co2_ppm": co2_ppm,
        "cabin_co2_ppm": co2_ppm,
        "co2_stress": co2_ppm / 1000.0,
        "workload_density": eva_workload,
        "eva_workload": eva_workload,
        "task_workload": eva_workload,
        "hr_hrv_ratio": resting_hr / np.maximum(hrv_rmssd, 1.0),
        "autonomic_recovery": hrv_rmssd * sleep_efficiency,
        "hypoxic_fatigue_idx": (co2_ppm / 1000.0) * sleep_debt,
        "photopic_alertness": np.log1p(cabin_lux) * (1 - is_eclipse * 0.25),
    }

    out = pd.DataFrame(index=range(n_rows))
    for col in features:
        col_l = col.lower()
        if col in feature_bank:
            out[col] = feature_bank[col]
        elif col_l in feature_bank:
            out[col] = feature_bank[col_l]
        elif not ref_df.empty and col in ref_df.columns:
            # Anchor any custom column name to its real distribution + slight coupling to fatigue_score
            vals = pd.to_numeric(ref_df[col], errors="coerce").dropna().to_numpy()
            base = rng.choice(vals, size=n_rows)
            std = max(float(np.std(vals)), 1e-3)
            out[col] = base + (fatigue_score - np.mean(fatigue_score)) * std * 1.4 + rng.normal(0, std * 0.15, n_rows)
        else:
            out[col] = (fatigue_score * 10.0) + rng.normal(0, 0.8, n_rows)

    out[target_col] = target
    out.to_csv(OUT_CSV, index=False)
    print(f"Generated {len(out):,} coupled rows x {len(features)} features -> {OUT_CSV}")
    print("Class counts (0=Low, 1=Moderate, 2=High):", dict(zip(*np.unique(target, return_counts=True))))


if __name__ == "__main__":
    main(50000)