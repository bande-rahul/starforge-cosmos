import numpy as np
import pandas as pd
from pathlib import Path

def build_circadian_features(raw_csv_path: str = "data/raw_telemetry.csv", seed: int = 42) -> pd.DataFrame:
    """
    Aggregates hourly telemetry into daily astronaut records and engineers
    circadian fatigue, sleep debt, and readiness target features for LightGBM.
    """
    rng = np.random.default_rng(seed)
    raw = pd.read_csv(raw_csv_path)

    daily = (
        raw.groupby(["astronaut_id", "role", "mission_day"], as_index=False)
        .agg({
            "cabin_co2_ppm": "mean",
            "is_eva_day": "max",
            "is_alert_night": "max",
            "task_intensity": "mean",
            "caffeine_mg": "max",
            "schedule_shift_hrs": "mean",
            "scheduled_sleep_hrs": "max",
            "actual_sleep_hrs": "max",
            "deep_sleep_pct": "max",
            "rem_sleep_pct": "max",
            "pre_sleep_lux": "max",
            "blue_spectrum_ratio": "max",
        })
        .sort_values(["astronaut_id", "mission_day"])
        .reset_index(drop=True)
    )

    # 1. Rolling 72-hour (3-day) cumulative sleep debt
    daily["daily_sleep_deficit"] = (daily["scheduled_sleep_hrs"] - daily["actual_sleep_hrs"]).clip(lower=0.0)
    daily["sleep_debt_72h"] = (
        daily.groupby("astronaut_id")["daily_sleep_deficit"]
        .transform(lambda s: s.rolling(window=3, min_periods=1).sum())
        .round(2)
    )

    # 2. Rolling 3-day circadian phase drift
    daily["abs_shift"] = daily["schedule_shift_hrs"].abs()
    daily["circadian_drift_hrs"] = (
        daily.groupby("astronaut_id")["abs_shift"]
        .transform(lambda s: s.rolling(window=3, min_periods=1).mean())
        .round(2)
    )

    # 3. Light toxicity / melatonin suppression score (0 to 100)
    daily["light_toxicity_score"] = (
        (daily["pre_sleep_lux"] / 400.0) * daily["blue_spectrum_ratio"] * 100.0
    ).clip(0, 100).round(2)

    # 4. Restorative Sleep Recovery Index (0 to 1)
    sleep_ratio = (daily["actual_sleep_hrs"] / daily["scheduled_sleep_hrs"]).clip(0, 1.1)
    arch_score = (daily["deep_sleep_pct"] + daily["rem_sleep_pct"]) / 48.0
    co2_factor = 1.0 - ((daily["cabin_co2_ppm"] - 2200.0) / 5000.0).clip(0, 0.5)
    daily["sleep_recovery_index"] = (0.5 * sleep_ratio + 0.35 * arch_score + 0.15 * co2_factor).clip(0, 1).round(3)

    # 5. Ground-truth Cognitive Readiness Score (0-100) for ML training
    raw_readiness = (
        96.0
        - 4.2 * daily["sleep_debt_72h"]
        - 4.8 * daily["circadian_drift_hrs"]
        - 0.18 * daily["light_toxicity_score"]
        - 1.3 * (daily["task_intensity"] - 5.0).clip(lower=0)
        + 12.0 * (daily["sleep_recovery_index"] - 0.75)
        + rng.normal(0, 2.0, size=len(daily))
    )
    daily["readiness_score"] = raw_readiness.clip(25.0, 99.0).round(1)

    daily["next_day_readiness_score"] = (
        daily.groupby("astronaut_id")["readiness_score"].shift(-1).fillna(daily["readiness_score"])
    )

    daily["fatigue_risk_level"] = pd.cut(
        daily["next_day_readiness_score"],
        bins=[0, 55, 75, 100],
        labels=["High", "Moderate", "Low"],
    )

    daily.drop(columns=["abs_shift"], inplace=True)

    out_path = Path("data/processed_features.csv")
    daily.to_csv(out_path, index=False)
    print(f"[OK] Engineered {len(daily)} daily circadian feature rows -> {out_path}")
    return daily


def get_processed_dataset() -> pd.DataFrame:
    """Helper for Rahul's LightGBM training script."""
    path = Path("data/processed_features.csv")
    if not path.exists():
        return build_circadian_features()
    return pd.read_csv(path)


def simulate_scenario(
    eva_shift_hrs: float = 2.5,
    pre_sleep_lux: float = 40.0,
    blue_spectrum_ratio: float = 0.20,
    cabin_co2_ppm: float = 3000.0,
    actual_sleep_hrs: float = 7.2,
    sleep_debt_72h: float = 2.0,
    task_intensity: float = 7.5,
) -> dict:
    """Live 'What-If' feature calculator for the dashboard & backend API."""
    light_toxicity = min(100.0, max(0.0, (pre_sleep_lux / 400.0) * blue_spectrum_ratio * 100.0))
    sleep_ratio = min(1.1, max(0.0, actual_sleep_hrs / 8.0))
    co2_factor = 1.0 - min(0.5, max(0.0, (cabin_co2_ppm - 2200.0) / 5000.0))
    recovery_index = min(1.0, max(0.0, 0.5 * sleep_ratio + 0.35 * 0.85 + 0.15 * co2_factor))

    return {
        "cabin_co2_ppm": round(cabin_co2_ppm, 1),
        "task_intensity": round(task_intensity, 2),
        "schedule_shift_hrs": round(eva_shift_hrs, 2),
        "actual_sleep_hrs": round(actual_sleep_hrs, 2),
        "sleep_debt_72h": round(sleep_debt_72h, 2),
        "circadian_drift_hrs": round(abs(eva_shift_hrs), 2),
        "light_toxicity_score": round(light_toxicity, 2),
        "sleep_recovery_index": round(recovery_index, 3),
    }

if __name__ == "__main__":
    build_circadian_features()