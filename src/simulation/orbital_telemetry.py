import numpy as np
import pandas as pd
from pathlib import Path

CREW_PROFILES = [
    {"astronaut_id": "CDR-01", "role": "Commander", "baseline_sleep_start": 23.0, "caffeine_sensitivity": 1.1},
    {"astronaut_id": "PLT-02", "role": "Pilot", "baseline_sleep_start": 23.5, "caffeine_sensitivity": 0.9},
    {"astronaut_id": "MS-03", "role": "Mission Specialist", "baseline_sleep_start": 22.5, "caffeine_sensitivity": 1.2},
    {"astronaut_id": "FE-04", "role": "Flight Engineer", "baseline_sleep_start": 0.0, "caffeine_sensitivity": 1.0},
]

def generate_raw_telemetry(days: int = 60, seed: int = 42) -> pd.DataFrame:
    """
    Simulates hourly orbital light cycles (16 sunrises/day), cabin environment,
    mission workload, and daily sleep outcomes for a 4-person crew.
    """
    rng = np.random.default_rng(seed)
    records = []
    start_time = pd.Timestamp("2026-06-01 00:00:00")

    for crew in CREW_PROFILES:
        aid = crew["astronaut_id"]
        base_start = crew["baseline_sleep_start"]
        caff_sens = crew["caffeine_sensitivity"]

        for day in range(days):
            is_eva_day = int(rng.random() < 0.18)
            is_alert_night = int(rng.random() < 0.10)

            schedule_shift = rng.uniform(1.5, 4.0) if is_eva_day else rng.normal(0.0, 0.4)
            actual_sleep_start = (base_start + schedule_shift) % 24.0

            cabin_co2_ppm = float(np.clip(rng.normal(3200 + (450 if is_eva_day else 0), 350), 2200, 4800))

            caffeine_mg = float(rng.choice([0, 100, 200, 300], p=[0.2, 0.4, 0.3, 0.1]))
            if is_eva_day:
                caffeine_mg += 100.0

            poor_light_hygiene = int(rng.random() < (0.45 if is_eva_day else 0.25))
            pre_sleep_lux = float(rng.uniform(180, 380) if poor_light_hygiene else rng.uniform(10, 45))
            blue_spectrum_ratio = float(rng.uniform(0.55, 0.85) if poor_light_hygiene else rng.uniform(0.10, 0.25))

            scheduled_sleep_hrs = 8.0
            sleep_penalty = (
                0.45 * abs(schedule_shift)
                + (0.9 if is_alert_night else 0.0)
                + (0.55 if poor_light_hygiene else 0.0)
                + max(0.0, (cabin_co2_ppm - 3000) / 2500.0)
                + (caffeine_mg / 600.0) * caff_sens
            )
            actual_sleep_hrs = float(np.clip(scheduled_sleep_hrs - sleep_penalty + rng.normal(0, 0.35), 4.0, 8.5))

            deep_sleep_pct = float(np.clip(21.0 - 1.4 * abs(schedule_shift) - (cabin_co2_ppm - 2500) / 600.0 + rng.normal(0, 1.5), 8.0, 26.0))
            rem_sleep_pct = float(np.clip(23.0 - 1.2 * abs(schedule_shift) - (0.01 * pre_sleep_lux) + rng.normal(0, 1.5), 9.0, 27.0))
            task_intensity = float(np.clip(rng.normal(8.2 if is_eva_day else 5.5, 1.0), 2.0, 10.0))

            for hour in range(24):
                ts = start_time + pd.Timedelta(days=day, hours=hour)
                orbital_phase = (hour % 1.5) / 1.5
                orbital_solar_lux = round(max(0.0, 10000.0 * np.sin(np.pi * orbital_phase)), 1)

                end_sleep = (actual_sleep_start + actual_sleep_hrs) % 24.0
                if actual_sleep_start < end_sleep:
                    is_sleeping = int(actual_sleep_start <= hour < end_sleep)
                else:
                    is_sleeping = int(hour >= actual_sleep_start or hour < end_sleep)

                cabin_lux = 5.0 if is_sleeping else (pre_sleep_lux if abs((hour - actual_sleep_start) % 24) >= 22 else 280.0)

                records.append({
                    "timestamp": ts,
                    "mission_day": day + 1,
                    "hour": hour,
                    "astronaut_id": aid,
                    "role": crew["role"],
                    "orbital_solar_lux": orbital_solar_lux,
                    "cabin_lux": round(cabin_lux, 1),
                    "blue_spectrum_ratio": round(blue_spectrum_ratio, 3),
                    "cabin_co2_ppm": round(cabin_co2_ppm, 1),
                    "is_eva_day": is_eva_day,
                    "is_alert_night": is_alert_night,
                    "task_intensity": round(task_intensity, 2),
                    "caffeine_mg": caffeine_mg,
                    "is_sleeping": is_sleeping,
                    "schedule_shift_hrs": round(schedule_shift, 2),
                    "scheduled_sleep_hrs": scheduled_sleep_hrs,
                    "actual_sleep_hrs": round(actual_sleep_hrs, 2),
                    "deep_sleep_pct": round(deep_sleep_pct, 2),
                    "rem_sleep_pct": round(rem_sleep_pct, 2),
                    "pre_sleep_lux": round(pre_sleep_lux, 1),
                })

    df = pd.DataFrame(records)
    output_path = Path("data/raw_telemetry.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[OK] Saved {len(df)} rows of raw orbital telemetry to {output_path}")
    return df

if __name__ == "__main__":
    generate_raw_telemetry(days=60)