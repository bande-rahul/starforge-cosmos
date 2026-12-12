import json
import joblib
import numpy as np

with open("models/feature_columns.json", "r") as f:
    schema = json.load(f)

with open("models/metrics.json", "r") as f:
    metrics = json.load(f)

model = joblib.load("models/lgbm_model.joblib")
features = schema["features"]
role_map = metrics["role_mapping"]
label_map = metrics["label_mapping"]

# Simulated FastAPI POST /predict JSON payload (high circadian drift + sleep debt scenario)
sample_payload = {
    "role": "Commander",
    "mission_day": 14,
    "cabin_co2_ppm": 980.0,
    "is_eva_day": 1,
    "is_alert_night": 1,
    "task_intensity": 0.88,
    "caffeine_mg": 200.0,
    "schedule_shift_hrs": 3.5,
    "scheduled_sleep_hrs": 8.0,
    "actual_sleep_hrs": 5.1,
    "deep_sleep_pct": 12.5,
    "rem_sleep_pct": 15.0,
    "pre_sleep_lux": 240.0,
    "blue_spectrum_ratio": 0.72,
    "daily_sleep_deficit": 2.9,
    "sleep_debt_72h": 7.4,
    "circadian_drift_hrs": 3.2,
    "light_toxicity_score": 0.81,
    "sleep_recovery_index": 0.42,
}

row = []
for feat in features:
    val = sample_payload[feat]
    if feat == "role" and isinstance(val, str):
        val = role_map[val]
    row.append(float(val))

X_single = np.array([row], dtype=np.float64)
probs = model.predict(X_single)[0]
pred_idx = int(np.argmax(probs))

response = {
    "predicted_risk_level": str(label_map[str(pred_idx)]),
    "confidence": round(float(probs[pred_idx]), 4),
    "probabilities": {
        str(label_map[str(i)]): round(float(probs[i]), 4) for i in range(len(probs))
    },
}

print("JSON-Serialized Inference Output:")
print(json.dumps(response, indent=2))
