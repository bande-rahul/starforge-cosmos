import json
import joblib
import numpy as np

with open("models/feature_columns.json", "r") as f:
    SCHEMA = json.load(f)

with open("models/metrics.json", "r") as f:
    METRICS = json.load(f)

MODEL = joblib.load("models/lgbm_model.joblib")
FEATURES = SCHEMA["features"]
ROLE_MAP = METRICS["role_mapping"]
LABEL_MAP = METRICS["label_mapping"]


def predict_fatigue(payload: dict) -> dict:
    """
    Converts a single astronaut telemetry dictionary into a 1x19 NumPy array,
    runs LightGBM inference, and returns JSON-serializable Python types.
    """
    row = []
    for feat in FEATURES:
        if feat not in payload:
            raise ValueError(f"Missing required feature: {feat}")
        val = payload[feat]
        if feat == "role" and isinstance(val, str):
            val = ROLE_MAP.get(val, 0)
        row.append(float(val))

    X_single = np.array([row], dtype=np.float64)
    probs = MODEL.predict(X_single)[0]
    pred_idx = int(np.argmax(probs))

    return {
        "predicted_risk_level": str(LABEL_MAP[str(pred_idx)]),
        "confidence": round(float(probs[pred_idx]), 4),
        "probabilities": {
            str(LABEL_MAP[str(i)]): round(float(probs[i]), 4)
            for i in range(len(probs))
        },
        "top_drivers": METRICS.get("top_features", {}),
    }
