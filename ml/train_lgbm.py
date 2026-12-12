"""
Train and validate LightGBM Fatigue Classifier and 12-Hour Horizon-Aware Forecaster.
Uses astronaut-grouped & chronological splits to prevent data leakage.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.feature_engineering import (
    FEATURE_COLUMNS,
    LABEL_MAPPING,
    ROLE_MAPPING,
    SCHEMA_VERSION,
    get_schema_metadata,
)

DATA_PATH = BASE_DIR / "data" / "processed_features_50k.csv"
SCHEMA_PATH = BASE_DIR / "models" / "feature_columns.json"
MODEL_JOBLIB_PATH = BASE_DIR / "models" / "lgbm_model.joblib"
MODEL_TXT_PATH = BASE_DIR / "models" / "lgbm_model.txt"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"
FORECAST_MODEL_PATH = BASE_DIR / "models" / "forecast_model.joblib"
FORECAST_METRICS_PATH = BASE_DIR / "models" / "forecast_metrics.json"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}. Run ml/generate_50k_dataset.py first.")

    df = pd.read_csv(DATA_PATH)
    astronauts = sorted(df["astronaut_id"].unique().tolist())
    n_astro = len(astronauts)
    # Astronaut-grouped split: 70% train, 15% val, 15% untouched test
    n_train = int(n_astro * 0.70)
    n_val = int(n_astro * 0.15)
    train_astros = set(astronauts[:n_train])
    val_astros = set(astronauts[n_train : n_train + n_val])
    test_astros = set(astronauts[n_train + n_val :])

    train_df = df[df["astronaut_id"].isin(train_astros)].copy()
    val_df = df[df["astronaut_id"].isin(val_astros)].copy()
    test_df = df[df["astronaut_id"].isin(test_astros)].copy()

    # ---------------------------------------------------------
    # 1. Train 3-Class Fatigue Classifier
    # ---------------------------------------------------------
    X_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_train = train_df["fatigue_risk_level"].to_numpy(dtype=int)
    X_val = val_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_val = val_df["fatigue_risk_level"].to_numpy(dtype=int)
    X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_test = test_df["fatigue_risk_level"].to_numpy(dtype=int)

    classes, counts = np.unique(y_train, return_counts=True)
    w_map = {c: len(y_train) / (len(classes) * cnt) for c, cnt in zip(classes, counts)}
    w_train = np.array([w_map[v] for v in y_train], dtype=np.float64)

    clf_params = {
        "objective": "multiclass",
        "num_class": 3,
        "metric": "multi_logloss",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 6,
        "min_child_samples": 30,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.2,
        "reg_lambda": 1.0,
        "seed": 42,
        "verbose": -1,
    }

    dtrain = lgb.Dataset(X_train, label=y_train, feature_name=FEATURE_COLUMNS)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain, feature_name=FEATURE_COLUMNS)

    clf_booster = lgb.train(
        clf_params,
        dtrain,
        num_boost_round=500,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )

    test_probs = clf_booster.predict(X_test)
    test_preds = np.argmax(test_probs, axis=1)

    # Majority-class baseline
    majority_cls = int(np.bincount(y_train).argmax())
    baseline_preds = np.full_like(y_test, majority_cls)
    baseline_acc = float(np.mean(y_test == baseline_preds))

    acc = float(np.mean(y_test == test_preds))
    cm_arr = np.zeros((3, 3), dtype=int)
    for t, p in zip(y_test, test_preds):
        cm_arr[t, p] += 1
    cm = cm_arr.tolist()
    precs, recs, f1s, supports = [], [], [], []
    for c in range(3):
        tp = cm_arr[c, c]
        fp = int(np.sum(cm_arr[:, c]) - tp)
        fn = int(np.sum(cm_arr[c, :]) - tp)
        sup = int(np.sum(cm_arr[c, :]))
        supports.append(sup)
        p_c = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r_c = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f_c = (2 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0 else 0.0
        precs.append(p_c)
        recs.append(r_c)
        f1s.append(f_c)
    prec_macro = float(np.mean(precs))
    rec_macro = float(np.mean(recs))
    f1_macro = float(np.mean(f1s))
    f1_weighted = float(sum(f * s for f, s in zip(f1s, supports)) / max(1, sum(supports)))
    per_class_rec = recs

    gains = clf_booster.feature_importance(importance_type="gain")
    top_features = sorted(
        [{"feature": f, "gain": round(float(g), 2)} for f, g in zip(FEATURE_COLUMNS, gains)],
        key=lambda x: x["gain"],
        reverse=True,
    )

    clf_metrics = {
        "schema_version": SCHEMA_VERSION,
        "model_type": "lightgbm.Booster",
        "dataset_type": "synthetic_astronaut_telemetry",
        "split_strategy": "astronaut_grouped_70_15_15",
        "num_samples": len(df),
        "num_features": len(FEATURE_COLUMNS),
        "test_accuracy": round(acc, 4),
        "majority_baseline_accuracy": round(baseline_acc, 4),
        "test_precision_macro": round(prec_macro, 4),
        "test_recall_macro": round(rec_macro, 4),
        "test_f1_macro": round(f1_macro, 4),
        "test_f1_weighted": round(f1_weighted, 4),
        "per_class_recall": {
            "Low (0)": round(float(per_class_rec[0]), 4),
            "Moderate (1)": round(float(per_class_rec[1]), 4),
            "High (2)": round(float(per_class_rec[2]), 4),
        },
        "high_fatigue_recall": round(float(per_class_rec[2]), 4),
        "confusion_matrix": cm,
        "top_features_by_gain": top_features[:10],
        "top_features": {item["feature"]: item["gain"] for item in top_features[:8]},
        "role_mapping": ROLE_MAPPING,
        "label_mapping": LABEL_MAPPING,
    }

    joblib.dump(clf_booster, MODEL_JOBLIB_PATH)
    clf_booster.save_model(str(MODEL_TXT_PATH))
    METRICS_PATH.write_text(json.dumps(clf_metrics, indent=2), encoding="utf-8")
    SCHEMA_PATH.write_text(json.dumps(get_schema_metadata(), indent=2), encoding="utf-8")

    print(f"Classifier Test Accuracy: {acc:.4f} (Majority Baseline: {baseline_acc:.4f}) | Macro F1: {f1_macro:.4f} | High-Fatigue Recall: {per_class_rec[2]:.4f}")

    # ---------------------------------------------------------
    # 2. Train Horizon-Aware 12-Hour Forecasting Model
    # ---------------------------------------------------------
    def build_horizon_frame(sub_df: pd.DataFrame):
        frames = []
        for h in range(1, 13):
            target_col = f"target_readiness_h{h}"
            valid = sub_df.dropna(subset=[target_col]).copy()
            X_h = valid[FEATURE_COLUMNS].copy()
            X_h["horizon_hour"] = float(h)
            X_h["target"] = valid[target_col].to_numpy(dtype=np.float64)
            X_h["persistence"] = valid["readiness_score"].to_numpy(dtype=np.float64)
            frames.append(X_h)
        combined = pd.concat(frames, ignore_index=True)
        feat_cols = FEATURE_COLUMNS + ["horizon_hour"]
        return (
            combined[feat_cols].to_numpy(dtype=np.float64),
            combined["target"].to_numpy(dtype=np.float64),
            combined["horizon_hour"].to_numpy(dtype=int),
            combined["persistence"].to_numpy(dtype=np.float64),
        )

    Xf_train, yf_train, _, _ = build_horizon_frame(train_df)
    Xf_val, yf_val, _, _ = build_horizon_frame(val_df)
    Xf_test, yf_test, hf_test, pers_test = build_horizon_frame(test_df)

    reg_params = {
        "objective": "regression",
        "metric": "rmse",
        "boosting_type": "gbdt",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 30,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "seed": 42,
        "verbose": -1,
    }

    f_names = FEATURE_COLUMNS + ["horizon_hour"]
    df_tr = lgb.Dataset(Xf_train, label=yf_train, feature_name=f_names)
    df_va = lgb.Dataset(Xf_val, label=yf_val, reference=df_tr, feature_name=f_names)

    reg_booster = lgb.train(
        reg_params,
        df_tr,
        num_boost_round=500,
        valid_sets=[df_va],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )

    yf_pred = np.clip(reg_booster.predict(Xf_test), 0.0, 100.0)
    mae = float(np.mean(np.abs(yf_test - yf_pred)))
    rmse = float(np.sqrt(np.mean((yf_test - yf_pred) ** 2)))
    ss_res = float(np.sum((yf_test - yf_pred) ** 2))
    ss_tot = float(np.sum((yf_test - np.mean(yf_test)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    pers_mae = float(np.mean(np.abs(yf_test - pers_test)))
    pers_rmse = float(np.sqrt(np.mean((yf_test - pers_test) ** 2)))

    per_horizon = {}
    for h in range(1, 13):
        mask = hf_test == h
        per_horizon[f"h+{h}"] = {
            "mae": round(float(np.mean(np.abs(yf_test[mask] - yf_pred[mask]))), 3),
            "rmse": round(float(np.sqrt(np.mean((yf_test[mask] - yf_pred[mask]) ** 2))), 3),
        }

    forecast_metrics = {
        "schema_version": SCHEMA_VERSION,
        "model_type": "lightgbm.Booster (horizon-aware regression)",
        "test_mae": round(mae, 3),
        "test_rmse": round(rmse, 3),
        "test_r2": round(r2, 4),
        "persistence_baseline_mae": round(pers_mae, 3),
        "persistence_baseline_rmse": round(pers_rmse, 3),
        "per_horizon_metrics": per_horizon,
    }

    joblib.dump(reg_booster, FORECAST_MODEL_PATH)
    FORECAST_METRICS_PATH.write_text(json.dumps(forecast_metrics, indent=2), encoding="utf-8")
    print(f"Forecaster Test MAE: {mae:.3f} (Persistence MAE: {pers_mae:.3f}) | RMSE: {rmse:.3f} | R2: {r2:.4f}")


if __name__ == "__main__":
    main()
