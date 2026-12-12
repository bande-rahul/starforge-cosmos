import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed_features_50k.csv"
SCHEMA_PATH = BASE_DIR / "models" / "feature_columns.json"
MODEL_JOBLIB_PATH = BASE_DIR / "models" / "lgbm_model.joblib"
MODEL_TXT_PATH = BASE_DIR / "models" / "lgbm_model.txt"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"


def stratified_split_indices(y: np.ndarray, test_size: float = 0.2, seed: int = 42):
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for cls in np.unique(y):
        cls_indices = np.where(y == cls)[0]
        rng.shuffle(cls_indices)
        n_test = max(1, int(round(len(cls_indices) * test_size)))
        test_idx.append(cls_indices[:n_test])
        train_idx.append(cls_indices[n_test:])
    train_idx = np.concatenate(train_idx)
    test_idx = np.concatenate(test_idx)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx, test_idx


def stratified_kfold_indices(y: np.ndarray, n_splits: int = 5, seed: int = 42):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(n_splits)]
    for cls in np.unique(y):
        cls_indices = np.where(y == cls)[0]
        rng.shuffle(cls_indices)
        for i, idx in enumerate(cls_indices):
            folds[i % n_splits].append(idx)
    all_idx = np.arange(len(y))
    splits = []
    for k in range(n_splits):
        val_idx = np.array(folds[k], dtype=int)
        tr_mask = np.ones(len(y), dtype=bool)
        tr_mask[val_idx] = False
        tr_idx = all_idx[tr_mask]
        splits.append((tr_idx, val_idx))
    return splits


def compute_sample_weights(y: np.ndarray) -> np.ndarray:
    classes, counts = np.unique(y, return_counts=True)
    total = len(y)
    n_classes = len(classes)
    weight_map = {c: total / (n_classes * cnt) for c, cnt in zip(classes, counts)}
    return np.array([weight_map[val] for val in y], dtype=np.float64)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 3):
    accuracy = float(np.mean(y_true == y_pred))
    f1_per_class = []
    supports = []
    cm = np.zeros((num_classes, num_classes), dtype=int)

    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1

    for c in range(num_classes):
        tp = cm[c, c]
        fp = np.sum(cm[:, c]) - tp
        fn = np.sum(cm[c, :]) - tp
        support = int(np.sum(cm[c, :]))
        supports.append(support)
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        f1_per_class.append(f1)

    f1_macro = float(np.mean(f1_per_class))
    total_support = max(1, sum(supports))
    f1_weighted = float(sum(f * s for f, s in zip(f1_per_class, supports)) / total_support)
    return accuracy, f1_macro, f1_weighted, cm, f1_per_class


def main():
    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(f"Schema file not found: {SCHEMA_PATH}")
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}. Run ml/generate_50k_dataset.py first.")

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    features = schema["features"] if isinstance(schema, dict) else schema
    target_col = schema.get("target", "fatigue_risk_level") if isinstance(schema, dict) else "fatigue_risk_level"
    cat_mappings = schema.get("categorical_mappings", {}) if isinstance(schema, dict) else {}
    label_map = schema.get("label_mapping", {"0": "Low", "1": "Moderate", "2": "High"}) if isinstance(schema, dict) else {"0": "Low", "1": "Moderate", "2": "High"}

    df = pd.read_csv(DATA_PATH)

    # Encode any non-numeric feature columns (fixes 'role: str' dtype error)
    for col in features:
        if not pd.api.types.is_numeric_dtype(df[col]):
            col_map = cat_mappings.get(col, {})
            if col_map:
                norm_map = {str(k).strip().lower(): int(v) for k, v in col_map.items()}
                mapped = df[col].astype(str).str.strip().str.lower().map(norm_map)
                if mapped.isna().any():
                    uniques = sorted(df[col].astype(str).str.strip().unique().tolist())
                    fallback_map = {val: idx for idx, val in enumerate(uniques)}
                    mapped = df[col].astype(str).str.strip().map(fallback_map)
                df[col] = mapped.fillna(0).astype(int)
            else:
                uniques = sorted(df[col].astype(str).str.strip().unique().tolist())
                fallback_map = {val: idx for idx, val in enumerate(uniques)}
                df[col] = df[col].astype(str).str.strip().map(fallback_map).fillna(0).astype(int)

    if not pd.api.types.is_numeric_dtype(df[target_col]):
        inv_map = {str(v).strip().lower(): int(k) for k, v in label_map.items()}
        inv_map.update({"low": 0, "moderate": 1, "high": 2})
        df[target_col] = df[target_col].astype(str).str.strip().str.lower().map(inv_map).fillna(0).astype(int)

    X = df[features].astype(float).copy()
    y = df[target_col].astype(int).values
    num_classes = int(len(np.unique(y)))

    # 1. Stratified 80/20 Train/Test Split
    train_idx, test_idx = stratified_split_indices(y, test_size=0.20, seed=42)
    X_train, y_train = X.iloc[train_idx].reset_index(drop=True), y[train_idx]
    X_test, y_test = X.iloc[test_idx].reset_index(drop=True), y[test_idx]

    params = {
        "objective": "multiclass",
        "num_class": num_classes,
        "metric": "multi_logloss",
        "boosting_type": "gbdt",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 25,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "seed": 42,
        "verbose": -1,
    }
    num_boost_round = 300

    # 2. 5-Fold Stratified Cross-Validation on Training Split
    cv_accs, cv_f1_macros, cv_f1_weighteds = [], [], []
    for fold, (tr_i, val_i) in enumerate(stratified_kfold_indices(y_train, n_splits=5, seed=42), start=1):
        X_tr, y_tr = X_train.iloc[tr_i], y_train[tr_i]
        X_va, y_va = X_train.iloc[val_i], y_train[val_i]

        dtrain = lgb.Dataset(X_tr, label=y_tr, weight=compute_sample_weights(y_tr))
        booster = lgb.train(params, dtrain, num_boost_round=num_boost_round)

        val_probs = booster.predict(X_va)
        val_preds = np.argmax(val_probs, axis=1)
        acc, f1_m, f1_w, _, _ = compute_metrics(y_va, val_preds, num_classes=num_classes)
        cv_accs.append(acc)
        cv_f1_macros.append(f1_m)
        cv_f1_weighteds.append(f1_w)

    print("--- 5-Fold Stratified CV Results (Pure LightGBM + NumPy) ---")
    print(f"CV Accuracy:    {np.mean(cv_accs):.4f} +/- {np.std(cv_accs):.4f}")
    print(f"CV F1 Macro:    {np.mean(cv_f1_macros):.4f} +/- {np.std(cv_f1_macros):.4f}")
    print(f"CV F1 Weighted: {np.mean(cv_f1_weighteds):.4f} +/- {np.std(cv_f1_weighteds):.4f}")

    # 3. Train on Full Training Set & Evaluate on Holdout Test Set
    dtrain_full = lgb.Dataset(X_train, label=y_train, weight=compute_sample_weights(y_train))
    eval_booster = lgb.train(params, dtrain_full, num_boost_round=num_boost_round)

    test_probs = eval_booster.predict(X_test)
    test_preds = np.argmax(test_probs, axis=1)
    test_acc, test_f1_macro, test_f1_weighted, cm, f1_per_class = compute_metrics(
        y_test, test_preds, num_classes=num_classes
    )

    print("\n--- Holdout Test Set Evaluation (20% Holdout) ---")
    print(f"Test Accuracy:    {test_acc:.4f}")
    print(f"Test F1 Macro:    {test_f1_macro:.4f}")
    print(f"Test F1 Weighted: {test_f1_weighted:.4f}")
    print("Per-Class F1 (0=Low, 1=Moderate, 2=High):", [round(x, 4) for x in f1_per_class])
    print("Confusion Matrix:\n", cm)

    # 4. Refit Production Booster on 100% of Data & Export Artifacts
    dall = lgb.Dataset(X, label=y, weight=compute_sample_weights(y))
    prod_booster = lgb.train(params, dall, num_boost_round=num_boost_round)

    MODEL_JOBLIB_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(prod_booster, MODEL_JOBLIB_PATH)
    prod_booster.save_model(str(MODEL_TXT_PATH))

    gains = prod_booster.feature_importance(importance_type="gain")
    feat_imp = sorted(
        [{"feature": f, "gain": round(float(g), 2)} for f, g in zip(features, gains)],
        key=lambda x: x["gain"],
        reverse=True,
    )

    metrics_payload = {
        "model_type": "lightgbm.Booster",
        "dataset_file": DATA_PATH.name,
        "num_samples": int(len(df)),
        "num_features": int(len(features)),
        "cv_accuracy_mean": round(float(np.mean(cv_accs)), 4),
        "cv_f1_macro_mean": round(float(np.mean(cv_f1_macros)), 4),
        "cv_f1_weighted_mean": round(float(np.mean(cv_f1_weighteds)), 4),
        "test_accuracy": round(test_acc, 4),
        "test_f1_macro": round(test_f1_macro, 4),
        "test_f1_weighted": round(test_f1_weighted, 4),
        "per_class_f1": {
            "Low (0)": round(f1_per_class[0], 4),
            "Moderate (1)": round(f1_per_class[1], 4) if len(f1_per_class) > 1 else 0.0,
            "High (2)": round(f1_per_class[2], 4) if len(f1_per_class) > 2 else 0.0,
        },
        "confusion_matrix": cm.tolist(),
        "top_features_by_gain": feat_imp[:10],
        "params": params,
        "num_boost_round": num_boost_round,
    }

    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"\nSaved model to {MODEL_JOBLIB_PATH} and metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()