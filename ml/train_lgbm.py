import json
import os
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb

with open("models/feature_columns.json", "r") as f:
    schema = json.load(f)

features = schema["features"]
target_col = schema.get("target") or schema.get("target_column") or "fatigue_risk_level"
dataset_path = schema.get("dataset") or schema.get("dataset_path") or "data/processed_features.csv"

df = pd.read_csv(dataset_path)

cat_maps = schema.get("categorical_mappings", {})
role_map = (
    cat_maps.get("role")
    or schema.get("role_mapping")
    or {r: idx for idx, r in enumerate(sorted(df["role"].unique()))}
)
df["role"] = df["role"].map(role_map).astype(int)

raw_label_map = schema.get("label_mapping") or schema.get("target_mapping")
if "inverse_label_mapping" in schema:
    inv_label_map = schema["inverse_label_mapping"]
    label_map = {str(v): k for k, v in inv_label_map.items()}
elif raw_label_map:
    first_key = next(iter(raw_label_map))
    if str(first_key).isdigit():
        label_map = {str(k): v for k, v in raw_label_map.items()}
        inv_label_map = {v: int(k) for k, v in label_map.items()}
    else:
        inv_label_map = {k: int(v) for k, v in raw_label_map.items()}
        label_map = {str(v): k for k, v in inv_label_map.items()}
else:
    classes = sorted(df[target_col].unique())
    inv_label_map = {lbl: idx for idx, lbl in enumerate(classes)}
    label_map = {str(idx): lbl for idx, lbl in enumerate(classes)}

num_classes = len(label_map)
X = df[features].to_numpy(dtype=np.float64)
y = df[target_col].map(inv_label_map).to_numpy(dtype=int)

rng = np.random.default_rng(42)
train_idx, test_idx = [], []
for cls in range(num_classes):
    cls_indices = np.where(y == cls)[0]
    rng.shuffle(cls_indices)
    split = max(1, int(len(cls_indices) * 0.20))
    test_idx.extend(cls_indices[:split])
    train_idx.extend(cls_indices[split:])

X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]

def compute_sample_weights(y_arr):
    counts = np.bincount(y_arr, minlength=num_classes)
    total = len(y_arr)
    class_weights = {c: total / (num_classes * max(1, counts[c])) for c in range(num_classes)}
    return np.array([class_weights[val] for val in y_arr], dtype=np.float64)

def macro_f1(y_true, y_pred):
    f1s = []
    for c in range(num_classes):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))

folds = [[] for _ in range(5)]
for cls in range(num_classes):
    cls_indices = np.where(y_train == cls)[0]
    rng.shuffle(cls_indices)
    for i, idx in enumerate(cls_indices):
        folds[i % 5].append(idx)

# Tuned hyperparameters for 240-row imbalanced tabular dataset
params = {
    "objective": "multiclass",
    "num_class": num_classes,
    "learning_rate": 0.05,
    "num_leaves": 7,
    "max_depth": 3,
    "min_child_samples": 4,
    "subsample": 0.85,
    "subsample_freq": 1,
    "colsample_bytree": 0.75,
    "reg_alpha": 0.2,
    "reg_lambda": 1.0,
    "random_state": 42,
    "verbose": -1,
}
NUM_ROUNDS = 70

cv_accs, cv_f1s = [], []
for f_idx in range(5):
    val_mask = np.zeros(len(y_train), dtype=bool)
    val_mask[folds[f_idx]] = True
    X_tr, y_tr = X_train[~val_mask], y_train[~val_mask]
    X_va, y_va = X_train[val_mask], y_train[val_mask]

    booster = lgb.train(
        params,
        lgb.Dataset(X_tr, label=y_tr, weight=compute_sample_weights(y_tr), feature_name=features),
        num_boost_round=NUM_ROUNDS,
    )
    preds = np.argmax(booster.predict(X_va), axis=1)
    cv_accs.append(float(np.mean(preds == y_va)))
    cv_f1s.append(macro_f1(y_va, preds))

cv_acc = float(np.mean(cv_accs))
cv_f1 = float(np.mean(cv_f1s))
print(f"Tuned 5-Fold CV Accuracy: {cv_acc:.4f} | CV Macro F1: {cv_f1:.4f}")

final_booster = lgb.train(
    params,
    lgb.Dataset(X_train, label=y_train, weight=compute_sample_weights(y_train), feature_name=features),
    num_boost_round=NUM_ROUNDS,
)

y_prob = final_booster.predict(X_test)
y_pred = np.argmax(y_prob, axis=1)

test_acc = float(np.mean(y_pred == y_test))
test_f1 = macro_f1(y_test, y_pred)

print(f"Tuned Holdout Test Accuracy: {test_acc:.4f} | Test Macro F1: {test_f1:.4f}")
print("\n--- Confusion Matrix (Rows=Actual, Cols=Predicted) ---")
cm = np.zeros((num_classes, num_classes), dtype=int)
for t, p in zip(y_test, y_pred):
    cm[t, p] += 1
print(cm)

importances = dict(zip(features, [int(x) for x in final_booster.feature_importance(importance_type="split")]))
sorted_imp = dict(sorted(importances.items(), key=lambda item: item[1], reverse=True))
print("\n--- Top 8 Feature Importances ---")
for k, v in list(sorted_imp.items())[:8]:
    print(f"  {k}: {v}")

os.makedirs("models", exist_ok=True)
joblib.dump(final_booster, "models/lgbm_model.joblib")
final_booster.save_model("models/lgbm_model.txt")

metrics_payload = {
    "model_type": "LightGBM_Booster_Tuned",
    "dataset_rows": int(len(df)),
    "num_features": len(features),
    "role_mapping": role_map,
    "label_mapping": label_map,
    "cv_5fold_accuracy": round(cv_acc, 4),
    "cv_5fold_f1_macro": round(cv_f1, 4),
    "test_accuracy": round(test_acc, 4),
    "test_f1_macro": round(test_f1, 4),
    "top_features": dict(list(sorted_imp.items())[:8]),
}

with open("models/metrics.json", "w") as f:
    json.dump(metrics_payload, f, indent=2)

print("\nUpdated models/lgbm_model.joblib and models/metrics.json successfully!")
