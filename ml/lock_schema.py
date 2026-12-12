import json
import os
import pandas as pd

os.makedirs("models", exist_ok=True)
df = pd.read_csv("data/processed_features.csv")

print("--- All Columns ---")
print(list(df.columns))

# 1. Inspect target distribution & potential leakage columns
target_col = "fatigue_risk_level" if "fatigue_risk_level" in df.columns else df.columns[-1]
print(f"\n--- {target_col} Value Counts ---")
print(df[target_col].value_counts(dropna=False))

leakage_candidates = [c for c in ["readiness_score", "next_day_readiness_score", "cognitive_readiness_score"] if c in df.columns]
if leakage_candidates and target_col in df.columns:
    print(f"\n--- Check Score Ranges by {target_col} ---")
    print(df.groupby(target_col)[leakage_candidates].agg(["min", "max", "mean"]))

# 2. Deterministic categorical mapping (e.g., 'role')
role_mapping = {}
if "role" in df.columns:
    unique_roles = sorted(df["role"].dropna().unique().tolist())
    role_mapping = {val: idx for idx, val in enumerate(unique_roles)}
    print("\n--- Deterministic 'role' Mapping ---")
    print(role_mapping)

# 3. Exclude IDs, timestamps, target, and direct leakage columns from input features
exclude_cols = {
    target_col,
    "astronaut_id",
    "crew_id",
    "user_id",
    "timestamp",
    "date",
    "next_day_readiness_score",
}
# If fatigue_risk_level is derived from readiness_score, keep readiness_score out of classification features to avoid leakage
if target_col == "fatigue_risk_level" and "readiness_score" in df.columns:
    exclude_cols.add("readiness_score")

feature_columns = [c for c in df.columns if c not in exclude_cols]

schema = {
    "features": feature_columns,
    "target": target_col,
    "categorical_mappings": {
        "role": role_mapping
    } if role_mapping else {},
    "excluded_columns": sorted(list(exclude_cols)),
}

with open("models/feature_columns.json", "w", encoding="utf-8") as f:
    json.dump(schema, f, indent=2)

print("\n--- Locked Input Features ---")
print(feature_columns)
print("\nSaved models/feature_columns.json successfully!")
