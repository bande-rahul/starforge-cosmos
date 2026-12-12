import glob
import os
import pandas as pd

files = sorted(glob.glob("data/*.*"))
print("Files found in data/:", files)

for path in files:
    print("\n" + "=" * 60)
    print(f"FILE: {path}")
    print("=" * 60)
    if path.endswith(".csv"):
        df = pd.read_csv(path)
    elif path.endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
    else:
        print("Skipping non-tabular file.")
        continue

    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nColumns & Data Types:")
    print(df.dtypes)
    print("\nMissing Values:")
    print(df.isnull().sum()[df.isnull().sum() > 0])
    print("\nFirst 3 Rows:")
    print(df.head(3))
