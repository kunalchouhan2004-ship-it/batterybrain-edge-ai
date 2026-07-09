"""
Phase 3 - Fix: Remove leakage columns from train and test CSV files
Removes: capacity_ah, current_integral
"""

import pandas as pd
import os

print("=" * 60)
print("FIXING LEAKAGE COLUMNS IN CSV FILES")
print("=" * 60)

LEAKAGE_COLS = ["capacity_ah", "current_integral"]

FEATURES = [
    "voltage_mean", "voltage_max", "voltage_min", "voltage_range",
    "voltage_std", "current_mean", "current_std", "temp_mean",
    "temp_max", "voltage_drop_rate", "discharge_duration",
    "voltage_skew", "temp_rise",
]
TARGET = "soh"

# ── Process train and test files ───────────────────────────────
for filename in ["data/train_data.csv", "data/test_data.csv"]:

    print(f"\nProcessing: {filename}")

    df = pd.read_csv(filename)
    print(f"  Before — rows: {len(df)}, cols: {list(df.columns)}")

    # Find which leakage cols actually exist
    found = [c for c in LEAKAGE_COLS if c in df.columns]
    if found:
        df = df.drop(columns=found)
        print(f"  Removed columns: {found}")
    else:
        print(f"  No leakage columns found — nothing to remove")

    print(f"  After  — rows: {len(df)}, cols: {list(df.columns)}")

    # Verify required columns still present
    missing_features = [f for f in FEATURES if f not in df.columns]
    if missing_features:
        print(f"  ✗ ERROR — Missing features after removal: {missing_features}")
    else:
        print(f"  ✓ All 13 features present")

    if TARGET not in df.columns:
        print(f"  ✗ ERROR — Target '{TARGET}' missing!")
    else:
        print(f"  ✓ Target '{TARGET}' present")

    # Save back to same file
    df.to_csv(filename, index=False)
    size_kb = os.path.getsize(filename) / 1024
    print(f"  ✓ Saved: {filename} ({size_kb:.1f} KB)")

print("\n" + "=" * 60)
print("Done. Now re-run verify_phase3_setup.py to confirm.")
print("=" * 60)