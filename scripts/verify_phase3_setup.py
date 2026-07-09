"""
Phase 3 - Step 1: Verify environment and existing files
Run this FIRST before anything else
"""

import sys
import os

print("=" * 60)
print("PHASE 3 SETUP VERIFICATION")
print("=" * 60)

# ── 1. Python version ──────────────────────────────────────────
print(f"\n[1] Python version: {sys.version}")
if sys.version_info.major == 3 and sys.version_info.minor == 12:
    print("    ✓ Python 3.12 confirmed")
else:
    print("    ⚠ Expected Python 3.12")

# ── 2. Required libraries ──────────────────────────────────────
print("\n[2] Checking libraries...")

libraries = {
    "pandas":        "pandas",
    "numpy":         "numpy",
    "sklearn":       "scikit-learn",
    "tensorflow":    "tensorflow",
    "matplotlib":    "matplotlib",
    "joblib":        "joblib",
}

all_ok = True
for import_name, display_name in libraries.items():
    try:
        mod = __import__(import_name)
        version = getattr(mod, "__version__", "unknown")
        print(f"    ✓ {display_name:<20} version: {version}")
    except ImportError:
        print(f"    ✗ {display_name:<20} NOT INSTALLED")
        all_ok = False

# ── 3. TensorFlow Lite runtime check ──────────────────────────
print("\n[3] Checking TFLite interpreter...")
try:
    import tensorflow as tf
    interpreter = tf.lite.Interpreter  # just check it exists
    print(f"    ✓ tf.lite.Interpreter available")
    print(f"    ✓ TensorFlow version: {tf.__version__}")
except Exception as e:
    print(f"    ✗ TFLite check failed: {e}")
    all_ok = False

# ── 4. Required files from Phase 2 ────────────────────────────
print("\n[4] Checking Phase 2 files...")

required_files = [
    "models/random_forest_model.pkl",
    "models/xgboost_model.pkl",
    "models/lightgbm_model.pkl",
    "models/BEST_MODEL_INFO.txt",
    "data/train_data.csv",
    "data/test_data.csv",
    "reports/model_comparison.md",
    "reports/feature_importance.txt",
]

for filepath in required_files:
    if os.path.exists(filepath):
        size_kb = os.path.getsize(filepath) / 1024
        print(f"    ✓ {filepath:<45} ({size_kb:.1f} KB)")
    else:
        print(f"    ✗ MISSING: {filepath}")
        all_ok = False

# ── 5. Required directories ────────────────────────────────────
print("\n[5] Checking / creating directories...")

required_dirs = ["models", "data", "reports", "scripts"]
for d in required_dirs:
    os.makedirs(d, exist_ok=True)
    print(f"    ✓ {d}/")

# ── 6. Quick data check ────────────────────────────────────────
print("\n[6] Quick data sanity check...")

try:
    import pandas as pd

    FEATURES = [
        "voltage_mean", "voltage_max", "voltage_min", "voltage_range",
        "voltage_std", "current_mean", "current_std", "temp_mean",
        "temp_max", "voltage_drop_rate", "discharge_duration",
        "voltage_skew", "temp_rise",
    ]
    TARGET = "soh"
    BANNED  = ["capacity_ah", "current_integral"]

    train = pd.read_csv("data/train_data.csv")
    test  = pd.read_csv("data/test_data.csv")

    print(f"    ✓ train_data.csv  rows: {len(train)}, cols: {len(train.columns)}")
    print(f"    ✓ test_data.csv   rows: {len(test)},  cols: {len(test.columns)}")

    # feature check
    missing = [f for f in FEATURES if f not in train.columns]
    if missing:
        print(f"    ✗ Missing features in train: {missing}")
        all_ok = False
    else:
        print(f"    ✓ All 13 features present in train")

    if TARGET not in train.columns:
        print(f"    ✗ Target '{TARGET}' missing from train")
        all_ok = False
    else:
        print(f"    ✓ Target '{TARGET}' present")
        print(f"      SOH range (train): "
              f"{train[TARGET].min():.2f} – {train[TARGET].max():.2f}")
        print(f"      SOH range (test):  "
              f"{test[TARGET].min():.2f}  – {test[TARGET].max():.2f}")

    # leakage check
    leaked = [b for b in BANNED if b in train.columns]
    if leaked:
        print(f"    ✗ LEAKAGE COLUMNS FOUND: {leaked}  ← must be removed!")
        all_ok = False
    else:
        print(f"    ✓ No leakage columns detected")

    # NaN check
    nan_train = train[FEATURES + [TARGET]].isna().sum().sum()
    nan_test  = test[FEATURES  + [TARGET]].isna().sum().sum()
    if nan_train + nan_test > 0:
        print(f"    ⚠ NaN values found — train:{nan_train}, test:{nan_test}")
    else:
        print(f"    ✓ No NaN values in features or target")

except Exception as e:
    print(f"    ✗ Data check failed: {e}")
    all_ok = False

# ── 7. Final verdict ───────────────────────────────────────────
print("\n" + "=" * 60)
if all_ok:
    print("✅ ALL CHECKS PASSED — Ready for Phase 3 Step 2")
else:
    print("❌ SOME CHECKS FAILED — Fix issues above before continuing")
print("=" * 60)