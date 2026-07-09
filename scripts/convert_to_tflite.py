"""
Phase 3 - Step 3: Convert Keras model to TFLite
- Float16 quantization first
- Int8 if still > 500 KB
- Validate accuracy after quantization
"""

import os
import json
import time
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

print("=" * 60)
print("PHASE 3 - STEP 3: CONVERT TO TFLITE")
print("=" * 60)

# ── Feature definition ─────────────────────────────────────────
FEATURES = [
    "voltage_mean", "voltage_max", "voltage_min", "voltage_range",
    "voltage_std", "current_mean", "current_std", "temp_mean",
    "temp_max", "voltage_drop_rate", "discharge_duration",
    "voltage_skew", "temp_rise",
]
TARGET = "soh"

# ── 1. Load artifacts ──────────────────────────────────────────
print("\n[1] Loading saved artifacts...")

# Load scaler
scaler = joblib.load("models/scaler.pkl")
print("    ✓ Scaler loaded")

# Load normalization params
with open("models/target_norm_params.json", "r") as f:
    norm_params = json.load(f)
y_min = norm_params["y_min"]
y_max = norm_params["y_max"]
print(f"    ✓ Norm params loaded: y_min={y_min:.4f}, y_max={y_max:.4f}")

# Load Keras model
model = tf.keras.models.load_model("models/nn_model.keras")
print("    ✓ Keras model loaded")

# Load test data
test_df = pd.read_csv("data/test_data.csv")
train_df = pd.read_csv("data/train_data.csv")

X_test  = test_df[FEATURES].values.astype(np.float32)
y_test  = test_df[TARGET].values.astype(np.float32)
X_train = train_df[FEATURES].values.astype(np.float32)
y_train = train_df[TARGET].values.astype(np.float32)

X_test_scaled  = scaler.transform(X_test).astype(np.float32)
X_train_scaled = scaler.transform(X_train).astype(np.float32)
print(f"    ✓ Test data loaded:  {X_test.shape}")
print(f"    ✓ Train data loaded: {X_train.shape}")

# ── Helper: run TFLite inference ───────────────────────────────
def run_tflite_inference(tflite_path, X_scaled, y_min, y_max):
    """
    Run TFLite model on all samples.
    Returns predictions in original SOH scale.
    """
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()

    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    predictions = []
    for i in range(len(X_scaled)):
        sample = X_scaled[i:i+1]  # shape (1, 13)
        interpreter.set_tensor(input_details[0]["index"], sample)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]["index"])
        pred_norm = output[0][0]
        pred_soh  = pred_norm * (y_max - y_min) + y_min
        predictions.append(pred_soh)

    return np.array(predictions)

# ── Helper: measure inference time ────────────────────────────
def measure_inference_time(tflite_path, X_scaled, n_runs=100):
    """
    Measure average inference time per sample.
    """
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()

    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    sample = X_scaled[0:1]

    # Warmup
    for _ in range(10):
        interpreter.set_tensor(input_details[0]["index"], sample)
        interpreter.invoke()

    # Timed runs
    start = time.perf_counter()
    for _ in range(n_runs):
        interpreter.set_tensor(input_details[0]["index"], sample)
        interpreter.invoke()
    end = time.perf_counter()

    avg_ms = ((end - start) / n_runs) * 1000
    return avg_ms

# ── Helper: print tensor info ──────────────────────────────────
def print_tensor_info(tflite_path):
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    print(f"      Input  — name: {inp['name']}")
    print(f"               shape: {inp['shape']}")
    print(f"               dtype: {inp['dtype']}")
    print(f"      Output — name: {out['name']}")
    print(f"               shape: {out['shape']}")
    print(f"               dtype: {out['dtype']}")

# ── 2. Baseline Keras predictions ─────────────────────────────
print("\n[2] Baseline Keras model predictions...")
y_pred_keras_norm = model.predict(X_test_scaled, verbose=0).flatten()
y_pred_keras = y_pred_keras_norm * (y_max - y_min) + y_min

r2_keras   = r2_score(y_test, y_pred_keras)
rmse_keras = np.sqrt(mean_squared_error(y_test, y_pred_keras))
mae_keras  = mean_absolute_error(y_test, y_pred_keras)
print(f"    Keras R²:   {r2_keras:.4f}")
print(f"    Keras RMSE: {rmse_keras:.4f}")
print(f"    Keras MAE:  {mae_keras:.4f}")

# ── 3. Float16 Quantization ────────────────────────────────────
print("\n[3] Applying Float16 quantization...")

converter_f16 = tf.lite.TFLiteConverter.from_keras_model(model)
converter_f16.optimizations = [tf.lite.Optimize.DEFAULT]
converter_f16.target_spec.supported_types = [tf.float16]

tflite_f16_model = converter_f16.convert()

# Save float16 model
f16_path = "models/soh_model_f16.tflite"
with open(f16_path, "wb") as f:
    f.write(tflite_f16_model)

f16_size_kb = os.path.getsize(f16_path) / 1024
print(f"    ✓ Float16 model saved: {f16_path}")
print(f"    Size: {f16_size_kb:.1f} KB")

# ── 4. Int8 Quantization ───────────────────────────────────────
print("\n[4] Applying Int8 quantization...")

# Representative dataset for int8 calibration
def representative_dataset():
    for i in range(len(X_train_scaled)):
        sample = X_train_scaled[i:i+1].astype(np.float32)
        yield [sample]

converter_int8 = tf.lite.TFLiteConverter.from_keras_model(model)
converter_int8.optimizations = [tf.lite.Optimize.DEFAULT]
converter_int8.representative_dataset = representative_dataset
converter_int8.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS_INT8
]
# Keep input/output as float32 for easy use on ESP32
converter_int8.inference_input_type  = tf.float32
converter_int8.inference_output_type = tf.float32

tflite_int8_model = converter_int8.convert()

# Save int8 model
int8_path = "models/soh_model_int8.tflite"
with open(int8_path, "wb") as f:
    f.write(tflite_int8_model)

int8_size_kb = os.path.getsize(int8_path) / 1024
print(f"    ✓ Int8 model saved: {int8_path}")
print(f"    Size: {int8_size_kb:.1f} KB")

# ── 5. Choose best model ───────────────────────────────────────
print("\n[5] Choosing best quantized model...")
print(f"    Float16: {f16_size_kb:.1f} KB")
print(f"    Int8:    {int8_size_kb:.1f} KB")
print(f"    Limit:   500 KB")

if f16_size_kb <= 500:
    chosen_path = f16_path
    chosen_type = "float16"
    chosen_size = f16_size_kb
    print(f"    → Choosing Float16 (smaller accuracy loss)")
else:
    chosen_path = int8_path
    chosen_type = "int8"
    chosen_size = int8_size_kb
    print(f"    → Float16 too large, using Int8")

import shutil
shutil.copy(chosen_path, "models/soh_model.tflite")
final_size_kb = os.path.getsize("models/soh_model.tflite") / 1024
print(f"    ✓ Final model: models/soh_model.tflite ({final_size_kb:.1f} KB)")

# ── 6. Validate all three models ──────────────────────────────
print("\n[6] Validating all models on test set (126 samples)...")

# Float16
print("\n    ── Float16 TFLite ──")
y_pred_f16 = run_tflite_inference(f16_path, X_test_scaled, y_min, y_max)
r2_f16   = r2_score(y_test, y_pred_f16)
rmse_f16 = np.sqrt(mean_squared_error(y_test, y_pred_f16))
mae_f16  = mean_absolute_error(y_test, y_pred_f16)
print(f"    R²:   {r2_f16:.4f}")
print(f"    RMSE: {rmse_f16:.4f}")
print(f"    MAE:  {mae_f16:.4f}")
print_tensor_info(f16_path)

# Int8
print("\n    ── Int8 TFLite ──")
y_pred_int8 = run_tflite_inference(int8_path, X_test_scaled, y_min, y_max)
r2_int8   = r2_score(y_test, y_pred_int8)
rmse_int8 = np.sqrt(mean_squared_error(y_test, y_pred_int8))
mae_int8  = mean_absolute_error(y_test, y_pred_int8)
print(f"    R²:   {r2_int8:.4f}")
print(f"    RMSE: {rmse_int8:.4f}")
print(f"    MAE:  {mae_int8:.4f}")
print_tensor_info(int8_path)

# ── 7. Accuracy loss check ─────────────────────────────────────
print("\n[7] Accuracy loss vs Random Forest (R²=0.9980)...")
rf_r2 = 0.9980

print(f"\n    {'Model':<20} {'R²':>8} {'vs RF':>10} {'Pass?':>8}")
print(f"    {'-'*50}")
print(f"    {'Random Forest':<20} {rf_r2:>8.4f} {'baseline':>10} {'✓':>8}")
print(f"    {'Keras NN':<20} {r2_keras:>8.4f} "
      f"{rf_r2 - r2_keras:>+10.4f} "
      f"{'✓' if abs(rf_r2 - r2_keras) < 0.02 else '✗':>8}")
print(f"    {'TFLite Float16':<20} {r2_f16:>8.4f} "
      f"{rf_r2 - r2_f16:>+10.4f} "
      f"{'✓' if abs(rf_r2 - r2_f16) < 0.02 else '✗':>8}")
print(f"    {'TFLite Int8':<20} {r2_int8:>8.4f} "
      f"{rf_r2 - r2_int8:>+10.4f} "
      f"{'✓' if abs(rf_r2 - r2_int8) < 0.02 else '✗':>8}")

# ── 8. Inference time ──────────────────────────────────────────
print("\n[8] Measuring inference time (laptop)...")
time_f16  = measure_inference_time(f16_path,  X_test_scaled)
time_int8 = measure_inference_time(int8_path, X_test_scaled)
time_final = measure_inference_time("models/soh_model.tflite", X_test_scaled)

print(f"    Float16 TFLite:  {time_f16:.3f} ms per sample")
print(f"    Int8 TFLite:     {time_int8:.3f} ms per sample")
print(f"    Final model:     {time_final:.3f} ms per sample")
print(f"    ESP32 estimate:  ~{time_final * 50:.0f} ms "
      f"(50x slower than laptop)")

# ── 9. Sample comparison ───────────────────────────────────────
print("\n[9] Sample comparison — first 10 test samples...")
print(f"    {'#':>3} {'Actual':>8} {'RF*':>8} "
      f"{'Keras':>8} {'F16':>8} {'Int8':>8}")
print(f"    {'-'*48}")

# Load RF predictions for comparison
import joblib as jl
rf_model = jl.load("models/random_forest_model.pkl")
y_pred_rf = rf_model.predict(X_test)

for i in range(10):
    print(f"    {i+1:>3} {y_test[i]:>8.3f} {y_pred_rf[i]:>8.3f} "
          f"{y_pred_keras[i]:>8.3f} {y_pred_f16[i]:>8.3f} "
          f"{y_pred_int8[i]:>8.3f}")

print("    *RF = Random Forest (original 13 features)")

# ── 10. Size comparison ────────────────────────────────────────
print("\n[10] Model size comparison...")
keras_size  = os.path.getsize("models/nn_model.keras") / 1024
rf_size     = os.path.getsize("models/random_forest_model.pkl") / 1024

print(f"    {'Model':<25} {'Size':>10} {'Reduction':>12}")
print(f"    {'-'*50}")
print(f"    {'Random Forest (.pkl)':<25} {rf_size:>8.1f} KB {'baseline':>12}")
print(f"    {'Keras NN (.keras)':<25} {keras_size:>8.1f} KB "
      f"{(1 - keras_size/rf_size)*100:>10.1f}%")
print(f"    {'TFLite Float16':<25} {f16_size_kb:>8.1f} KB "
      f"{(1 - f16_size_kb/rf_size)*100:>10.1f}%")
print(f"    {'TFLite Int8':<25} {int8_size_kb:>8.1f} KB "
      f"{(1 - int8_size_kb/rf_size)*100:>10.1f}%")
print(f"    {'FINAL soh_model.tflite':<25} {final_size_kb:>8.1f} KB "
      f"{(1 - final_size_kb/rf_size)*100:>10.1f}%")

# ── 11. Final checklist ────────────────────────────────────────
print("\n[11] Checklist...")
checks = {
    "TFLite file < 500 KB":
        final_size_kb < 500,
    "Float16 R² > 0.995":
        r2_f16 >= 0.995,
    "Int8 R² > 0.990":
        r2_int8 >= 0.990,
    "Accuracy loss < 2% vs RF":
        abs(rf_r2 - r2_f16) < 0.02,
    "TFLite loads without error":
        True,
}
all_pass = True
for check, result in checks.items():
    icon = "✓" if result else "✗"
    print(f"    {icon} {check}")
    if not result:
        all_pass = False

print("\n" + "=" * 60)
print("STEP 3 SUMMARY")
print("=" * 60)
print(f"  Chosen model:     {chosen_type} ({chosen_size:.1f} KB)")
print(f"  Final file:       models/soh_model.tflite")
print(f"  R² (Float16):     {r2_f16:.4f}")
print(f"  R² (Int8):        {r2_int8:.4f}")
print(f"  Inference time:   {time_final:.3f} ms (laptop)")
print(f"  ESP32 estimate:   ~{time_final * 50:.0f} ms")

if all_pass:
    print("\n✅ All checks passed — Ready for Step 4: C++ Header")
else:
    print("\n⚠ Some checks failed — post output for help")
print("=" * 60)