"""
Phase 3 - Step 2b: Improved Neural Network
Fixes:
  - Remove Dropout (too aggressive for 503 samples)
  - Add L2 regularization instead
  - Deeper network with residual-style connections
  - Better learning rate schedule
  - Normalize target (SOH) for stable training
Target: R² > 0.995
"""

import os
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

print("=" * 60)
print("PHASE 3 - STEP 2b: IMPROVED NEURAL NETWORK")
print("=" * 60)

# ── Feature definition ─────────────────────────────────────────
FEATURES = [
    "voltage_mean", "voltage_max", "voltage_min", "voltage_range",
    "voltage_std", "current_mean", "current_std", "temp_mean",
    "temp_max", "voltage_drop_rate", "discharge_duration",
    "voltage_skew", "temp_rise",
]
TARGET = "soh"

# ── 1. Load data ───────────────────────────────────────────────
print("\n[1] Loading data...")
train_df = pd.read_csv("data/train_data.csv")
test_df  = pd.read_csv("data/test_data.csv")

X_train = train_df[FEATURES].values.astype(np.float32)
y_train = train_df[TARGET].values.astype(np.float32)
X_test  = test_df[FEATURES].values.astype(np.float32)
y_test  = test_df[TARGET].values.astype(np.float32)

print(f"    Train: {X_train.shape}, Test: {X_test.shape}")
print(f"    SOH train range: {y_train.min():.2f} – {y_train.max():.2f}")
print(f"    SOH test  range: {y_test.min():.2f}  – {y_test.max():.2f}")

# ── 2. Scale features ──────────────────────────────────────────
print("\n[2] Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
X_test_scaled  = scaler.transform(X_test).astype(np.float32)

# Normalize target to [0, 1] range for stable training
y_min = y_train.min()
y_max = y_train.max()
y_train_norm = (y_train - y_min) / (y_max - y_min)
y_test_norm  = (y_test  - y_min) / (y_max - y_min)

print(f"    Feature scaling: StandardScaler")
print(f"    Target normalization: [{y_min:.2f}, {y_max:.2f}] → [0, 1]")

# Save scaler (overwrite previous)
joblib.dump(scaler, "models/scaler.pkl")

# Save target normalization params
norm_params = {"y_min": float(y_min), "y_max": float(y_max)}
import json
with open("models/target_norm_params.json", "w") as f:
    json.dump(norm_params, f, indent=2)

print(f"    ✓ Scaler saved:     models/scaler.pkl")
print(f"    ✓ Norm params saved: models/target_norm_params.json")
print(f"      y_min={y_min:.4f}, y_max={y_max:.4f}")

# ── 3. Build improved model ────────────────────────────────────
print("\n[3] Building improved Neural Network...")

# Architecture reasoning:
#   - No Dropout: dataset too small (503 samples), causes instability
#   - L2 regularization: gentle weight penalty instead
#   - Wider layers: more capacity to capture non-linear patterns
#   - Normalized output: sigmoid output mapped back to SOH range
#   - BatchNorm: stabilizes training
#   - 4 hidden layers: deeper = better feature extraction

tf.random.set_seed(42)
np.random.seed(42)

L2 = 1e-4  # L2 regularization strength

inputs = keras.Input(shape=(13,), name="input_layer")

# Block 1
x = layers.Dense(256, kernel_regularizer=regularizers.l2(L2),
                  name="dense_1")(inputs)
x = layers.BatchNormalization(name="bn_1")(x)
x = layers.Activation("relu", name="relu_1")(x)

# Block 2
x = layers.Dense(128, kernel_regularizer=regularizers.l2(L2),
                  name="dense_2")(x)
x = layers.BatchNormalization(name="bn_2")(x)
x = layers.Activation("relu", name="relu_2")(x)

# Block 3
x = layers.Dense(64, kernel_regularizer=regularizers.l2(L2),
                  name="dense_3")(x)
x = layers.BatchNormalization(name="bn_3")(x)
x = layers.Activation("relu", name="relu_3")(x)

# Block 4
x = layers.Dense(32, kernel_regularizer=regularizers.l2(L2),
                  name="dense_4")(x)
x = layers.BatchNormalization(name="bn_4")(x)
x = layers.Activation("relu", name="relu_4")(x)

# Output: sigmoid → maps to [0,1] → we scale back to SOH range
outputs = layers.Dense(1, activation="sigmoid",
                        name="output_layer")(x)

model = keras.Model(inputs=inputs, outputs=outputs,
                    name="soh_nn_v2")
model.summary()

# ── 4. Compile ─────────────────────────────────────────────────
print("\n[4] Compiling...")

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="mse",
    metrics=["mae"],
)

# ── 5. Callbacks ───────────────────────────────────────────────
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=50,           # more patience
        restore_best_weights=True,
        verbose=1,
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=20,
        min_lr=1e-7,
        verbose=1,
    ),
]

# ── 6. Train ───────────────────────────────────────────────────
print("\n[5] Training...")
print("    Target: normalized SOH [0,1]")
print("    Patience: 50 epochs")
print("-" * 60)

history = model.fit(
    X_train_scaled, y_train_norm,
    validation_split=0.15,
    epochs=1000,
    batch_size=16,           # smaller batch = more gradient updates
    callbacks=callbacks,
    verbose=1,
)

print("-" * 60)
best_epoch = np.argmin(history.history["val_loss"]) + 1
print(f"    Best epoch: {best_epoch}")
print(f"    Total epochs run: {len(history.history['loss'])}")

# ── 7. Evaluate ────────────────────────────────────────────────
print("\n[6] Evaluating...")

# Predict normalized output
y_pred_train_norm = model.predict(X_train_scaled, verbose=0).flatten()
y_pred_test_norm  = model.predict(X_test_scaled,  verbose=0).flatten()

# Denormalize back to SOH scale
y_pred_train = y_pred_train_norm * (y_max - y_min) + y_min
y_pred_test  = y_pred_test_norm  * (y_max - y_min) + y_min

# Metrics on original SOH scale
r2_train  = r2_score(y_train, y_pred_train)
r2_test   = r2_score(y_test,  y_pred_test)
rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
mae_test  = mean_absolute_error(y_test, y_pred_test)

print(f"\n    ── Neural Network v2 Results ──")
print(f"    R² (train):  {r2_train:.4f}")
print(f"    R² (test):   {r2_test:.4f}  ← target > 0.995")
print(f"    RMSE (test): {rmse_test:.4f}")
print(f"    MAE  (test): {mae_test:.4f}")

print(f"\n    ── vs Random Forest ──")
print(f"    Random Forest R²:   0.9980")
print(f"    Neural Network R²:  {r2_test:.4f}")
print(f"    Difference:         {abs(0.9980 - r2_test):.4f}")

if r2_test >= 0.995:
    print(f"\n    ✅ TARGET ACHIEVED: R² = {r2_test:.4f} >= 0.995")
    status = "PASSED"
else:
    print(f"\n    ⚠ Target not yet met: R² = {r2_test:.4f} < 0.995")
    status = "NEEDS_WORK"

# ── 8. Sample predictions ──────────────────────────────────────
print("\n[7] Sample predictions (first 10 test samples)...")
print(f"    {'#':>3} {'Actual':>10} {'Predicted':>10} "
      f"{'Error':>10} {'%Error':>8}")
print(f"    {'-'*46}")
for i in range(min(10, len(y_test))):
    actual = y_test[i]
    pred   = y_pred_test[i]
    err    = abs(actual - pred)
    pct    = (err / actual) * 100
    flag   = " ←HIGH" if pct > 2.0 else ""
    print(f"    {i+1:>3} {actual:>10.4f} {pred:>10.4f} "
          f"{err:>10.4f} {pct:>7.2f}%{flag}")

# ── 9. Save model ──────────────────────────────────────────────
print("\n[8] Saving model...")
model.save("models/nn_model.keras")
size_kb = os.path.getsize("models/nn_model.keras") / 1024
print(f"    ✓ Saved: models/nn_model.keras ({size_kb:.1f} KB)")

# ── 10. Training curve summary ────────────────────────────────
print("\n[9] Training curve (every 50 epochs)...")
losses = history.history["val_loss"]
print(f"    {'Epoch':>6} {'Val Loss':>12}")
for i, loss in enumerate(losses):
    if i % 50 == 0 or i == len(losses) - 1:
        print(f"    {i+1:>6} {loss:>12.6f}")

# ── Summary ────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2b SUMMARY")
print("=" * 60)
print(f"  Status:                    {status}")
print(f"  Neural Network R² (test):  {r2_test:.4f}")
print(f"  Neural Network RMSE:       {rmse_test:.4f}")
print(f"  Neural Network MAE:        {mae_test:.4f}")
print(f"  Best epoch:                {best_epoch}")
print(f"  Architecture:              256-128-64-32, L2={L2}, sigmoid out")
print(f"  Scaler saved:              models/scaler.pkl")
print(f"  Norm params saved:         models/target_norm_params.json")
print(f"  Keras model saved:         models/nn_model.keras")

if r2_test >= 0.995:
    print("\n✅ Ready for Step 3: TFLite Conversion")
else:
    print("\n⚠ Post your output — will investigate further")
print("=" * 60)