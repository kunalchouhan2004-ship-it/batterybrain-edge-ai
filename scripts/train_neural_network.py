"""
Phase 3 - Step 2: Train equivalent Neural Network to match Random Forest
Target: R² > 0.995 on test set
"""

import os
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# Suppress TF info messages
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

print("=" * 60)
print("PHASE 3 - STEP 2: TRAIN NEURAL NETWORK")
print("=" * 60)
print(f"TensorFlow version: {tf.__version__}")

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

X_train = train_df[FEATURES].values
y_train = train_df[TARGET].values
X_test  = test_df[FEATURES].values
y_test  = test_df[TARGET].values

print(f"    Train: {X_train.shape}, Test: {X_test.shape}")
print(f"    SOH train range: {y_train.min():.2f} – {y_train.max():.2f}")
print(f"    SOH test  range: {y_test.min():.2f}  – {y_test.max():.2f}")

# ── 2. Scale features ──────────────────────────────────────────
print("\n[2] Scaling features with StandardScaler...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f"    Scaler mean (first 3): {scaler.mean_[:3].round(4)}")
print(f"    Scaler std  (first 3): {scaler.scale_[:3].round(4)}")

# Save scaler immediately
joblib.dump(scaler, "models/scaler.pkl")
print("    ✓ Scaler saved: models/scaler.pkl")

# ── 3. Build Neural Network ────────────────────────────────────
print("\n[3] Building Neural Network...")

# Architecture reasoning:
#   - Input: 13 features
#   - Hidden layers: 3 layers (128 → 64 → 32)
#     * Enough capacity to match Random Forest accuracy
#     * Small enough for ESP32 WROVER memory
#   - Dropout: 0.2 to prevent overfitting on 503 samples
#   - BatchNorm: stabilizes training
#   - Output: 1 neuron (regression), linear activation
#   - Total params ~12K → very small .tflite file

tf.random.set_seed(42)
np.random.seed(42)

model = keras.Sequential([
    # Input
    layers.Input(shape=(13,), name="input_layer"),

    # Hidden layer 1
    layers.Dense(128, name="dense_1"),
    layers.BatchNormalization(name="bn_1"),
    layers.Activation("relu", name="relu_1"),
    layers.Dropout(0.2, name="dropout_1"),

    # Hidden layer 2
    layers.Dense(64, name="dense_2"),
    layers.BatchNormalization(name="bn_2"),
    layers.Activation("relu", name="relu_2"),
    layers.Dropout(0.2, name="dropout_2"),

    # Hidden layer 3
    layers.Dense(32, name="dense_3"),
    layers.BatchNormalization(name="bn_3"),
    layers.Activation("relu", name="relu_3"),

    # Output
    layers.Dense(1, activation="linear", name="output_layer"),
], name="soh_neural_network")

model.summary()

# ── 4. Compile ─────────────────────────────────────────────────
print("\n[4] Compiling model...")
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="mse",
    metrics=["mae"],
)
print("    ✓ Optimizer: Adam (lr=0.001)")
print("    ✓ Loss: MSE")

# ── 5. Callbacks ───────────────────────────────────────────────
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=30,
        restore_best_weights=True,
        verbose=1,
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=15,
        min_lr=1e-6,
        verbose=1,
    ),
]

# ── 6. Train ───────────────────────────────────────────────────
print("\n[5] Training Neural Network...")
print("    (EarlyStopping patience=30, max 500 epochs)")
print("-" * 60)

history = model.fit(
    X_train_scaled, y_train,
    validation_split=0.15,
    epochs=500,
    batch_size=32,
    callbacks=callbacks,
    verbose=1,
)

print("-" * 60)
print(f"    Training stopped at epoch: {len(history.history['loss'])}")

# ── 7. Evaluate ────────────────────────────────────────────────
print("\n[6] Evaluating Neural Network...")

# Predict (training=False disables dropout)
y_pred_train = model.predict(X_train_scaled, verbose=0).flatten()
y_pred_test  = model.predict(X_test_scaled,  verbose=0).flatten()

# Metrics
r2_train  = r2_score(y_train, y_pred_train)
r2_test   = r2_score(y_test,  y_pred_test)
rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
mae_test  = mean_absolute_error(y_test, y_pred_test)

print(f"\n    ── Neural Network Results ──")
print(f"    R² (train):  {r2_train:.4f}")
print(f"    R² (test):   {r2_test:.4f}  ← target > 0.995")
print(f"    RMSE (test): {rmse_test:.4f}")
print(f"    MAE  (test): {mae_test:.4f}")

# Compare with Random Forest targets
print(f"\n    ── Comparison Target ──")
print(f"    Random Forest R²:   0.9980")
print(f"    Neural Network R²:  {r2_test:.4f}")
print(f"    Difference:         {abs(0.9980 - r2_test):.4f}")

if r2_test >= 0.995:
    print(f"\n    ✅ TARGET ACHIEVED: R² = {r2_test:.4f} >= 0.995")
else:
    print(f"\n    ⚠ Target not yet met: R² = {r2_test:.4f} < 0.995")
    print(f"    → Will retry with adjusted architecture in next step")

# ── 8. Save Keras model ────────────────────────────────────────
print("\n[7] Saving Keras model...")
model.save("models/nn_model.keras")
size_kb = os.path.getsize("models/nn_model.keras") / 1024
print(f"    ✓ Saved: models/nn_model.keras ({size_kb:.1f} KB)")

# ── 9. Sample predictions check ────────────────────────────────
print("\n[8] Sample predictions (first 5 test samples)...")
print(f"    {'Actual':>10} {'Predicted':>10} {'Error':>10}")
print(f"    {'-'*32}")
for i in range(min(5, len(y_test))):
    actual = y_test[i]
    pred   = y_pred_test[i]
    err    = abs(actual - pred)
    print(f"    {actual:>10.4f} {pred:>10.4f} {err:>10.4f}")

# ── 10. Summary ────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2 SUMMARY")
print("=" * 60)
print(f"  Neural Network R² (test):  {r2_test:.4f}")
print(f"  Neural Network RMSE:       {rmse_test:.4f}")
print(f"  Neural Network MAE:        {mae_test:.4f}")
print(f"  Epochs trained:            {len(history.history['loss'])}")
print(f"  Scaler saved:              models/scaler.pkl")
print(f"  Keras model saved:         models/nn_model.keras")

if r2_test >= 0.995:
    print("\n✅ Ready for Step 3: TFLite Conversion")
else:
    print("\n⚠ Post your output — architecture will be adjusted")
print("=" * 60)