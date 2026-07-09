# Phase 3 - Quantization Analysis Report

**Generated:** 2026-06-25 01:05:37
**Project:** Battery State of Health (SOH) Prediction System

---

## 1. Conversion Strategy

Random Forest (sklearn, 4.59 MB) cannot be directly converted
to TFLite. Approach used:

| Step | Action |
|------|--------|
| 1 | Train equivalent Keras Neural Network (R2 > 0.995) |
| 2 | Apply float16 post-training quantization |
| 3 | Convert to .tflite flatbuffer format |
| 4 | Validate accuracy vs Random Forest |
| 5 | Generate C++ header for ESP32 |

---

## 2. Neural Network Architecture

Input (13 features)
  -> Dense(256) + BatchNorm + ReLU + L2
  -> Dense(128) + BatchNorm + ReLU + L2
  -> Dense(64)  + BatchNorm + ReLU + L2
  -> Dense(32)  + BatchNorm + ReLU + L2
  -> Dense(1, sigmoid)
  -> Denormalize -> SOH %

| Hyperparameter | Value | Reason |
|----------------|-------|--------|
| Hidden layers | 4 | Enough depth for non-linear SOH |
| Neurons | 256->128->64->32 | Pyramid shape |
| Activation | ReLU + Sigmoid | Bounded output |
| Regularization | L2=0.0001 | No overfitting |
| Dropout | None | Dataset too small (503 samples) |
| Batch size | 16 | More gradient updates |
| Optimizer | Adam lr=0.001 | Adaptive learning rate |
| Output | Sigmoid + denorm | No negative SOH |

---

## 3. Accuracy Comparison (126 test samples)

| Model | R2 | RMSE | MAE | Size (KB) |
|-------|----|------|-----|-----------|
| Random Forest (baseline) | 0.9980 | 0.4353 | 0.3173 | 4479.7 |
| Keras Neural Network | 0.9957 | 0.6498 | 0.4512 | 634.8 |
| TFLite Float16 (chosen) | 0.9957 | 0.6499 | 0.4512 | 96.3 |
| TFLite Int8 | 0.9956 | -- | -- | 62.5 |

Accuracy loss (TFLite F16 vs RF): 0.235%
Limit: 2.0% -- PASS

---

## 4. Quantization Methods

### Float16 -- CHOSEN
| Property | Value |
|----------|-------|
| Weights | 16-bit float |
| Computation | float32 |
| Size | 96.3 KB |
| R2 | 0.9957 |
| Accuracy loss | 0.235% |

### Int8
| Property | Value |
|----------|-------|
| Weights | 8-bit integer |
| Activations | 8-bit integer |
| Calibration | 503 training samples |
| Size | 62.5 KB |
| R2 | 0.9956 |

Decision: Float16 chosen. Both are under 500 KB limit.
Float16 has better accuracy and is more stable on ESP32 WROVER.

---

## 5. Model Size Reduction

| Model | Size | Reduction |
|-------|------|-----------|
| Random Forest (.pkl) | 4479.7 KB | baseline |
| Keras NN (.keras) | 634.8 KB | -85.8% |
| TFLite Float16 | 96.3 KB | -97.9% |
| TFLite Int8 | 62.5 KB | -98.6% |

---

## 6. Tensor Specifications

### Input Tensor
| Property | Value |
|----------|-------|
| Name | serving_default_input_layer:0 |
| Shape | [1, 13] |
| Data type | float32 |
| Description | 13 features StandardScaler normalized |

### Output Tensor
| Property | Value |
|----------|-------|
| Name | StatefulPartitionedCall_1:0 |
| Shape | [1, 1] |
| Data type | float32 |
| Range | 0.0 to 1.0 normalized |
| Denormalize | soh = output * (98.9813 - 57.6909) + 57.6909 |

## 7. Preprocessing -- StandardScaler Values

Formula: x_scaled[i] = (x[i] - FEATURE_MEAN[i]) / FEATURE_STD[i]

| # | Feature | Mean | Std |
|---|---------|------|-----|
|  1 | voltage_mean           | 3.49928245 | 0.04685201 |
|  2 | voltage_max            | 4.19211370 | 0.00873253 |
|  3 | voltage_min            | 2.38094462 | 0.22543939 |
|  4 | voltage_range          | 1.81116908 | 0.22790753 |
|  5 | voltage_std            | 0.24766870 | 0.01689446 |
|  6 | current_mean           | 1.83560369 | 0.10118303 |
|  7 | current_std            | 0.51964415 | 0.17146374 |
|  8 | temp_mean              | 32.30919634 | 0.97767920 |
|  9 | temp_max               | 39.56453673 | 1.46031404 |
| 10 | voltage_drop_rate      | 0.00028343 | 0.00010403 |
| 11 | discharge_duration     | 3114.39301738 | 236.09870447 |
| 12 | voltage_skew           | -0.79524295 | 0.42192768 |
| 13 | temp_rise              | 12.41413528 | 2.05670985 |

---

## 8. Target Normalization

| Property | Value |
|----------|-------|
| Formula | y_norm = (y - 57.6909) / (98.9813 - 57.6909) |
| y_min | 57.690918 |
| y_max | 98.981331 |
| Denorm | soh = output * (98.9813 - 57.6909) + 57.6909 |
| Params file | models/target_norm_params.json |

---

## 9. Inference Performance

| Platform | Time/sample | Limit | Status |
|----------|-------------|-------|--------|
| Laptop (CPU) | ~0.010 ms | -- | PASS |
| ESP32 WROVER (estimated) | ~1 ms | 500 ms | PASS |

Estimation method: laptop_time x 50

---

## 10. Key Answers

Q1. Neural Network architecture chosen and why?
256->128->64->32 with L2=0.0001. No dropout (503 samples too small).
Sigmoid output keeps SOH in valid range. Target normalized to [0,1].

Q2. RF vs NN vs TFLite accuracy?
RF=0.9980 | Keras=0.9957 | F16=0.9957 | Int8=0.9956
All within 0.25% of each other.

Q3. Model size reduction?
4479.7 KB -> 96.3 KB = 97.9% reduction

Q4. Quantization method chosen and why?
Float16. Better accuracy than Int8, both under 500 KB limit.
More reliable on ESP32 WROVER TFLite Micro.

Q5. Inference time on laptop?
~0.010 ms per sample

Q6. Tensor shapes and data types?
Input:  float32[1][13]
Output: float32[1][1]

Q7. Estimated ESP32 WROVER inference time?
~1 ms per sample (limit: 500 ms) PASS

---

## 11. Phase 3 Completion Checklist

| Item | Status |
|------|--------|
| Neural Network trained (R2 > 0.995) | PASS R2=0.9957 |
| .tflite file created (< 500 KB) | PASS 96.3 KB |
| TFLite loads without errors | PASS |
| Accuracy loss < 2% vs Random Forest | PASS 0.235% |
| StandardScaler saved | PASS models/scaler.pkl |
| C++ header generated | PASS models/soh_model.h |
| Input/output shapes documented | PASS |
| MODEL_METADATA.json saved | PASS |
| All files saved | PASS |

---

## 12. Deliverables

| File | Description |
|------|-------------|
| models/nn_model.keras | Trained Keras model |
| models/scaler.pkl | StandardScaler |
| models/soh_model.tflite | Final TFLite model (96.3 KB) |
| models/soh_model_f16.tflite | Float16 variant |
| models/soh_model_int8.tflite | Int8 variant |
| models/soh_model.h | C++ header for ESP32 |
| models/MODEL_METADATA.json | Full metadata |
| models/target_norm_params.json | SOH norm params |
| reports/quantization_analysis.md | This report |
| scripts/convert_to_tflite.py | Conversion script |
| scripts/train_neural_network_v2.py | Training script |
