# 🔋 BatteryBrain: Edge AI for Predictive EV Health

> Offline, real-time Edge AI for predicting Electric Vehicle battery **State of Health (SOH)** — compressed to run entirely on a $10 microcontroller.

[![Platform: ESP32](https://img.shields.io/badge/platform-ESP32--WROVER-blue)](#)
[![Model: TFLite](https://img.shields.io/badge/model-TensorFlow%20Lite-orange)](#)
[![Status: In Progress](https://img.shields.io/badge/status-firmware%20simulation-yellow)](#)
[![R²: 0.9955](https://img.shields.io/badge/R²-0.9955-brightgreen)](#)

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Problem](#-problem)
- [Solution Pipeline](#-solution-pipeline)
- [Results at a Glance](#-results-at-a-glance)
- [Feature Set](#-final-feature-set-13-features)
- [Data Leakage Handling](#️-data-leakage-handling)
- [Model Performance](#-model-performance)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Embedded Firmware](#-embedded-firmware)
- [Current Status](#-current-status)
- [Roadmap](#-roadmap)
- [About Me](#-about-me)

---

## 🚗 Overview

EV batteries degrade silently — heat, charging patterns, and usage stress quietly erode capacity long before a driver notices. **BatteryBrain** predicts battery SOH in real time by analyzing voltage, current, and temperature behavior, entirely on-device.

<details>
<summary><b>Why does this matter? (click to expand)</b></summary>

- 🔧 Battery replacement is one of the highest-cost EV ownership events
- 😰 Range anxiety stems largely from *not knowing* real battery condition
- 🌡️ Heat and fast charging silently accelerate degradation
- 💸 Real-time health monitoring is rarely affordable or accessible
- 📡 Most intelligent diagnostics require cloud connectivity — a dealbreaker for low-cost or remote deployments

</details>

**Design goals:**
- ✅ Predict SOH in real time
- ✅ Run fully offline, no cloud dependency
- ✅ Fit on compact, low-cost embedded hardware
- ✅ Leave room for future dashboard/analytics integration

---

## 🎯 Problem

| Challenge | Impact |
|---|---|
| High battery replacement cost | Major EV ownership expense |
| Range anxiety | Unknown battery condition undermines trust |
| Heat & fast-charging stress | Accelerates silent degradation |
| No affordable monitoring | Diagnostics locked behind expensive tooling |
| Cloud-dependent diagnostics | Useless without network access |

---

## 🛠️ Solution Pipeline

```
Battery Sensor Data → Feature Engineering → Model Training → TFLite Conversion → ESP32 Firmware
   (voltage, current,      (13 engineered        (RF + NN           (float16          (real-time
      temperature)             features)          comparison)      quantization)      inference)
```

1. **Collect** battery discharge data (voltage, current, temperature)
2. **Engineer** 13 leakage-free health features
3. **Train** and compare classical + neural models
4. **Convert** the best deployable model to TensorFlow Lite
5. **Deploy** to ESP32 firmware for real-time inference

---

## 📊 Results at a Glance

| Metric | Value |
|---|---|
| Best classical model (Random Forest) R² | **0.9980** |
| Deployable Neural Network R² | **0.9955** |
| TFLite Float16 R² | **0.9955** |
| Final model size | **96.3 KB** |
| Compression vs. Random Forest | **97.9%** |
| Estimated ESP32 inference time | **~1 ms** |

---

## 🧬 Final Feature Set (13 Features)

<details>
<summary><b>Click to see all 13 engineered features</b></summary>

| # | Feature | Signal |
|---|---|---|
| 1 | `voltage_mean` | Voltage |
| 2 | `voltage_max` | Voltage |
| 3 | `voltage_min` | Voltage |
| 4 | `voltage_range` | Voltage |
| 5 | `voltage_std` | Voltage |
| 6 | `current_mean` | Current |
| 7 | `current_std` | Current |
| 8 | `temp_mean` | Temperature |
| 9 | `temp_max` | Temperature |
| 10 | `voltage_drop_rate` | Voltage |
| 11 | `discharge_duration` | Time |
| 12 | `voltage_skew` | Voltage |
| 13 | `temp_rise` | Temperature |

</details>

---

## ⚠️ Data Leakage Handling

Two features were deliberately **removed** because they directly leaked the target variable, making the model unrealistic for real deployment:

- ❌ `capacity_ah`
- ❌ `current_integral`

Neither is used in the final model — this keeps performance numbers honest and deployment-representative.

---

## 📈 Model Performance

### Best Classical Model — Random Forest
- R²: **0.9980**
- RMSE: **0.4353**
- MAE: **0.3173**

### Deployable Neural Network
- R²: **0.9955**
- RMSE: **0.6618**
- MAE: **0.5142**

### TFLite Float16 Model (Deployed)
- R²: **0.9955**
- Model size: **96.3 KB**
- Compression from Random Forest: **97.9%**
- Laptop inference time: **0.007 ms/sample**
- Estimated ESP32 inference time: **~1 ms**

---

## 📂 Dataset

- **Source:** NASA PCoE Li-ion Battery Aging Dataset
- **Batteries used:** B0005, B0006, B0007, B0018
- **Total discharge cycles:** 629
- **Training samples:** 503
- **Test samples:** 126

---

## 📁 Project Structure

```
battery_soh_project/
├── data/                  Raw and processed train/test data
├── models/                Trained models, TFLite files, scaler, metadata
├── outputs/               EDA charts and visual outputs
├── reports/               Analysis reports and documentation
├── scripts/               Python scripts for preprocessing, training, conversion
└── esp32_firmware/        ESP32 firmware project
    ├── platformio.ini
    └── src/
        ├── config.h
        ├── sensor_reader.h
        ├── data_processing.h
        ├── model_inference.h
        ├── soh_predictor.cpp
        └── soh_model.h
```

### Key Files

**Python Scripts**
- `scripts/train_neural_network_v2.py`
- `scripts/convert_to_tflite.py`
- `scripts/generate_cpp_header.py`

**Model Artifacts**
- `models/nn_model.keras`
- `models/scaler.pkl`
- `models/soh_model.tflite`
- `models/soh_model_f16.tflite`
- `models/soh_model_int8.tflite`
- `models/soh_model.h`
- `models/MODEL_METADATA.json`
- `models/target_norm_params.json`

---

## 🔌 Embedded Firmware

| File | Responsibility |
|---|---|
| `config.h` | Constants, timing parameters, thresholds, firmware settings |
| `sensor_reader.h` | Simulated battery sensor window generation (voltage, current, temperature) |
| `data_processing.h` | Feature extraction and StandardScaler-based normalization |
| `model_inference.h` | TFLite Micro wrapper for loading the model and running inference |
| `soh_predictor.cpp` | Main firmware loop — reads data, extracts features, predicts SOH, prints results |
| `soh_model.h` | Embedded C++ header containing the TFLite model + preprocessing constants |

---

## ✅ Current Status

- [x] Data collection and exploratory analysis
- [x] Feature engineering and leakage removal
- [x] ML model comparison and validation
- [x] Neural network training for deployment
- [x] TFLite conversion and quantization
- [x] C++ model header generation
- [x] ESP32 firmware structure and inference pipeline
- [ ] Physical ESP32 deployment validation (currently **simulation-based input**)

> **Current firmware mode:** simulation-based input, with the real-time SOH prediction pipeline fully structured and ready for sensor integration.

---

## 🗺️ Roadmap

- [ ] Physical ESP32 deployment validation
- [ ] Real sensor integration (replace simulated input)
- [ ] Remaining Useful Life (RUL) prediction
- [ ] Anomaly detection
- [ ] Root cause analysis
- [ ] Real-time dashboard integration
- [ ] Fleet-scale monitoring support

---

## 👤 About Me

**Kunal Chouhan**
Third-year B.Tech, Electronics and Communication Engineering
Maulana Azad National Institute of Technology (MANIT), Bhopal

---

⭐ *If you find this project interesting, feel free to reach out or follow along as physical hardware validation progresses.*
