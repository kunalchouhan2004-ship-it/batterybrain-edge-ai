# Battery SOH - Feature Documentation

## Dataset
- Source: NASA PCoE Li-ion Battery Aging Dataset
- Batteries: B0005, B0006, B0007, B0018
- Total Cycles: 629 discharge cycles
- Nominal Capacity: 2.0 Ah

## Target Variable
- **soh** — State of Health (%) representing battery capacity 
  relative to its original design capacity.

## Data Leakage Features — Removed
Two features were identified and removed due to data leakage:

- **capacity_ah** — Directly computes SOH mathematically. 
  Using it would give artificially perfect accuracy (R²=1.0) 
  but fail completely on real-world deployment where capacity 
  cannot be measured directly.

- **current_integral** — Mathematically equivalent to capacity. 
  It is the integral of current over time which directly 
  represents the charge delivered — another form of direct 
  SOH measurement.

Keeping these features would make the model appear perfect 
in testing but useless in real-world ESP32 deployment where 
only raw voltage, current, and temperature signals are available.

## Final Feature Set — 13 Features

### Voltage Features
| # | Feature | Description | Relevance to SOH |
|---|---------|-------------|-----------------|
| 1 | voltage_mean | Mean voltage during discharge | Lower mean = degraded battery |
| 2 | voltage_max | Maximum voltage during discharge | Drops as battery ages |
| 3 | voltage_min | Minimum voltage during discharge | Cutoff voltage indicator |
| 4 | voltage_range | Max minus min voltage | Wider range = more degraded |
| 5 | voltage_std | Voltage standard deviation | Higher std = unstable battery |

### Current Features
| # | Feature | Description | Relevance to SOH |
|---|---------|-------------|-----------------|
| 6 | current_mean | Mean current during discharge | Lower current = less capacity |
| 7 | current_std | Current standard deviation | Unstable current = degraded |

### Temperature Features
| # | Feature | Description | Relevance to SOH |
|---|---------|-------------|-----------------|
| 8 | temp_mean | Mean temperature during discharge | Higher temp = faster degradation |
| 9 | temp_max | Peak temperature during discharge | Peak stress on battery |

### Derived Features
| # | Feature | Description | Relevance to SOH |
|---|---------|-------------|-----------------|
| 10 | voltage_drop_rate | Rate of voltage decline | Faster drop = degraded |
| 11 | discharge_duration | Total discharge time (seconds) | Shorter = less capacity |
| 12 | voltage_skew | Skewness of voltage curve | Curve shape changes with age |
| 13 | temp_rise | Temperature rise during discharge | Higher rise = more internal resistance |

## Feature Importance (Random Forest — Phase 2)
| Rank | Feature | Importance Score |
|------|---------|-----------------|
| 1 | discharge_duration | 0.796 |
| 2 | current_mean | 0.072 |
| 3 | voltage_mean | 0.061 |
| 4 | current_std | 0.059 |
| 5 | voltage_drop_rate | 0.007 |

## StandardScaler Values (Phase 3)
| # | Feature | Mean | Std |
|---|---------|------|-----|
| 0 | voltage_mean | 3.49928245 | 0.04685201 |
| 1 | voltage_max | 4.19211370 | 0.00873253 |
| 2 | voltage_min | 2.38094462 | 0.22543939 |
| 3 | voltage_range | 1.81116908 | 0.22790753 |
| 4 | voltage_std | 0.24766870 | 0.01689446 |
| 5 | current_mean | 1.83560369 | 0.10118303 |
| 6 | current_std | 0.51964415 | 0.17146374 |
| 7 | temp_mean | 32.30919634 | 0.97767920 |
| 8 | temp_max | 39.56453673 | 1.46031404 |
| 9 | voltage_drop_rate | 0.00028343 | 0.00010403 |
| 10 | discharge_duration | 3114.39301738 | 236.09870447 |
| 11 | voltage_skew | -0.79524295 | 0.42192768 |
| 12 | temp_rise | 12.41413528 | 2.05670985 |

## Train/Test Split
| Set | Samples | SOH Range |
|-----|---------|-----------|
| Train | 503 (80%) | 57.69% to 98.98% |
| Test | 126 (20%) | 59.26% to 95.59% |

## Why 80/20 Split?
- 80% gives enough data for the model to learn degradation patterns
- 20% is sufficient to evaluate generalization on unseen data
- random_state=42 ensures reproducibility across all experiments

## Model Performance (Phase 2 and Phase 3)
| Model | R² | RMSE | MAE | Size |
|-------|----|------|-----|------|
| Random Forest | 0.9980 | 0.4353 | 0.3173 | 4479.7 KB |
| Neural Network | 0.9957 | 0.6498 | 0.4512 | 634.8 KB |
| TFLite Float16 | 0.9957 | 0.6499 | 0.4512 | 96.3 KB |
| TFLite Int8 | 0.9956 | 0.6566 | 0.4576 | 62.5 KB |

## Why These 13 Features Work Without Leakage
Unlike capacity_ah and current_integral which directly measure 
SOH, these 13 features capture the electrochemical behavior 
of the battery indirectly through measurable signals available 
on any real ESP32 deployment:
- Voltage signals reflect internal resistance changes
- Current signals reflect capacity fade
- Temperature signals reflect thermal stress and degradation
- Derived features capture the shape and duration of discharge curves

These features are available in real-time from standard 
battery sensors making the model suitable for production 
deployment on ESP32 WROVER hardware.