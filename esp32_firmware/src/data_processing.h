// =====================================================
// BatteryBrain - ESP32 WROVER Firmware
// data_processing.h - Feature Extraction + Scaling
// =====================================================

#ifndef DATA_PROCESSING_H
#define DATA_PROCESSING_H

#include <Arduino.h>
#include "config.h"
#include "sensor_reader.h"
#include "soh_model.h"

// ── Feature Array ──────────────────────────────────
// Holds 13 scaled features ready for inference
float features[NUM_FEATURES];

// ── Math Helpers ───────────────────────────────────

// Calculate mean of float array
float calcMean(float* arr, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += arr[i];
    }
    return sum / n;
}

// Calculate max of float array
float calcMax(float* arr, int n) {
    float max_val = arr[0];
    for (int i = 1; i < n; i++) {
        if (arr[i] > max_val) max_val = arr[i];
    }
    return max_val;
}

// Calculate min of float array
float calcMin(float* arr, int n) {
    float min_val = arr[0];
    for (int i = 1; i < n; i++) {
        if (arr[i] < min_val) min_val = arr[i];
    }
    return min_val;
}

// Calculate standard deviation
float calcStd(float* arr, int n, float mean) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        float diff = arr[i] - mean;
        sum += diff * diff;
    }
    return sqrt(sum / n);
}

// Calculate skewness
float calcSkew(float* arr, int n, float mean, float std) {
    if (std == 0.0f) return 0.0f;
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        float diff = (arr[i] - mean) / std;
        sum += diff * diff * diff;
    }
    return sum / n;
}

// ── Extract 13 Features from Sensor Window ─────────
void extractFeatures(SensorWindow& window) {

    int n = window.sample_count;

    // ── Voltage Features ───────────────────────────
    float v_mean  = calcMean(window.voltage, n);
    float v_max   = calcMax(window.voltage,  n);
    float v_min   = calcMin(window.voltage,  n);
    float v_range = v_max - v_min;
    float v_std   = calcStd(window.voltage,  n, v_mean);
    float v_skew  = calcSkew(window.voltage, n, v_mean, v_std);

    // ── Current Features ───────────────────────────
    float c_mean  = calcMean(window.current, n);
    float c_std   = calcStd(window.current,  n, c_mean);

    // ── Temperature Features ───────────────────────
    float t_mean  = calcMean(window.temperature, n);
    float t_max   = calcMax(window.temperature,  n);
    float t_min   = calcMin(window.temperature,  n);
    float t_rise  = t_max - t_min;

    // ── Derived Features ───────────────────────────
    // Voltage drop rate (V per sample)
    float v_drop_rate = (window.voltage[0] - window.voltage[n-1])
                        / (float)n;

    // Discharge duration (samples as proxy for seconds)
    float discharge_dur = (float)n * 30.0f;

    // ── Raw Feature Array ──────────────────────────
    // Order must match exactly:
    // [0]  voltage_mean
    // [1]  voltage_max
    // [2]  voltage_min
    // [3]  voltage_range
    // [4]  voltage_std
    // [5]  current_mean
    // [6]  current_std
    // [7]  temp_mean
    // [8]  temp_max
    // [9]  voltage_drop_rate
    // [10] discharge_duration
    // [11] voltage_skew
    // [12] temp_rise

    float raw[NUM_FEATURES] = {
        v_mean,        // [0]  voltage_mean
        v_max,         // [1]  voltage_max
        v_min,         // [2]  voltage_min
        v_range,       // [3]  voltage_range
        v_std,         // [4]  voltage_std
        c_mean,        // [5]  current_mean
        c_std,         // [6]  current_std
        t_mean,        // [7]  temp_mean
        t_max,         // [8]  temp_max
        v_drop_rate,   // [9]  voltage_drop_rate
        discharge_dur, // [10] discharge_duration
        v_skew,        // [11] voltage_skew
        t_rise         // [12] temp_rise
    };

    // ── Apply StandardScaler Normalization ─────────
    // Formula: x_scaled = (x - mean) / std
    // Uses FEATURE_MEAN and FEATURE_STD from soh_model.h
    for (int i = 0; i < NUM_FEATURES; i++) {
        features[i] = preprocess_feature(raw[i], i);
    }

    if (DEBUG_MODE) {
        Serial.println("-- Raw Features --");
        for (int i = 0; i < NUM_FEATURES; i++) {
            Serial.print("  [");
            Serial.print(i);
            Serial.print("] raw=");
            Serial.print(raw[i], 4);
            Serial.print(" scaled=");
            Serial.println(features[i], 4);
        }
    }
}

#endif // DATA_PROCESSING_H