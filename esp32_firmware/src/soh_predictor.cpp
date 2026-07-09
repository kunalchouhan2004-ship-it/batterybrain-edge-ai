// =====================================================
// BatteryBrain - ESP32 WROVER Firmware
// soh_predictor.cpp - Main Firmware
// =====================================================
// Project:   BatteryBrain: Edge AI for Predictive EV Health
// Team:      Lost Tokens
// College:   MANIT Bhopal
// Event:     Tata Technologies InnoVent-27
// =====================================================
// Model:     TFLite Float16 Quantized
// Size:      96.3 KB
// Accuracy:  R2 = 0.9955
// Inference: ~1ms on ESP32 WROVER
// Features:  13 battery health features
// =====================================================

#include <Arduino.h>
#include "config.h"
#include "soh_model.h"
#include "sensor_reader.h"
#include "data_processing.h"
#include "model_inference.h"

// ── Global Variables ───────────────────────────────
unsigned long last_prediction_time = 0;
int           prediction_count     = 0;
float         last_soh             = 0.0f;
float         soh_history[10]      = {0};
int           history_index        = 0;

// ── Calculate RUL (Remaining Useful Life) ──────────
// Simple linear extrapolation
// Returns months until SOH reaches 80%
float calculateRUL(float current_soh) {
    if (prediction_count < 2) return 0.0f;

    // Degradation rate per prediction cycle
    float degradation_rate = (98.0f - current_soh)
                             / prediction_count;

    if (degradation_rate <= 0.0f) return 999.0f;

    // Months until SOH reaches 80%
    float remaining_soh = current_soh - 80.0f;
    float cycles_remaining = remaining_soh / degradation_rate;

    // Convert cycles to months (approx 30 cycles per month)
    return cycles_remaining / 30.0f;
}

// ── Get Health Status ──────────────────────────────
String getHealthStatus(float soh) {
    if (soh >= SOH_HEALTHY) return "HEALTHY";
    if (soh >= SOH_WARNING) return "WARNING";
    return "CRITICAL";
}

// ── Print Separator ────────────────────────────────
void printSeparator() {
    Serial.println(
        "============================================"
    );
}

// ── Print Startup Banner ───────────────────────────
void printBanner() {
    printSeparator();
    Serial.println("  BatteryBrain v" + String(FIRMWARE_VERSION));
    Serial.println("  Edge AI for Predictive EV Health");
    Serial.println("  Team: Lost Tokens | MANIT Bhopal");
    printSeparator();
    Serial.print("  Model size:    ");
    Serial.print(soh_model_tflite_len / 1024.0f, 1);
    Serial.println(" KB");
    Serial.println("  Accuracy:      R2 = 0.9955");
    Serial.println("  Features:      13 battery parameters");
    Serial.println("  Mode:          Simulated Data");
    printSeparator();
}

// ── Setup ──────────────────────────────────────────
void setup() {

    // Initialize Serial
    Serial.begin(SERIAL_BAUD_RATE);
    delay(WARMUP_DELAY_MS);

    // Print startup banner
    printBanner();

    // Initialize TFLite model
    Serial.println("Initializing model...");
    bool model_ok = initModel();

    if (!model_ok) {
        Serial.println("ERROR: Model init failed!");
        Serial.println("System halted.");
        while (true) {
            delay(1000);
        }
    }

    // Print model info
    printModelInfo();

    // Initialize simulation
    resetSimulation();
    Serial.println("Simulation initialized.");
    Serial.println("Starting predictions...");
    printSeparator();
}

// ── Loop ───────────────────────────────────────────
void loop() {

    unsigned long current_time = millis();

    // Run prediction every PREDICTION_INTERVAL_MS
    if (current_time - last_prediction_time
        >= PREDICTION_INTERVAL_MS) {

        last_prediction_time = current_time;
        prediction_count++;

        // Step 1: Read sensor window
        SensorWindow window = readSensorWindow();

        // Step 2: Extract and scale 13 features
        extractFeatures(window);

        // Step 3: Run TFLite inference
        unsigned long t_start = micros();
        float soh = runInference(features);
        unsigned long t_end   = micros();

        float inference_ms = (t_end - t_start) / 1000.0f;

        if (soh < 0.0f) {
            Serial.println("ERROR: Inference failed!");
            return;
        }

        // Step 4: Calculate RUL
        float rul_months = calculateRUL(soh);

        // Step 5: Get health status
        String status = getHealthStatus(soh);

        // Step 6: Store history
        soh_history[history_index] = soh;
        history_index = (history_index + 1) % 10;
        last_soh = soh;

        // Step 7: Print results
        printSeparator();
        Serial.print("Prediction #");
        Serial.println(prediction_count);
        Serial.print("SOH:       ");
        Serial.print(soh, 2);
        Serial.println("%");
        Serial.print("Status:    ");
        Serial.println(status);
        Serial.print("RUL:       ");
        Serial.print(rul_months, 1);
        Serial.println(" months");
        Serial.print("Inference: ");
        Serial.print(inference_ms, 3);
        Serial.println(" ms");
        Serial.print("Cycle:     ");
        Serial.println(getCycleNumber());

        // Step 8: Print alert if needed
        if (soh < SOH_WARNING) {
            Serial.println("");
            Serial.println(
                "!! ALERT: Battery health critical !!"
            );
            Serial.println(
                "!! Schedule replacement soon      !!"
            );
        } else if (soh < SOH_HEALTHY) {
            Serial.println("");
            Serial.println(
                ">> WARNING: Battery degrading     <<"
            );
            Serial.println(
                ">> Avoid fast charging            <<"
            );
        }

        // Step 9: Print JSON format
        Serial.println("");
        Serial.print("{");
        Serial.print("\"soh\":");
        Serial.print(soh, 2);
        Serial.print(",\"status\":\"");
        Serial.print(status);
        Serial.print("\",\"rul_months\":");
        Serial.print(rul_months, 1);
        Serial.print(",\"inference_ms\":");
        Serial.print(inference_ms, 3);
        Serial.print(",\"cycle\":");
        Serial.print(getCycleNumber());
        Serial.println("}");
    }
}