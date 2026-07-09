// =====================================================
// BatteryBrain - ESP32 WROVER Firmware
// model_inference.h - TFLite Micro Wrapper
// =====================================================

#ifndef MODEL_INFERENCE_H
#define MODEL_INFERENCE_H

#include <Arduino.h>
#include "config.h"
#include "soh_model.h"

// TFLite Micro headers
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/schema/schema_generated.h"

// ── TFLite Global Objects ──────────────────────────
const tflite::Model*         tf_model      = nullptr;
tflite::AllOpsResolver       tf_resolver;
tflite::MicroInterpreter*    tf_interpreter = nullptr;
TfLiteTensor*                tf_input       = nullptr;
TfLiteTensor*                tf_output      = nullptr;

// ── Tensor Arena ───────────────────────────────────
// Memory buffer for TFLite Micro
static uint8_t tensor_arena[TENSOR_ARENA_SIZE];

// ── Inference Status ───────────────────────────────
bool model_loaded = false;

// ── Initialize TFLite Model ────────────────────────
bool initModel() {

    Serial.println("Loading TFLite model...");

    // Load model from byte array in soh_model.h
    tf_model = tflite::GetModel(soh_model_tflite);

    if (tf_model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.println("ERROR: Model schema mismatch!");
        return false;
    }

    // Create interpreter
    tf_interpreter = new tflite::MicroInterpreter(
        tf_model,
        tf_resolver,
        tensor_arena,
        TENSOR_ARENA_SIZE
    );

    // Allocate tensors
    TfLiteStatus status = tf_interpreter->AllocateTensors();
    if (status != kTfLiteOk) {
        Serial.println("ERROR: AllocateTensors failed!");
        return false;
    }

    // Get input and output tensors
    tf_input  = tf_interpreter->input(0);
    tf_output = tf_interpreter->output(0);

    // Verify tensor shapes
    if (tf_input->dims->size != 2 ||
        tf_input->dims->data[1] != NUM_FEATURES) {
        Serial.println("ERROR: Input tensor shape mismatch!");
        return false;
    }

    model_loaded = true;

    Serial.println("Model loaded successfully!");
    Serial.print("Input shape:  [1][");
    Serial.print(tf_input->dims->data[1]);
    Serial.println("]");
    Serial.print("Output shape: [1][");
    Serial.print(tf_output->dims->data[1]);
    Serial.println("]");
    Serial.print("Tensor arena: ");
    Serial.print(TENSOR_ARENA_SIZE / 1024);
    Serial.println(" KB");

    return true;
}

// ── Run Inference ──────────────────────────────────
// Input:  features[] array (13 scaled values)
// Output: SOH percentage (57.69 to 98.98)
float runInference(float* scaled_features) {

    if (!model_loaded) {
        Serial.println("ERROR: Model not loaded!");
        return -1.0f;
    }

    // Copy scaled features to input tensor
    for (int i = 0; i < NUM_FEATURES; i++) {
        tf_input->data.f[i] = scaled_features[i];
    }

    // Run inference and measure time
    unsigned long start_time = micros();
    TfLiteStatus status = tf_interpreter->Invoke();
    unsigned long end_time = micros();

    if (status != kTfLiteOk) {
        Serial.println("ERROR: Inference failed!");
        return -1.0f;
    }

    // Get normalized output (0.0 to 1.0)
    float norm_output = tf_output->data.f[0];

    // Denormalize to SOH percentage
    // Formula: soh = output * (SOH_MAX - SOH_MIN) + SOH_MIN
    float soh = denormalize_soh(norm_output);

    // Clamp to valid range
    if (soh < SOH_CRITICAL) soh = SOH_CRITICAL;
    if (soh > 100.0f)       soh = 100.0f;

    if (DEBUG_MODE) {
        Serial.print("Inference time: ");
        Serial.print((end_time - start_time) / 1000.0f);
        Serial.println(" ms");
        Serial.print("Raw output: ");
        Serial.println(norm_output, 6);
        Serial.print("SOH: ");
        Serial.println(soh, 2);
    }

    return soh;
}

// ── Get Inference Time ─────────────────────────────
unsigned long getInferenceTimeUs() {
    if (!model_loaded) return 0;
    unsigned long start = micros();
    tf_interpreter->Invoke();
    return micros() - start;
}

// ── Get SOH Status String ──────────────────────────
String getSOHStatus(float soh) {
    if (soh >= SOH_HEALTHY) return "HEALTHY";
    if (soh >= SOH_WARNING) return "WARNING";
    return "CRITICAL";
}

// ── Print Model Info ───────────────────────────────
void printModelInfo() {
    Serial.println("==============================");
    Serial.println("BatteryBrain Model Info");
    Serial.println("==============================");
    Serial.print("Model size:     ");
    Serial.print(soh_model_tflite_len / 1024.0f, 1);
    Serial.println(" KB");
    Serial.print("Tensor arena:   ");
    Serial.print(TENSOR_ARENA_SIZE / 1024);
    Serial.println(" KB");
    Serial.print("Input features: ");
    Serial.println(NUM_FEATURES);
    Serial.print("SOH range:      ");
    Serial.print(SOH_MIN);
    Serial.print("% to ");
    Serial.print(SOH_MAX);
    Serial.println("%");
    Serial.println("==============================");
}

#endif // MODEL_INFERENCE_H