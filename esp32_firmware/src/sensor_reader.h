// =====================================================
// BatteryBrain - ESP32 WROVER Firmware
// sensor_reader.h - Simulated Sensor Data
// =====================================================

#ifndef SENSOR_READER_H
#define SENSOR_READER_H

#include <Arduino.h>
#include "config.h"

// ── Sensor Data Structure ──────────────────────────
struct SensorWindow {
    float voltage[SENSOR_WINDOW_SIZE];
    float current[SENSOR_WINDOW_SIZE];
    float temperature[SENSOR_WINDOW_SIZE];
    int   sample_count;
    float cycle_number;
};

// ── Simulated Battery State ────────────────────────
static float sim_soh          = 98.0f;  // start at 98% SOH
static float sim_cycle        = 1.0f;   // cycle counter
static float sim_degradation  = 0.05f;  // SOH loss per cycle

// ── Generate One Simulated Discharge Window ────────
SensorWindow readSensorWindow() {
    SensorWindow window;
    window.sample_count = SENSOR_WINDOW_SIZE;
    window.cycle_number = sim_cycle;

    // Simulate degradation over cycles
    float health_factor = sim_soh / 100.0f;

    for (int i = 0; i < SENSOR_WINDOW_SIZE; i++) {

        // Progress through discharge (0.0 to 1.0)
        float progress = (float)i / SENSOR_WINDOW_SIZE;

        // ── Voltage Simulation ─────────────────────
        // Starts high, drops as discharge progresses
        // Degraded battery drops faster
        float v_start   = 4.15f * health_factor + 0.05f;
        float v_end     = 2.60f + (0.3f * health_factor);
        float v_noise   = ((float)random(-10, 10)) / 1000.0f;
        window.voltage[i] = v_start - (v_start - v_end)
                            * progress + v_noise;

        // ── Current Simulation ─────────────────────
        // Relatively constant during discharge
        // Slightly lower for degraded battery
        float c_base    = 1.8f * health_factor + 0.1f;
        float c_noise   = ((float)random(-5, 5)) / 100.0f;
        window.current[i] = c_base + c_noise;

        // ── Temperature Simulation ─────────────────
        // Rises during discharge
        // Higher rise for degraded battery
        float t_start   = 24.0f + ((float)random(0, 30)) / 10.0f;
        float t_rise    = 12.0f + (5.0f * (1.0f - health_factor));
        float t_noise   = ((float)random(-5, 5)) / 10.0f;
        window.temperature[i] = t_start
                                + (t_rise * progress)
                                + t_noise;
    }

    // Update simulation state
    sim_cycle += 1.0f;
    sim_soh   -= sim_degradation;

    // Keep SOH above minimum
    if (sim_soh < 57.0f) {
        sim_soh = 57.0f;
    }

    return window;
}

// ── Get Current Simulated SOH ──────────────────────
float getSimulatedSOH() {
    return sim_soh;
}

// ── Get Current Cycle Number ───────────────────────
float getCycleNumber() {
    return sim_cycle;
}

// ── Reset Simulation ───────────────────────────────
void resetSimulation() {
    sim_soh   = 98.0f;
    sim_cycle = 1.0f;
}

#endif // SENSOR_READER_H