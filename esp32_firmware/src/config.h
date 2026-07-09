// =====================================================
// BatteryBrain - ESP32 WROVER Firmware
// config.h - Pin Definitions and Constants
// =====================================================

#ifndef CONFIG_H
#define CONFIG_H

// ── Serial Configuration ───────────────────────────
#define SERIAL_BAUD_RATE        115200

// ── Timing Constants ───────────────────────────────
#define PREDICTION_INTERVAL_MS  1000    // 1 second
#define SENSOR_WINDOW_SIZE      100     // samples per window
#define WARMUP_DELAY_MS         2000    // 2 second warmup

// ── TFLite Configuration ───────────────────────────
#define TENSOR_ARENA_SIZE       60000   // 60 KB tensor arena
#define NUM_FEATURES            13      // input features
#define NUM_OUTPUTS             1       // SOH output

// ── SOH Thresholds ─────────────────────────────────
#define SOH_HEALTHY             80.0f   // above 80% = healthy
#define SOH_WARNING             70.0f   // below 70% = warning
#define SOH_CRITICAL            60.0f   // below 60% = critical

// ── Sensor Pin Definitions ─────────────────────────
// Phase 4: Simulated data (no real sensors)
// Phase 5+: Uncomment when real sensors connected
// #define VOLTAGE_SENSOR_PIN   34
// #define CURRENT_SENSOR_PIN   35
// #define TEMP_SENSOR_PIN      32

// ── Simulation Mode ────────────────────────────────
#define SIMULATION_MODE         true    // true = simulated data
#define SIMULATION_CYCLE_COUNT  100     // discharge cycles to sim

// ── Debug Mode ─────────────────────────────────────
#define DEBUG_MODE              false   // true = verbose output

// ── Battery Constants ──────────────────────────────
#define NOMINAL_CAPACITY_AH     2.0f    // NASA dataset: 2.0 Ah
#define CUTOFF_VOLTAGE          2.5f    // minimum voltage (V)
#define MAX_VOLTAGE             4.2f    // maximum voltage (V)
#define MAX_TEMPERATURE         60.0f   // maximum temp (C)

// ── Version Info ───────────────────────────────────
#define FIRMWARE_VERSION        "1.0.0"
#define PROJECT_NAME            "BatteryBrain"

#endif // CONFIG_H