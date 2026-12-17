#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <chrono>
#include <array>
#include <atomic>

namespace gs {

// ---- identifiers ----
using GpuId     = uint32_t;
using MetricId  = uint32_t;
using AlertId   = uint64_t;
using Timestamp = std::chrono::steady_clock::time_point;

// ---- telemetry metrics ----
// We track 12 core metrics per GPU, sampled at 100ms intervals
enum class MetricType : uint32_t {
    kGpuTemp        = 0,   // degrees C
    kGpuPower       = 1,   // watts
    kGpuUtil        = 2,   // percent (0-100)
    kMemUtil        = 3,   // percent (0-100)
    kMemUsed        = 4,   // MB
    kMemTotal       = 5,   // MB
    kSmClock        = 6,   // MHz
    kMemClock       = 7,   // MHz
    kPcieRxBw       = 8,   // MB/s
    kPcieTxBw       = 9,   // MB/s
    kEccSingleBit   = 10,  // count (cumulative)
    kEccDoubleBit   = 11,  // count (cumulative)
    kNumMetrics     = 12
};

inline const char* metric_name(MetricType m) {
    static const char* names[] = {
        "gpu_temp_c", "gpu_power_w", "gpu_util_pct", "mem_util_pct",
        "mem_used_mb", "mem_total_mb", "sm_clock_mhz", "mem_clock_mhz",
        "pcie_rx_mbps", "pcie_tx_mbps", "ecc_sbe_count", "ecc_dbe_count"
    };
    return names[static_cast<uint32_t>(m)];
}

// ---- telemetry sample ----
struct TelemetrySample {
    GpuId   gpu_id;
    Timestamp timestamp;
    std::array<float, static_cast<size_t>(MetricType::kNumMetrics)> values;
};

// ---- time series ring buffer config ----
struct TimeSeriesConfig {
    uint32_t window_size   = 1024;  // samples per metric per GPU
    uint32_t sample_interval_ms = 100;
};

// ---- anomaly detection ----
enum class AnomalyType : uint32_t {
    kZScoreSpike     = 0,  // single metric z-score > threshold
    kCorrelationBreak = 1, // expected correlation broken
    kTrendDrift      = 2,  // linear trend exceeds slope threshold
    kPatternShift    = 3,  // FFT spectral change detected
};

inline const char* anomaly_type_name(AnomalyType t) {
    static const char* names[] = {
        "z_score_spike", "correlation_break", "trend_drift", "pattern_shift"
    };
    return names[static_cast<uint32_t>(t)];
}

struct Anomaly {
    GpuId        gpu_id;
    MetricType   metric;
    AnomalyType  type;
    float        severity;      // 0.0 - 1.0
    float        observed;      // actual value
    float        expected;      // model prediction
    Timestamp    detected_at;
    std::string  description;
};

// ---- alert severity ----
enum class AlertSeverity : uint32_t {
    kInfo     = 0,
    kWarning  = 1,
    kCritical = 2,
    kEmergency = 3,
};

inline const char* severity_name(AlertSeverity s) {
    static const char* names[] = { "info", "warning", "critical", "emergency" };
    return names[static_cast<uint32_t>(s)];
}

struct Alert {
    AlertId       id;
    GpuId         gpu_id;
    AlertSeverity severity;
    AnomalyType   anomaly_type;
    MetricType    metric;
    float         value;
    float         threshold;
    Timestamp     fired_at;
    bool          acknowledged = false;
    std::string   message;
};

// ---- digital twin state ----
struct TwinState {
    GpuId    gpu_id;
    float    predicted_temp;        // expected temperature given workload
    float    predicted_power;       // expected power draw
    float    thermal_headroom;      // degrees before throttle
    float    power_headroom;        // watts before TDP limit
    float    health_score;          // 0.0 (failing) - 1.0 (perfect)
    uint32_t hours_to_failure;     // predicted MTTF (mean time to failure)
    bool     throttle_predicted;   // will throttle at current trajectory?
};

// ---- fleet-level config ----
struct FleetConfig {
    uint32_t num_gpus = 8;
    TimeSeriesConfig ts_config;

    // anomaly thresholds
    float z_score_threshold     = 3.0f;
    float correlation_threshold = 0.5f;  // min expected r-value
    float trend_slope_threshold = 0.1f;  // per-sample slope
    float spectral_change_threshold = 0.3f;

    // alert dedup
    uint32_t alert_cooldown_ms = 5000;  // min ms between alerts for same GPU+metric

    // digital twin
    float temp_tdp_limit = 83.0f;      // GPU throttle temp
    float power_tdp_limit = 300.0f;    // GPU TDP watts
};

// ---- fleet metrics ----
struct FleetMetrics {
    std::atomic<uint64_t> samples_collected{0};
    std::atomic<uint64_t> anomalies_detected{0};
    std::atomic<uint64_t> alerts_fired{0};
    std::atomic<uint64_t> alerts_acknowledged{0};
    std::atomic<uint64_t> twin_updates{0};
    std::atomic<uint64_t> kernels_launched{0};
};

}  // namespace gs
