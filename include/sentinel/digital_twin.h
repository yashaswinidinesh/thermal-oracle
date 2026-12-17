#pragma once

#include "sentinel/types.h"
#include <vector>
#include <mutex>
#include <cuda_runtime.h>

namespace gs {

// =====================================================================
// DigitalTwin
//
// Maintains a statistical model of each GPU's expected behavior based
// on observed telemetry. The twin tracks:
//   - EMA-smoothed baselines for all metrics
//   - Thermal model: predicted temperature given utilization + power
//   - Power model: predicted power given utilization
//   - Remaining thermal/power headroom before throttling
//   - Composite health score (from anomaly detector)
//   - Predicted hours to failure based on degradation trends
//
// The EMA update runs as a CUDA kernel for all GPUs simultaneously.
// The thermal/power models are simple physics-informed models:
//   T_pred = T_ambient + k_thermal * P_actual
//   P_pred = P_idle + k_power * utilization
// Coefficients are learned from the running statistics.
// =====================================================================

class DigitalTwin {
public:
    explicit DigitalTwin(const FleetConfig& config);
    ~DigitalTwin();

    DigitalTwin(const DigitalTwin&) = delete;
    DigitalTwin& operator=(const DigitalTwin&) = delete;

    // Update the twin with new observations.
    // Uses means/stddevs from anomaly detector + latest values.
    void update(
        const std::vector<float>& means,
        const std::vector<float>& stddevs,
        const std::vector<float>& slopes,
        const std::vector<float>& health_scores,
        float* d_latest_values
    );

    // Get the current state of a specific GPU's twin
    TwinState get_state(GpuId gpu_id) const;

    // Get all twin states
    std::vector<TwinState> get_all_states() const;

    // Get GPUs predicted to throttle within N minutes
    std::vector<GpuId> predict_throttle(uint32_t minutes) const;

    // Get GPUs with health score below threshold
    std::vector<GpuId> unhealthy_gpus(float threshold = 0.5f) const;

private:
    FleetConfig config_;

    // Per-GPU twin state
    std::vector<TwinState> states_;

    // EMA state on GPU for fast updates
    float* d_ema_state_ = nullptr;   // [num_gpus * num_metrics]
    float  ema_alpha_ = 0.1f;        // smoothing factor

    // Learned model coefficients per GPU
    struct ThermalModel {
        float t_ambient = 30.0f;     // ambient temperature estimate
        float k_thermal = 0.15f;     // thermal resistance (degrees/watt)
    };

    struct PowerModel {
        float p_idle = 50.0f;        // idle power draw
        float k_power = 2.0f;        // power per utilization percent
    };

    std::vector<ThermalModel> thermal_models_;
    std::vector<PowerModel>   power_models_;

    // Degradation tracking
    struct DegradationTracker {
        float cumulative_thermal_stress = 0.0f;  // integrated (T - T_safe)
        float ecc_rate = 0.0f;                   // ECC errors per hour
        float baseline_health = 1.0f;            // health when tracking started
        uint64_t samples_tracked = 0;
    };
    std::vector<DegradationTracker> degradation_;

    cudaStream_t stream_;
    mutable std::mutex mutex_;

    void update_thermal_model(GpuId gpu, const std::vector<float>& means);
    void update_power_model(GpuId gpu, const std::vector<float>& means);
    void update_degradation(GpuId gpu, const std::vector<float>& means,
                           const std::vector<float>& slopes);
    uint32_t estimate_hours_to_failure(GpuId gpu) const;
};

}  // namespace gs
