#pragma once

#include "sentinel/types.h"
#include <vector>
#include <mutex>
#include <cuda_runtime.h>

namespace gs {

// =====================================================================
// TelemetryCollector
//
// Collects GPU telemetry either from NVIDIA DCGM (production) or from
// a synthetic generator (demo/testing). Maintains a ring buffer of
// time-series data on the GPU for kernel-based analysis.
//
// The GPU-side ring buffer has shape:
//   [num_gpus × num_metrics × window_size]
// New samples overwrite the oldest position (circular write pointer).
// =====================================================================

class TelemetryCollector {
public:
    explicit TelemetryCollector(const FleetConfig& config);
    ~TelemetryCollector();

    // Non-copyable
    TelemetryCollector(const TelemetryCollector&) = delete;
    TelemetryCollector& operator=(const TelemetryCollector&) = delete;

    // Collect one round of samples from all GPUs.
    // In DCGM mode, queries real hardware.
    // In synthetic mode, generates realistic telemetry patterns.
    void collect_samples();

    // Get the GPU-side time series buffer (for kernels)
    float* device_time_series() const { return d_time_series_; }

    // Get the latest sample values (GPU-side, for health score)
    float* device_latest_values() const { return d_latest_values_; }

    // Get the current write position in the ring buffer
    uint32_t current_position() const { return write_pos_; }

    // Get the most recent sample for a specific GPU (CPU-side)
    TelemetrySample get_latest_sample(GpuId gpu_id) const;

    // Get the total number of samples collected
    uint64_t total_samples() const { return total_samples_; }

    // Number of GPUs being monitored
    uint32_t num_gpus() const { return config_.num_gpus; }

private:
    FleetConfig config_;

    // GPU-side ring buffer: [num_gpus * num_metrics * window_size]
    float* d_time_series_ = nullptr;

    // GPU-side latest values: [num_gpus * num_metrics]
    float* d_latest_values_ = nullptr;

    // CPU-side staging buffer for new samples
    std::vector<float> h_sample_buffer_;

    // Ring buffer write position
    uint32_t write_pos_ = 0;
    uint64_t total_samples_ = 0;

    // Most recent CPU-side samples (for API queries)
    std::vector<TelemetrySample> latest_samples_;

    cudaStream_t stream_;
    mutable std::mutex mutex_;

    // Synthetic data generation state
    struct SyntheticState {
        float base_temp = 45.0f;
        float base_power = 150.0f;
        float workload_phase = 0.0f;     // sinusoidal workload
        float workload_freq = 0.01f;     // cycles per sample
        float noise_scale = 1.0f;
        uint64_t ecc_sbe_count = 0;
        uint64_t ecc_dbe_count = 0;
        bool degrading = false;          // simulate hardware degradation
        float degradation_rate = 0.0f;
    };
    std::vector<SyntheticState> synthetic_states_;

    void generate_synthetic_samples();
    void upload_samples_to_gpu();

#ifdef GS_HAS_DCGM
    void collect_dcgm_samples();
    // DCGM handles would go here
#endif
};

}  // namespace gs
