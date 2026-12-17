#pragma once

#include "sentinel/types.h"
#include <vector>
#include <mutex>
#include <cuda_runtime.h>

namespace gs {

// =====================================================================
// AnomalyDetector
//
// Runs all four anomaly detection algorithms on the GPU in parallel:
//   1. Z-score spike detection
//   2. Pairwise correlation breakdown
//   3. Linear trend analysis
//   4. Spectral (autocorrelation) pattern shift
//
// Results are pulled back to CPU and converted to Anomaly structs
// for the alert manager to process.
//
// Key design: ALL GPU × metric combinations are analyzed in a single
// kernel launch per algorithm. For a 1000-GPU fleet, that's 12,000
// statistical analyses per kernel — the GPU's parallelism makes this
// feasible at 10 Hz sampling.
// =====================================================================

class AnomalyDetector {
public:
    explicit AnomalyDetector(const FleetConfig& config);
    ~AnomalyDetector();

    AnomalyDetector(const AnomalyDetector&) = delete;
    AnomalyDetector& operator=(const AnomalyDetector&) = delete;

    // Run all anomaly detection algorithms on the current time series.
    // Returns a list of detected anomalies.
    std::vector<Anomaly> detect(
        float* d_time_series,     // device pointer to ring buffer
        float* d_latest_values,   // device pointer to latest values
        uint32_t window_size
    );

    // Get the most recent z-scores (CPU-side, for metrics export)
    const std::vector<float>& last_z_scores() const { return h_z_scores_; }

    // Get most recent correlation values
    const std::vector<float>& last_correlations() const { return h_correlations_; }

    // Get most recent slopes
    const std::vector<float>& last_slopes() const { return h_slopes_; }

    // Get most recent health scores
    const std::vector<float>& last_health_scores() const { return h_health_scores_; }

    // Get statistics buffers for digital twin
    const std::vector<float>& last_means() const { return h_means_; }
    const std::vector<float>& last_stddevs() const { return h_stddevs_; }

private:
    FleetConfig config_;

    // ---- device buffers ----
    float* d_z_scores_      = nullptr;  // [num_gpus * num_metrics]
    float* d_means_         = nullptr;
    float* d_stddevs_       = nullptr;
    float* d_correlations_  = nullptr;  // [num_gpus * num_pairs]
    float* d_slopes_        = nullptr;  // [num_gpus * num_metrics]
    float* d_intercepts_    = nullptr;
    float* d_spectral_      = nullptr;  // [num_gpus * num_metrics]
    float* d_health_scores_ = nullptr;  // [num_gpus]

    // Correlation pair definitions (which metrics to correlate)
    uint32_t* d_metric_a_ = nullptr;
    uint32_t* d_metric_b_ = nullptr;

    // ---- host buffers ----
    std::vector<float> h_z_scores_;
    std::vector<float> h_means_;
    std::vector<float> h_stddevs_;
    std::vector<float> h_correlations_;
    std::vector<float> h_slopes_;
    std::vector<float> h_spectral_;
    std::vector<float> h_health_scores_;

    // Correlation pairs
    static constexpr uint32_t kNumPairs = 4;
    // Pairs: (util↔power), (util↔temp), (mem_util↔mem_used), (power↔temp)
    static constexpr uint32_t kPairA[kNumPairs] = {2, 2, 3, 1};
    static constexpr uint32_t kPairB[kNumPairs] = {1, 0, 4, 0};

    cudaStream_t stream_;
    std::mutex mutex_;

    void check_z_scores(std::vector<Anomaly>& out);
    void check_correlations(std::vector<Anomaly>& out);
    void check_trends(std::vector<Anomaly>& out);
    void check_spectral(std::vector<Anomaly>& out);
};

}  // namespace gs
