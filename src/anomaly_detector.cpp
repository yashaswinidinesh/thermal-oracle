#include "sentinel/anomaly_detector.h"
#include "cuda/anomaly_kernels.h"
#include <cmath>
#include <sstream>

namespace gs {

// Static member definitions
constexpr uint32_t AnomalyDetector::kPairA[kNumPairs];
constexpr uint32_t AnomalyDetector::kPairB[kNumPairs];

AnomalyDetector::AnomalyDetector(const FleetConfig& config)
    : config_(config)
{
    uint32_t nm = static_cast<uint32_t>(MetricType::kNumMetrics);
    uint32_t ng = config_.num_gpus;

    // Allocate device buffers
    cudaMalloc(&d_z_scores_,      ng * nm * sizeof(float));
    cudaMalloc(&d_means_,         ng * nm * sizeof(float));
    cudaMalloc(&d_stddevs_,       ng * nm * sizeof(float));
    cudaMalloc(&d_correlations_,  ng * kNumPairs * sizeof(float));
    cudaMalloc(&d_slopes_,        ng * nm * sizeof(float));
    cudaMalloc(&d_intercepts_,    ng * nm * sizeof(float));
    cudaMalloc(&d_spectral_,      ng * nm * sizeof(float));
    cudaMalloc(&d_health_scores_, ng * sizeof(float));

    // Upload correlation pair definitions
    cudaMalloc(&d_metric_a_, kNumPairs * sizeof(uint32_t));
    cudaMalloc(&d_metric_b_, kNumPairs * sizeof(uint32_t));
    cudaMemcpy(d_metric_a_, kPairA, kNumPairs * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_metric_b_, kPairB, kNumPairs * sizeof(uint32_t), cudaMemcpyHostToDevice);

    // Initialize device buffers to zero
    cudaMemset(d_z_scores_, 0, ng * nm * sizeof(float));
    cudaMemset(d_correlations_, 0, ng * kNumPairs * sizeof(float));
    cudaMemset(d_slopes_, 0, ng * nm * sizeof(float));
    cudaMemset(d_spectral_, 0, ng * nm * sizeof(float));
    cudaMemset(d_health_scores_, 0, ng * sizeof(float));

    // Allocate host buffers
    h_z_scores_.resize(ng * nm, 0.0f);
    h_means_.resize(ng * nm, 0.0f);
    h_stddevs_.resize(ng * nm, 0.0f);
    h_correlations_.resize(ng * kNumPairs, 0.0f);
    h_slopes_.resize(ng * nm, 0.0f);
    h_spectral_.resize(ng * nm, 0.0f);
    h_health_scores_.resize(ng, 1.0f);

    cudaStreamCreate(&stream_);
}

AnomalyDetector::~AnomalyDetector() {
    cudaFree(d_z_scores_);
    cudaFree(d_means_);
    cudaFree(d_stddevs_);
    cudaFree(d_correlations_);
    cudaFree(d_slopes_);
    cudaFree(d_intercepts_);
    cudaFree(d_spectral_);
    cudaFree(d_health_scores_);
    cudaFree(d_metric_a_);
    cudaFree(d_metric_b_);
    cudaStreamDestroy(stream_);
}

std::vector<Anomaly> AnomalyDetector::detect(
    float* d_time_series, float* d_latest_values, uint32_t window_size)
{
    std::lock_guard<std::mutex> lock(mutex_);

    uint32_t nm = static_cast<uint32_t>(MetricType::kNumMetrics);
    uint32_t ng = config_.num_gpus;

    // Launch all four detection kernels on the same stream (sequential on GPU)
    cuda::launch_zscore_detector(
        d_time_series, d_z_scores_, d_means_, d_stddevs_,
        ng, nm, window_size, stream_);

    cuda::launch_correlation_detector(
        d_time_series, d_metric_a_, d_metric_b_, d_correlations_,
        ng, nm, kNumPairs, window_size, stream_);

    cuda::launch_trend_detector(
        d_time_series, d_slopes_, d_intercepts_,
        ng, nm, window_size, stream_);

    cuda::launch_spectral_detector(
        d_time_series, d_spectral_,
        ng, nm, window_size, 16, stream_);

    // Health score (depends on z-scores, correlations, slopes)
    cuda::launch_health_score(
        d_z_scores_, d_correlations_, d_slopes_, d_latest_values,
        d_health_scores_,
        config_.z_score_threshold,
        config_.correlation_threshold,
        config_.trend_slope_threshold,
        ng, nm, kNumPairs, stream_);

    // Copy results back to host
    cudaMemcpyAsync(h_z_scores_.data(), d_z_scores_,
                    ng * nm * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(h_means_.data(), d_means_,
                    ng * nm * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(h_stddevs_.data(), d_stddevs_,
                    ng * nm * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(h_correlations_.data(), d_correlations_,
                    ng * kNumPairs * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(h_slopes_.data(), d_slopes_,
                    ng * nm * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(h_spectral_.data(), d_spectral_,
                    ng * nm * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(h_health_scores_.data(), d_health_scores_,
                    ng * sizeof(float), cudaMemcpyDeviceToHost, stream_);

    cudaStreamSynchronize(stream_);

    // Analyze results and produce anomaly list
    std::vector<Anomaly> anomalies;
    check_z_scores(anomalies);
    check_correlations(anomalies);
    check_trends(anomalies);
    check_spectral(anomalies);

    return anomalies;
}

void AnomalyDetector::check_z_scores(std::vector<Anomaly>& out) {
    uint32_t nm = static_cast<uint32_t>(MetricType::kNumMetrics);

    for (uint32_t g = 0; g < config_.num_gpus; ++g) {
        for (uint32_t m = 0; m < nm; ++m) {
            uint32_t idx = g * nm + m;
            float z = h_z_scores_[idx];
            float abs_z = std::abs(z);

            if (abs_z > config_.z_score_threshold) {
                float severity = std::min((abs_z - config_.z_score_threshold) / 5.0f, 1.0f);

                std::ostringstream desc;
                desc << metric_name(static_cast<MetricType>(m))
                     << " z-score=" << z
                     << " (mean=" << h_means_[idx]
                     << ", std=" << h_stddevs_[idx] << ")";

                out.push_back({
                    g,
                    static_cast<MetricType>(m),
                    AnomalyType::kZScoreSpike,
                    severity,
                    h_means_[idx] + z * h_stddevs_[idx],  // observed
                    h_means_[idx],                          // expected
                    std::chrono::steady_clock::now(),
                    desc.str()
                });
            }
        }
    }
}

void AnomalyDetector::check_correlations(std::vector<Anomaly>& out) {
    for (uint32_t g = 0; g < config_.num_gpus; ++g) {
        for (uint32_t p = 0; p < kNumPairs; ++p) {
            float corr = h_correlations_[g * kNumPairs + p];

            if (corr < config_.correlation_threshold) {
                float severity = std::min(
                    (config_.correlation_threshold - corr) / config_.correlation_threshold,
                    1.0f);

                std::ostringstream desc;
                desc << metric_name(static_cast<MetricType>(kPairA[p]))
                     << " \u2194 "
                     << metric_name(static_cast<MetricType>(kPairB[p]))
                     << " correlation=" << corr
                     << " (threshold=" << config_.correlation_threshold << ")";

                out.push_back({
                    g,
                    static_cast<MetricType>(kPairA[p]),
                    AnomalyType::kCorrelationBreak,
                    severity,
                    corr,
                    config_.correlation_threshold,
                    std::chrono::steady_clock::now(),
                    desc.str()
                });
            }
        }
    }
}

void AnomalyDetector::check_trends(std::vector<Anomaly>& out) {
    uint32_t nm = static_cast<uint32_t>(MetricType::kNumMetrics);

    // Only check trend on temperature and power (most meaningful)
    uint32_t check_metrics[] = {0, 1};  // kGpuTemp, kGpuPower

    for (uint32_t g = 0; g < config_.num_gpus; ++g) {
        for (uint32_t m : check_metrics) {
            float slope = h_slopes_[g * nm + m];

            if (slope > config_.trend_slope_threshold) {
                float severity = std::min(
                    (slope - config_.trend_slope_threshold) / (5.0f * config_.trend_slope_threshold),
                    1.0f);

                std::ostringstream desc;
                desc << metric_name(static_cast<MetricType>(m))
                     << " rising: slope=" << slope << "/sample"
                     << " (threshold=" << config_.trend_slope_threshold << ")";

                out.push_back({
                    g,
                    static_cast<MetricType>(m),
                    AnomalyType::kTrendDrift,
                    severity,
                    slope,
                    config_.trend_slope_threshold,
                    std::chrono::steady_clock::now(),
                    desc.str()
                });
            }
        }
    }
}

void AnomalyDetector::check_spectral(std::vector<Anomaly>& out) {
    uint32_t nm = static_cast<uint32_t>(MetricType::kNumMetrics);

    for (uint32_t g = 0; g < config_.num_gpus; ++g) {
        for (uint32_t m = 0; m < nm; ++m) {
            float score = h_spectral_[g * nm + m];

            if (score > config_.spectral_change_threshold) {
                float severity = std::min(
                    (score - config_.spectral_change_threshold) / 1.0f,
                    1.0f);

                std::ostringstream desc;
                desc << metric_name(static_cast<MetricType>(m))
                     << " spectral shift: score=" << score
                     << " (threshold=" << config_.spectral_change_threshold << ")";

                out.push_back({
                    g,
                    static_cast<MetricType>(m),
                    AnomalyType::kPatternShift,
                    severity,
                    score,
                    config_.spectral_change_threshold,
                    std::chrono::steady_clock::now(),
                    desc.str()
                });
            }
        }
    }
}

}  // namespace gs
