#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace gs { namespace cuda {

// =====================================================================
// GPU-accelerated anomaly detection kernels
//
// All kernels operate on a time-series matrix of shape:
//   [num_gpus × num_metrics × window_size]
// stored in row-major order.
//
// The GPU processes all GPUs and metrics in parallel — this is the
// key advantage over CPU-side detection: a fleet of 1000 GPUs with
// 12 metrics each runs 12,000 independent statistical analyses
// simultaneously.
// =====================================================================

// ---- Z-score computation ----
// For each (gpu, metric) pair, computes the running z-score of the
// most recent sample relative to the window mean and stddev.
// Output: z_scores[num_gpus * num_metrics]
void launch_zscore_detector(
    const float* time_series,     // [num_gpus * num_metrics * window_size]
    float*       z_scores,        // [num_gpus * num_metrics] output
    float*       means,           // [num_gpus * num_metrics] output (for twin)
    float*       stddevs,         // [num_gpus * num_metrics] output (for twin)
    uint32_t     num_gpus,
    uint32_t     num_metrics,
    uint32_t     window_size,
    cudaStream_t stream
);

// ---- Pairwise correlation ----
// Computes Pearson correlation between specific metric pairs
// (e.g., GPU_util ↔ power, GPU_util ↔ temp) for each GPU.
// Metric pairs are provided as (a,b) index arrays.
// Output: correlations[num_gpus * num_pairs]
void launch_correlation_detector(
    const float*    time_series,     // [num_gpus * num_metrics * window_size]
    const uint32_t* metric_a,        // [num_pairs] first metric index
    const uint32_t* metric_b,        // [num_pairs] second metric index
    float*          correlations,    // [num_gpus * num_pairs] output
    uint32_t        num_gpus,
    uint32_t        num_metrics,
    uint32_t        num_pairs,
    uint32_t        window_size,
    cudaStream_t    stream
);

// ---- Linear trend (slope) ----
// Fits least-squares line to the recent window for each (gpu, metric).
// Reports the slope — a positive slope on temperature with stable
// utilization is a cooling problem.
// Output: slopes[num_gpus * num_metrics]
void launch_trend_detector(
    const float* time_series,
    float*       slopes,           // [num_gpus * num_metrics] output
    float*       intercepts,       // [num_gpus * num_metrics] output
    uint32_t     num_gpus,
    uint32_t     num_metrics,
    uint32_t     window_size,
    cudaStream_t stream
);

// ---- Spectral energy (FFT-free) ----
// Computes the autocorrelation at multiple lags for each (gpu, metric)
// to detect periodicity changes without a full FFT.
// Output: spectral_scores[num_gpus * num_metrics]
// A sudden change in periodicity pattern suggests workload anomaly.
void launch_spectral_detector(
    const float* time_series,
    float*       spectral_scores,  // [num_gpus * num_metrics] output
    uint32_t     num_gpus,
    uint32_t     num_metrics,
    uint32_t     window_size,
    uint32_t     num_lags,         // typically 16-32
    cudaStream_t stream
);

// ---- EMA (exponential moving average) update ----
// Maintains a running EMA for each (gpu, metric) on the GPU.
// Used by the digital twin for fast smoothed predictions.
void launch_ema_update(
    const float* new_samples,      // [num_gpus * num_metrics]
    float*       ema_state,        // [num_gpus * num_metrics] in/out
    float        alpha,            // smoothing factor (0.0-1.0)
    uint32_t     num_gpus,
    uint32_t     num_metrics,
    cudaStream_t stream
);

// ---- Health score computation ----
// Combines z-scores, correlation breaks, trend slopes, and ECC counts
// into a composite health score per GPU.
// Output: health_scores[num_gpus], range [0.0, 1.0]
void launch_health_score(
    const float* z_scores,         // [num_gpus * num_metrics]
    const float* correlations,     // [num_gpus * num_pairs]
    const float* slopes,           // [num_gpus * num_metrics]
    const float* latest_values,    // [num_gpus * num_metrics] (for ECC)
    float*       health_scores,    // [num_gpus] output
    float        z_threshold,
    float        corr_threshold,
    float        slope_threshold,
    uint32_t     num_gpus,
    uint32_t     num_metrics,
    uint32_t     num_pairs,
    cudaStream_t stream
);

}}  // namespace gs::cuda
