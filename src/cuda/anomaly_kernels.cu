#include "cuda/anomaly_kernels.h"
#include <cmath>
#include <cfloat>

namespace gs { namespace cuda {

// =====================================================================
// Helper: index into the time-series buffer
// Layout: [gpu_id][metric_id][sample_pos]  (row-major)
// =====================================================================
__device__ __forceinline__
uint32_t ts_index(uint32_t gpu, uint32_t metric, uint32_t pos,
                  uint32_t num_metrics, uint32_t window_size) {
    return (gpu * num_metrics + metric) * window_size + pos;
}

// =====================================================================
// Kernel: Z-score detector
//
// One CUDA thread per (gpu, metric) pair.
// Each thread computes the mean and stddev of its time-series window,
// then computes z = (latest - mean) / stddev.
//
// Uses Welford's online algorithm for numerical stability.
// =====================================================================
__global__
void kernel_zscore(
    const float* __restrict__ time_series,
    float* __restrict__ z_scores,
    float* __restrict__ means,
    float* __restrict__ stddevs,
    uint32_t num_gpus,
    uint32_t num_metrics,
    uint32_t window_size)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = num_gpus * num_metrics;
    if (idx >= total) return;

    uint32_t gpu    = idx / num_metrics;
    uint32_t metric = idx % num_metrics;

    // Welford's online mean + variance
    float mean = 0.0f;
    float m2   = 0.0f;
    float latest = 0.0f;

    for (uint32_t i = 0; i < window_size; ++i) {
        float val = time_series[ts_index(gpu, metric, i, num_metrics, window_size)];
        float delta = val - mean;
        mean += delta / (float)(i + 1);
        float delta2 = val - mean;
        m2 += delta * delta2;
        latest = val;  // last sample is the most recent
    }

    float variance = (window_size > 1) ? m2 / (float)(window_size - 1) : 0.0f;
    float std = sqrtf(variance + 1e-8f);  // epsilon to avoid div-by-zero

    means[idx]   = mean;
    stddevs[idx] = std;
    z_scores[idx] = (latest - mean) / std;
}

void launch_zscore_detector(
    const float* time_series, float* z_scores,
    float* means, float* stddevs,
    uint32_t num_gpus, uint32_t num_metrics, uint32_t window_size,
    cudaStream_t stream)
{
    uint32_t total = num_gpus * num_metrics;
    uint32_t block = 256;
    uint32_t grid  = (total + block - 1) / block;
    kernel_zscore<<<grid, block, 0, stream>>>(
        time_series, z_scores, means, stddevs,
        num_gpus, num_metrics, window_size);
}

// =====================================================================
// Kernel: Pairwise Pearson correlation
//
// One CUDA thread per (gpu, pair) combination.
// Computes r = Σ((a-μa)(b-μb)) / (n * σa * σb)
// using the two-pass approach for stability.
// =====================================================================
__global__
void kernel_correlation(
    const float* __restrict__ time_series,
    const uint32_t* __restrict__ metric_a,
    const uint32_t* __restrict__ metric_b,
    float* __restrict__ correlations,
    uint32_t num_gpus,
    uint32_t num_metrics,
    uint32_t num_pairs,
    uint32_t window_size)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = num_gpus * num_pairs;
    if (idx >= total) return;

    uint32_t gpu  = idx / num_pairs;
    uint32_t pair = idx % num_pairs;

    uint32_t ma = metric_a[pair];
    uint32_t mb = metric_b[pair];

    // Pass 1: compute means
    float sum_a = 0.0f, sum_b = 0.0f;
    for (uint32_t i = 0; i < window_size; ++i) {
        sum_a += time_series[ts_index(gpu, ma, i, num_metrics, window_size)];
        sum_b += time_series[ts_index(gpu, mb, i, num_metrics, window_size)];
    }
    float mean_a = sum_a / (float)window_size;
    float mean_b = sum_b / (float)window_size;

    // Pass 2: compute covariance and variances
    float cov = 0.0f, var_a = 0.0f, var_b = 0.0f;
    for (uint32_t i = 0; i < window_size; ++i) {
        float da = time_series[ts_index(gpu, ma, i, num_metrics, window_size)] - mean_a;
        float db = time_series[ts_index(gpu, mb, i, num_metrics, window_size)] - mean_b;
        cov   += da * db;
        var_a += da * da;
        var_b += db * db;
    }

    float denom = sqrtf((var_a + 1e-8f) * (var_b + 1e-8f));
    correlations[idx] = cov / denom;
}

void launch_correlation_detector(
    const float* time_series,
    const uint32_t* metric_a, const uint32_t* metric_b,
    float* correlations,
    uint32_t num_gpus, uint32_t num_metrics,
    uint32_t num_pairs, uint32_t window_size,
    cudaStream_t stream)
{
    uint32_t total = num_gpus * num_pairs;
    uint32_t block = 256;
    uint32_t grid  = (total + block - 1) / block;
    kernel_correlation<<<grid, block, 0, stream>>>(
        time_series, metric_a, metric_b, correlations,
        num_gpus, num_metrics, num_pairs, window_size);
}

// =====================================================================
// Kernel: Linear trend (least-squares slope)
//
// One thread per (gpu, metric).
// Fits y = slope * x + intercept via:
//   slope = (n * Σ(xy) - Σx * Σy) / (n * Σ(x²) - (Σx)²)
// where x = sample index.
//
// Pre-computed: Σx = n(n-1)/2, Σx² = n(n-1)(2n-1)/6
// =====================================================================
__global__
void kernel_trend(
    const float* __restrict__ time_series,
    float* __restrict__ slopes,
    float* __restrict__ intercepts,
    uint32_t num_gpus,
    uint32_t num_metrics,
    uint32_t window_size)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = num_gpus * num_metrics;
    if (idx >= total) return;

    uint32_t gpu    = idx / num_metrics;
    uint32_t metric = idx % num_metrics;

    float n = (float)window_size;

    // Pre-compute Σx and Σx² (closed form)
    float sum_x  = n * (n - 1.0f) / 2.0f;
    float sum_x2 = n * (n - 1.0f) * (2.0f * n - 1.0f) / 6.0f;

    float sum_y  = 0.0f;
    float sum_xy = 0.0f;

    for (uint32_t i = 0; i < window_size; ++i) {
        float y = time_series[ts_index(gpu, metric, i, num_metrics, window_size)];
        sum_y  += y;
        sum_xy += (float)i * y;
    }

    float denom = n * sum_x2 - sum_x * sum_x;
    float slope = (denom > 1e-8f) ? (n * sum_xy - sum_x * sum_y) / denom : 0.0f;
    float intercept = (sum_y - slope * sum_x) / n;

    slopes[idx]     = slope;
    intercepts[idx] = intercept;
}

void launch_trend_detector(
    const float* time_series, float* slopes, float* intercepts,
    uint32_t num_gpus, uint32_t num_metrics, uint32_t window_size,
    cudaStream_t stream)
{
    uint32_t total = num_gpus * num_metrics;
    uint32_t block = 256;
    uint32_t grid  = (total + block - 1) / block;
    kernel_trend<<<grid, block, 0, stream>>>(
        time_series, slopes, intercepts,
        num_gpus, num_metrics, window_size);
}

// =====================================================================
// Kernel: Spectral detector (autocorrelation-based)
//
// One CUDA block per (gpu, metric) pair.
// Threads within the block cooperatively compute autocorrelation
// at multiple lags using shared memory.
//
// The spectral score measures how much the autocorrelation pattern
// changed between the first and second halves of the window.
// A big change means the workload's periodicity shifted — often
// an early sign of a hardware problem (e.g., thermal throttling
// creating periodic dips).
// =====================================================================
__global__
void kernel_spectral(
    const float* __restrict__ time_series,
    float* __restrict__ spectral_scores,
    uint32_t num_gpus,
    uint32_t num_metrics,
    uint32_t window_size,
    uint32_t num_lags)
{
    // One block per (gpu, metric) pair
    uint32_t pair_idx = blockIdx.x;
    uint32_t total = num_gpus * num_metrics;
    if (pair_idx >= total) return;

    uint32_t gpu    = pair_idx / num_metrics;
    uint32_t metric = pair_idx % num_metrics;
    uint32_t tid    = threadIdx.x;

    extern __shared__ float sdata[];  // [2 * num_lags]
    // sdata[0..num_lags-1] = first-half autocorrelation
    // sdata[num_lags..2*num_lags-1] = second-half autocorrelation

    uint32_t half = window_size / 2;
    uint32_t base = gpu * num_metrics * window_size + metric * window_size;

    // Compute mean of first half and second half
    float mean_first = 0.0f, mean_second = 0.0f;
    for (uint32_t i = tid; i < half; i += blockDim.x) {
        mean_first  += time_series[base + i];
        mean_second += time_series[base + half + i];
    }

    // Warp-level reduction for means
    for (int offset = 16; offset > 0; offset >>= 1) {
        mean_first  += __shfl_down_sync(0xffffffff, mean_first, offset);
        mean_second += __shfl_down_sync(0xffffffff, mean_second, offset);
    }

    // Store in shared memory and block-reduce
    if (tid % 32 == 0) {
        atomicAdd(&sdata[2 * num_lags], mean_first);      // temp storage
        atomicAdd(&sdata[2 * num_lags + 1], mean_second);
    }
    __syncthreads();

    if (tid == 0) {
        sdata[2 * num_lags]     /= (float)half;
        sdata[2 * num_lags + 1] /= (float)half;
    }
    __syncthreads();

    float mu_first  = sdata[2 * num_lags];
    float mu_second = sdata[2 * num_lags + 1];

    // Clear shared memory for autocorrelation storage
    if (tid == 0) {
        for (uint32_t l = 0; l < 2 * num_lags; ++l) sdata[l] = 0.0f;
    }
    __syncthreads();

    // Compute autocorrelation at each lag for both halves
    for (uint32_t lag = tid; lag < num_lags; lag += blockDim.x) {
        float ac_first = 0.0f, ac_second = 0.0f;
        float var_first = 0.0f, var_second = 0.0f;

        uint32_t valid = half - lag;
        for (uint32_t i = 0; i < valid; ++i) {
            float v1_f = time_series[base + i] - mu_first;
            float v2_f = time_series[base + i + lag] - mu_first;
            ac_first += v1_f * v2_f;
            var_first += v1_f * v1_f;

            float v1_s = time_series[base + half + i] - mu_second;
            float v2_s = time_series[base + half + i + lag] - mu_second;
            ac_second += v1_s * v2_s;
            var_second += v1_s * v1_s;
        }

        // Normalize
        float norm_f = (var_first > 1e-8f) ? ac_first / var_first : 0.0f;
        float norm_s = (var_second > 1e-8f) ? ac_second / var_second : 0.0f;

        sdata[lag]            = norm_f;
        sdata[num_lags + lag] = norm_s;
    }
    __syncthreads();

    // Thread 0 computes the L2 distance between autocorrelation profiles
    if (tid == 0) {
        float dist = 0.0f;
        for (uint32_t l = 0; l < num_lags; ++l) {
            float diff = sdata[l] - sdata[num_lags + l];
            dist += diff * diff;
        }
        spectral_scores[pair_idx] = sqrtf(dist / (float)num_lags);
    }
}

void launch_spectral_detector(
    const float* time_series, float* spectral_scores,
    uint32_t num_gpus, uint32_t num_metrics, uint32_t window_size,
    uint32_t num_lags, cudaStream_t stream)
{
    uint32_t total = num_gpus * num_metrics;
    uint32_t block = 128;  // threads per block
    // Shared memory: 2 * num_lags + 2 floats (for temp means)
    size_t smem = (2 * num_lags + 2) * sizeof(float);
    kernel_spectral<<<total, block, smem, stream>>>(
        time_series, spectral_scores,
        num_gpus, num_metrics, window_size, num_lags);
}

// =====================================================================
// Kernel: Exponential moving average (EMA) update
//
// One thread per (gpu, metric).
// ema_state[i] = alpha * new_sample[i] + (1 - alpha) * ema_state[i]
// =====================================================================
__global__
void kernel_ema_update(
    const float* __restrict__ new_samples,
    float* __restrict__ ema_state,
    float alpha,
    uint32_t total)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    ema_state[idx] = alpha * new_samples[idx] + (1.0f - alpha) * ema_state[idx];
}

void launch_ema_update(
    const float* new_samples, float* ema_state, float alpha,
    uint32_t num_gpus, uint32_t num_metrics, cudaStream_t stream)
{
    uint32_t total = num_gpus * num_metrics;
    uint32_t block = 256;
    uint32_t grid  = (total + block - 1) / block;
    kernel_ema_update<<<grid, block, 0, stream>>>(
        new_samples, ema_state, alpha, total);
}

// =====================================================================
// Kernel: Health score computation
//
// One CUDA thread per GPU.
// Combines multiple signals into a composite health score [0, 1]:
//   - Z-score penalties: sum of |z| for metrics exceeding threshold
//   - Correlation penalties: broken correlations
//   - Trend penalties: steep slopes on temperature/power
//   - ECC penalties: double-bit errors are severe
//
// health = 1.0 - clamp(penalty_sum / max_penalty, 0, 1)
// =====================================================================
__global__
void kernel_health_score(
    const float* __restrict__ z_scores,
    const float* __restrict__ correlations,
    const float* __restrict__ slopes,
    const float* __restrict__ latest_values,
    float* __restrict__ health_scores,
    float z_threshold,
    float corr_threshold,
    float slope_threshold,
    uint32_t num_gpus,
    uint32_t num_metrics,
    uint32_t num_pairs)
{
    uint32_t gpu = blockIdx.x * blockDim.x + threadIdx.x;
    if (gpu >= num_gpus) return;

    float penalty = 0.0f;
    const float max_penalty = 10.0f;

    // Z-score penalties
    for (uint32_t m = 0; m < num_metrics; ++m) {
        float z = fabsf(z_scores[gpu * num_metrics + m]);
        if (z > z_threshold) {
            penalty += (z - z_threshold) * 0.5f;
        }
    }

    // Correlation penalties
    for (uint32_t p = 0; p < num_pairs; ++p) {
        float corr = correlations[gpu * num_pairs + p];
        if (corr < corr_threshold) {
            penalty += (corr_threshold - corr) * 2.0f;
        }
    }

    // Trend penalties (temperature and power slopes)
    // MetricType::kGpuTemp = 0, kGpuPower = 1
    float temp_slope  = slopes[gpu * num_metrics + 0];
    float power_slope = slopes[gpu * num_metrics + 1];
    if (temp_slope > slope_threshold) {
        penalty += (temp_slope - slope_threshold) * 3.0f;
    }
    if (power_slope > slope_threshold) {
        penalty += (power_slope - slope_threshold) * 2.0f;
    }

    // ECC penalties — double-bit errors are severe
    // MetricType::kEccDoubleBit = 11
    float dbe = latest_values[gpu * num_metrics + 11];
    if (dbe > 0.0f) {
        penalty += dbe * 5.0f;  // each DBE is a big deal
    }

    // Single-bit errors are concerning in quantity
    // MetricType::kEccSingleBit = 10
    float sbe = latest_values[gpu * num_metrics + 10];
    if (sbe > 100.0f) {
        penalty += (sbe - 100.0f) * 0.01f;
    }

    // Clamp and invert
    float score = 1.0f - fminf(penalty / max_penalty, 1.0f);
    health_scores[gpu] = fmaxf(score, 0.0f);
}

void launch_health_score(
    const float* z_scores, const float* correlations,
    const float* slopes, const float* latest_values,
    float* health_scores,
    float z_threshold, float corr_threshold, float slope_threshold,
    uint32_t num_gpus, uint32_t num_metrics, uint32_t num_pairs,
    cudaStream_t stream)
{
    uint32_t block = 256;
    uint32_t grid  = (num_gpus + block - 1) / block;
    kernel_health_score<<<grid, block, 0, stream>>>(
        z_scores, correlations, slopes, latest_values, health_scores,
        z_threshold, corr_threshold, slope_threshold,
        num_gpus, num_metrics, num_pairs);
}

}}  // namespace gs::cuda
