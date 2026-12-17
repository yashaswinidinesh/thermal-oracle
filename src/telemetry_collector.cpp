#include "sentinel/telemetry_collector.h"
#include <cmath>
#include <algorithm>
#include <random>
#include <cstring>

namespace gs {

TelemetryCollector::TelemetryCollector(const FleetConfig& config)
    : config_(config)
{
    uint32_t num_metrics = static_cast<uint32_t>(MetricType::kNumMetrics);
    uint32_t window = config_.ts_config.window_size;

    // Allocate GPU ring buffer
    size_t ts_bytes = config_.num_gpus * num_metrics * window * sizeof(float);
    cudaMalloc(&d_time_series_, ts_bytes);
    cudaMemset(d_time_series_, 0, ts_bytes);

    // Allocate GPU latest values buffer
    size_t latest_bytes = config_.num_gpus * num_metrics * sizeof(float);
    cudaMalloc(&d_latest_values_, latest_bytes);
    cudaMemset(d_latest_values_, 0, latest_bytes);

    // CPU staging buffer
    h_sample_buffer_.resize(config_.num_gpus * num_metrics, 0.0f);

    // Initialize latest samples
    latest_samples_.resize(config_.num_gpus);

    // Create CUDA stream
    cudaStreamCreate(&stream_);

    // Initialize synthetic states
    synthetic_states_.resize(config_.num_gpus);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> temp_dist(40.0f, 55.0f);
    std::uniform_real_distribution<float> power_dist(120.0f, 180.0f);
    std::uniform_real_distribution<float> freq_dist(0.005f, 0.02f);

    for (uint32_t g = 0; g < config_.num_gpus; ++g) {
        auto& s = synthetic_states_[g];
        s.base_temp = temp_dist(rng);
        s.base_power = power_dist(rng);
        s.workload_freq = freq_dist(rng);
        s.workload_phase = static_cast<float>(g) * 0.5f;

        // Make one GPU start degrading (for demo purposes)
        if (g == config_.num_gpus - 1) {
            s.degrading = true;
            s.degradation_rate = 0.002f;
        }
    }
}

TelemetryCollector::~TelemetryCollector() {
    cudaFree(d_time_series_);
    cudaFree(d_latest_values_);
    cudaStreamDestroy(stream_);
}

void TelemetryCollector::collect_samples() {
    std::lock_guard<std::mutex> lock(mutex_);

#ifdef GS_HAS_DCGM
    collect_dcgm_samples();
#else
    generate_synthetic_samples();
#endif

    upload_samples_to_gpu();
    total_samples_++;
}

void TelemetryCollector::generate_synthetic_samples() {
    static std::mt19937 rng(12345);
    std::normal_distribution<float> noise(0.0f, 1.0f);

    uint32_t num_metrics = static_cast<uint32_t>(MetricType::kNumMetrics);
    auto now = std::chrono::steady_clock::now();

    for (uint32_t g = 0; g < config_.num_gpus; ++g) {
        auto& s = synthetic_states_[g];

        // Sinusoidal workload pattern
        s.workload_phase += s.workload_freq;
        float workload = 50.0f + 40.0f * std::sin(s.workload_phase);
        workload = std::clamp(workload, 0.0f, 100.0f);

        // Apply degradation
        float degradation = 0.0f;
        if (s.degrading) {
            degradation = s.degradation_rate * static_cast<float>(total_samples_);
        }

        // GPU utilization
        float util = workload + noise(rng) * 2.0f;
        util = std::clamp(util, 0.0f, 100.0f);

        // Memory utilization (correlated with GPU util, but lagged)
        float mem_util = util * 0.7f + 10.0f + noise(rng) * 3.0f;
        mem_util = std::clamp(mem_util, 0.0f, 100.0f);

        // Power (correlated with utilization)
        float power = s.base_power + util * 1.5f + noise(rng) * 5.0f + degradation * 20.0f;
        power = std::clamp(power, 50.0f, 400.0f);

        // Temperature (correlated with power, with thermal lag)
        float temp = s.base_temp + power * 0.1f + noise(rng) * 1.0f + degradation * 10.0f;
        temp = std::clamp(temp, 20.0f, 100.0f);

        // Memory
        float mem_total = 80.0f * 1024.0f;  // 80 GB
        float mem_used = mem_total * mem_util / 100.0f + noise(rng) * 100.0f;
        mem_used = std::clamp(mem_used, 0.0f, mem_total);

        // Clocks
        float sm_clock = 1500.0f + (100.0f - util) * 2.0f + noise(rng) * 20.0f;
        float mem_clock = 1200.0f + noise(rng) * 10.0f;

        // PCIe bandwidth
        float pcie_rx = util * 50.0f + noise(rng) * 100.0f;
        float pcie_tx = util * 30.0f + noise(rng) * 80.0f;
        pcie_rx = std::max(pcie_rx, 0.0f);
        pcie_tx = std::max(pcie_tx, 0.0f);

        // ECC errors (rare, more frequent on degrading GPU)
        float sbe = static_cast<float>(s.ecc_sbe_count);
        float dbe = static_cast<float>(s.ecc_dbe_count);
        if (s.degrading && total_samples_ % 100 == 0) {
            s.ecc_sbe_count++;
            sbe = static_cast<float>(s.ecc_sbe_count);
        }
        if (s.degrading && total_samples_ % 500 == 0 && total_samples_ > 200) {
            s.ecc_dbe_count++;
            dbe = static_cast<float>(s.ecc_dbe_count);
        }

        // Fill the sample buffer
        uint32_t base = g * num_metrics;
        h_sample_buffer_[base + 0]  = temp;
        h_sample_buffer_[base + 1]  = power;
        h_sample_buffer_[base + 2]  = util;
        h_sample_buffer_[base + 3]  = mem_util;
        h_sample_buffer_[base + 4]  = mem_used;
        h_sample_buffer_[base + 5]  = mem_total;
        h_sample_buffer_[base + 6]  = sm_clock;
        h_sample_buffer_[base + 7]  = mem_clock;
        h_sample_buffer_[base + 8]  = pcie_rx;
        h_sample_buffer_[base + 9]  = pcie_tx;
        h_sample_buffer_[base + 10] = sbe;
        h_sample_buffer_[base + 11] = dbe;

        // Update CPU-side latest sample
        auto& ls = latest_samples_[g];
        ls.gpu_id = g;
        ls.timestamp = now;
        for (uint32_t m = 0; m < num_metrics; ++m) {
            ls.values[m] = h_sample_buffer_[base + m];
        }
    }
}

void TelemetryCollector::upload_samples_to_gpu() {
    uint32_t num_metrics = static_cast<uint32_t>(MetricType::kNumMetrics);
    uint32_t window = config_.ts_config.window_size;

    // Copy latest values to GPU
    cudaMemcpyAsync(d_latest_values_, h_sample_buffer_.data(),
                    config_.num_gpus * num_metrics * sizeof(float),
                    cudaMemcpyHostToDevice, stream_);

    // Write each (gpu, metric) value to the correct ring buffer position
    // We build a contiguous host buffer with the right layout then copy
    // the column at write_pos_ for each (gpu, metric) pair.
    //
    // For simplicity, we do per-metric strided writes.
    // In production, this would be a single CUDA kernel that
    // scatters the values into the right positions.
    for (uint32_t g = 0; g < config_.num_gpus; ++g) {
        for (uint32_t m = 0; m < num_metrics; ++m) {
            size_t offset = ((size_t)g * num_metrics + m) * window + write_pos_;
            float value = h_sample_buffer_[g * num_metrics + m];
            cudaMemcpyAsync(d_time_series_ + offset, &value,
                           sizeof(float), cudaMemcpyHostToDevice, stream_);
        }
    }

    cudaStreamSynchronize(stream_);

    // Advance ring buffer position
    write_pos_ = (write_pos_ + 1) % window;
}

TelemetrySample TelemetryCollector::get_latest_sample(GpuId gpu_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (gpu_id < latest_samples_.size()) {
        return latest_samples_[gpu_id];
    }
    return {};
}

}  // namespace gs
