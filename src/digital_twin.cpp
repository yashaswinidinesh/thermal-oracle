#include "sentinel/digital_twin.h"
#include "cuda/anomaly_kernels.h"
#include <cmath>
#include <algorithm>

namespace gs {

DigitalTwin::DigitalTwin(const FleetConfig& config)
    : config_(config)
{
    uint32_t nm = static_cast<uint32_t>(MetricType::kNumMetrics);
    uint32_t ng = config_.num_gpus;

    // Initialize twin states
    states_.resize(ng);
    for (uint32_t g = 0; g < ng; ++g) {
        states_[g].gpu_id = g;
        states_[g].health_score = 1.0f;
        states_[g].hours_to_failure = 8760;  // 1 year default
        states_[g].throttle_predicted = false;
    }

    // Allocate EMA state on GPU
    cudaMalloc(&d_ema_state_, ng * nm * sizeof(float));
    cudaMemset(d_ema_state_, 0, ng * nm * sizeof(float));

    // Initialize models
    thermal_models_.resize(ng);
    power_models_.resize(ng);
    degradation_.resize(ng);

    cudaStreamCreate(&stream_);
}

DigitalTwin::~DigitalTwin() {
    cudaFree(d_ema_state_);
    cudaStreamDestroy(stream_);
}

void DigitalTwin::update(
    const std::vector<float>& means,
    const std::vector<float>& stddevs,
    const std::vector<float>& slopes,
    const std::vector<float>& health_scores,
    float* d_latest_values)
{
    std::lock_guard<std::mutex> lock(mutex_);

    uint32_t nm = static_cast<uint32_t>(MetricType::kNumMetrics);
    uint32_t ng = config_.num_gpus;

    // Update EMA on GPU
    cuda::launch_ema_update(
        d_latest_values, d_ema_state_, ema_alpha_,
        ng, nm, stream_);
    cudaStreamSynchronize(stream_);

    // Update per-GPU twin states
    for (uint32_t g = 0; g < ng; ++g) {
        auto& state = states_[g];

        // Extract current metric means for this GPU
        float temp_mean  = means[g * nm + 0];
        float power_mean = means[g * nm + 1];
        float util_mean  = means[g * nm + 2];

        // Update thermal and power models
        update_thermal_model(g, means);
        update_power_model(g, means);

        // Predicted values from models
        auto& tm = thermal_models_[g];
        auto& pm = power_models_[g];

        state.predicted_power = pm.p_idle + pm.k_power * util_mean;
        state.predicted_temp  = tm.t_ambient + tm.k_thermal * state.predicted_power;

        // Headroom calculations
        state.thermal_headroom = config_.temp_tdp_limit - temp_mean;
        state.power_headroom   = config_.power_tdp_limit - power_mean;

        // Health score from anomaly detector
        if (g < health_scores.size()) {
            state.health_score = health_scores[g];
        }

        // Throttle prediction: will we hit TDP limit at current trend?
        float temp_slope = slopes[g * nm + 0];
        if (temp_slope > 0.0f && state.thermal_headroom > 0.0f) {
            // Samples until we hit the limit
            float samples_to_throttle = state.thermal_headroom / temp_slope;
            float ms_per_sample = static_cast<float>(config_.ts_config.sample_interval_ms);
            float minutes_to_throttle = samples_to_throttle * ms_per_sample / 60000.0f;
            state.throttle_predicted = (minutes_to_throttle < 30.0f);
        } else {
            state.throttle_predicted = (state.thermal_headroom <= 0.0f);
        }

        // Degradation tracking and MTTF estimation
        update_degradation(g, means, slopes);
        state.hours_to_failure = estimate_hours_to_failure(g);
    }
}

void DigitalTwin::update_thermal_model(GpuId gpu, const std::vector<float>& means) {
    uint32_t nm = static_cast<uint32_t>(MetricType::kNumMetrics);
    auto& tm = thermal_models_[gpu];

    float temp  = means[gpu * nm + 0];
    float power = means[gpu * nm + 1];

    // Simple online update of thermal resistance coefficient
    // T = T_ambient + k_thermal * P
    // k_thermal ≈ (T - T_ambient) / P
    if (power > 10.0f) {
        float k_estimate = (temp - tm.t_ambient) / power;
        // Exponential moving average of coefficient
        tm.k_thermal = 0.95f * tm.k_thermal + 0.05f * k_estimate;
        tm.k_thermal = std::clamp(tm.k_thermal, 0.01f, 1.0f);
    }
}

void DigitalTwin::update_power_model(GpuId gpu, const std::vector<float>& means) {
    uint32_t nm = static_cast<uint32_t>(MetricType::kNumMetrics);
    auto& pm = power_models_[gpu];

    float power = means[gpu * nm + 1];
    float util  = means[gpu * nm + 2];

    // P = P_idle + k_power * utilization
    if (util > 5.0f) {
        // Estimate k_power from observation
        float k_estimate = (power - pm.p_idle) / util;
        pm.k_power = 0.95f * pm.k_power + 0.05f * k_estimate;
        pm.k_power = std::clamp(pm.k_power, 0.1f, 10.0f);
    }

    // Estimate idle power when utilization is low
    if (util < 5.0f) {
        pm.p_idle = 0.95f * pm.p_idle + 0.05f * power;
    }
}

void DigitalTwin::update_degradation(GpuId gpu, const std::vector<float>& means,
                                     const std::vector<float>& slopes)
{
    uint32_t nm = static_cast<uint32_t>(MetricType::kNumMetrics);
    auto& d = degradation_[gpu];

    float temp = means[gpu * nm + 0];
    float ecc_sbe = means[gpu * nm + 10];

    // Accumulate thermal stress (time above safe temperature)
    float safe_temp = config_.temp_tdp_limit - 10.0f;  // 10 degrees of margin
    if (temp > safe_temp) {
        d.cumulative_thermal_stress += (temp - safe_temp);
    }

    // Track ECC error rate
    float ms_per_sample = static_cast<float>(config_.ts_config.sample_interval_ms);
    float hours_elapsed = static_cast<float>(d.samples_tracked) * ms_per_sample / 3600000.0f;
    if (hours_elapsed > 0.1f) {
        d.ecc_rate = ecc_sbe / hours_elapsed;
    }

    d.samples_tracked++;
}

uint32_t DigitalTwin::estimate_hours_to_failure(GpuId gpu) const {
    auto& d = degradation_[gpu];
    auto& state = states_[gpu];

    // Simple degradation model:
    // health_score declining + ECC rate increasing = approaching failure
    //
    // We use a rough model where:
    // - Healthy GPU: >8760 hours (1+ year)
    // - ECC rate > 1/hr: 2000 hours
    // - ECC rate > 10/hr: 500 hours
    // - Health < 0.5: 1000 hours
    // - Health < 0.3: 200 hours
    // - Combined factors reduce further

    float base_hours = 8760.0f;

    // ECC-based reduction
    if (d.ecc_rate > 10.0f) {
        base_hours = std::min(base_hours, 500.0f);
    } else if (d.ecc_rate > 1.0f) {
        base_hours = std::min(base_hours, 2000.0f);
    }

    // Health-based reduction
    if (state.health_score < 0.3f) {
        base_hours = std::min(base_hours, 200.0f);
    } else if (state.health_score < 0.5f) {
        base_hours = std::min(base_hours, 1000.0f);
    }

    // Thermal stress factor
    if (d.cumulative_thermal_stress > 10000.0f) {
        base_hours *= 0.5f;
    }

    return static_cast<uint32_t>(std::max(base_hours, 1.0f));
}

TwinState DigitalTwin::get_state(GpuId gpu_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (gpu_id < states_.size()) {
        return states_[gpu_id];
    }
    return {};
}

std::vector<TwinState> DigitalTwin::get_all_states() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return states_;
}

std::vector<GpuId> DigitalTwin::predict_throttle(uint32_t /* minutes */) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<GpuId> result;
    for (const auto& s : states_) {
        if (s.throttle_predicted) {
            result.push_back(s.gpu_id);
        }
    }
    return result;
}

std::vector<GpuId> DigitalTwin::unhealthy_gpus(float threshold) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<GpuId> result;
    for (const auto& s : states_) {
        if (s.health_score < threshold) {
            result.push_back(s.gpu_id);
        }
    }
    return result;
}

}  // namespace gs
