#include "sentinel/fleet_monitor.h"
#include "sentinel/metrics_exporter.h"
#include <iostream>
#include <iomanip>

using namespace gs;

int main() {
    std::cout << "╔══════════════════════════════════════════════════╗\n"
              << "║          GPU Sentinel — Fleet Health Monitor     ║\n"
              << "║          CUDA-Accelerated Anomaly Detection      ║\n"
              << "╚══════════════════════════════════════════════════╝\n\n";

    // Configure an 8-GPU fleet
    FleetConfig config;
    config.num_gpus = 8;
    config.ts_config.window_size = 256;
    config.ts_config.sample_interval_ms = 100;

    // Anomaly thresholds
    config.z_score_threshold = 3.0f;
    config.correlation_threshold = 0.5f;
    config.trend_slope_threshold = 0.1f;
    config.spectral_change_threshold = 0.3f;

    // Alert settings
    config.alert_cooldown_ms = 2000;

    // GPU limits
    config.temp_tdp_limit = 83.0f;
    config.power_tdp_limit = 300.0f;

    std::cout << "Initializing fleet monitor for " << config.num_gpus << " GPUs...\n";
    std::cout << "  Window size: " << config.ts_config.window_size << " samples\n";
    std::cout << "  Sample interval: " << config.ts_config.sample_interval_ms << " ms\n";
    std::cout << "  Z-score threshold: " << config.z_score_threshold << "\n";
    std::cout << "  Correlation threshold: " << config.correlation_threshold << "\n\n";

    FleetMonitor monitor(config);

    // Register alert callback
    monitor.on_alert([](const Alert& alert) {
        std::cout << "  ALERT [" << severity_name(alert.severity)
                  << "] GPU " << alert.gpu_id << ": "
                  << alert.message << "\n";
    });

    MetricsExporter exporter("gs_");

    // ============================================================
    // Phase 1: Warm-up — fill the time series window
    // ============================================================
    std::cout << "Phase 1: Warming up (filling time-series window)...\n";
    for (uint32_t i = 0; i < config.ts_config.window_size + 32; ++i) {
        monitor.step();
    }
    std::cout << "  Collected " << monitor.collector().total_samples()
              << " sample rounds\n\n";

    // ============================================================
    // Phase 2: Steady-state monitoring
    // ============================================================
    std::cout << "Phase 2: Monitoring for anomalies (500 cycles)...\n";
    for (uint32_t i = 0; i < 500; ++i) {
        monitor.step();

        // Print status every 100 cycles
        if ((i + 1) % 100 == 0) {
            std::cout << "\n--- Cycle " << monitor.cycles() << " ---\n";

            // Print per-GPU health
            auto states = monitor.twin().get_all_states();
            for (const auto& s : states) {
                std::cout << "  GPU " << s.gpu_id
                          << ": health=" << std::fixed << std::setprecision(3)
                          << s.health_score
                          << " temp_headroom=" << std::setprecision(1)
                          << s.thermal_headroom << "C"
                          << " power_headroom=" << s.power_headroom << "W"
                          << " MTTF=" << s.hours_to_failure << "h";
                if (s.throttle_predicted) std::cout << " [THROTTLE PREDICTED]";
                std::cout << "\n";
            }
        }
    }

    // ============================================================
    // Phase 3: Fleet summary
    // ============================================================
    std::cout << "\n" << exporter.render_summary(monitor);

    // ============================================================
    // Phase 4: Show unhealthy GPUs and predictions
    // ============================================================
    auto unhealthy = monitor.twin().unhealthy_gpus(0.8f);
    if (!unhealthy.empty()) {
        std::cout << "\nGPUs below 0.8 health threshold:\n";
        for (auto gpu : unhealthy) {
            auto state = monitor.twin().get_state(gpu);
            std::cout << "  GPU " << gpu
                      << ": health=" << std::fixed << std::setprecision(3)
                      << state.health_score
                      << " MTTF=" << state.hours_to_failure << " hours\n";
        }
    }

    auto will_throttle = monitor.twin().predict_throttle(30);
    if (!will_throttle.empty()) {
        std::cout << "\nGPUs predicted to throttle within 30 minutes:\n";
        for (auto gpu : will_throttle) {
            auto state = monitor.twin().get_state(gpu);
            std::cout << "  GPU " << gpu
                      << ": thermal_headroom=" << std::fixed << std::setprecision(1)
                      << state.thermal_headroom << "C\n";
        }
    }

    // ============================================================
    // Phase 5: Prometheus metrics sample
    // ============================================================
    std::cout << "\n--- Prometheus Metrics (first 40 lines) ---\n";
    std::string prom = exporter.render_prometheus(monitor);
    size_t lines = 0;
    for (size_t i = 0; i < prom.size() && lines < 40; ++i) {
        std::cout << prom[i];
        if (prom[i] == '\n') lines++;
    }
    if (lines >= 40) std::cout << "...(truncated)\n";

    std::cout << "\nDone. Total cycles: " << monitor.cycles()
              << " | Anomalies: " << monitor.metrics().anomalies_detected.load()
              << " | Alerts: " << monitor.metrics().alerts_fired.load()
              << " | CUDA kernels: " << monitor.metrics().kernels_launched.load()
              << "\n";

    return 0;
}
