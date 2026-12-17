#include "sentinel/fleet_monitor.h"
#include <iostream>

namespace gs {

FleetMonitor::FleetMonitor(const FleetConfig& config)
    : config_(config)
{
    collector_ = std::make_unique<TelemetryCollector>(config);
    detector_  = std::make_unique<AnomalyDetector>(config);
    twin_      = std::make_unique<DigitalTwin>(config);
    alerts_    = std::make_unique<AlertManager>(config);
}

FleetMonitor::~FleetMonitor() {
    stop();
}

void FleetMonitor::on_alert(AlertManager::AlertCallback callback) {
    alerts_->on_alert(std::move(callback));
}

void FleetMonitor::start() {
    if (running_.load()) return;
    running_.store(true);
    monitor_thread_ = std::thread(&FleetMonitor::monitor_loop, this);
}

void FleetMonitor::stop() {
    running_.store(false);
    if (monitor_thread_.joinable()) {
        monitor_thread_.join();
    }
}

void FleetMonitor::step() {
    // 1. Collect telemetry
    collector_->collect_samples();
    metrics_.samples_collected.fetch_add(1);

    // Skip detection until we have enough samples to fill the window
    if (collector_->total_samples() < 32) {
        cycles_.fetch_add(1);
        return;
    }

    // 2. Run anomaly detection (CUDA kernels)
    auto anomalies = detector_->detect(
        collector_->device_time_series(),
        collector_->device_latest_values(),
        config_.ts_config.window_size
    );
    metrics_.kernels_launched.fetch_add(5);  // 5 kernel types launched

    if (!anomalies.empty()) {
        metrics_.anomalies_detected.fetch_add(anomalies.size());
    }

    // 3. Update digital twin
    twin_->update(
        detector_->last_means(),
        detector_->last_stddevs(),
        detector_->last_slopes(),
        detector_->last_health_scores(),
        collector_->device_latest_values()
    );
    metrics_.twin_updates.fetch_add(1);

    // 4. Process anomalies into alerts
    auto twin_states = twin_->get_all_states();
    alerts_->process_anomalies(anomalies, twin_states);
    metrics_.alerts_fired.store(alerts_->total_alerts());

    cycles_.fetch_add(1);
}

void FleetMonitor::monitor_loop() {
    while (running_.load()) {
        auto start = std::chrono::steady_clock::now();

        step();

        // Sleep for the remaining time in the sample interval
        auto elapsed = std::chrono::steady_clock::now() - start;
        auto interval = std::chrono::milliseconds(config_.ts_config.sample_interval_ms);
        if (elapsed < interval) {
            std::this_thread::sleep_for(interval - elapsed);
        }
    }
}

}  // namespace gs
