#pragma once

#include "sentinel/types.h"
#include "sentinel/telemetry_collector.h"
#include "sentinel/anomaly_detector.h"
#include "sentinel/digital_twin.h"
#include "sentinel/alert_manager.h"
#include <memory>
#include <thread>
#include <atomic>

namespace gs {

// =====================================================================
// FleetMonitor
//
// Top-level orchestrator that ties together:
//   TelemetryCollector → AnomalyDetector → DigitalTwin → AlertManager
//
// Runs a monitoring loop at the configured sample interval:
//   1. Collect telemetry from all GPUs
//   2. Run CUDA anomaly detection kernels
//   3. Update digital twin models
//   4. Process anomalies into alerts
//   5. Export metrics
//
// The monitor can run in a background thread or be driven manually
// (step-by-step) for testing.
// =====================================================================

class FleetMonitor {
public:
    explicit FleetMonitor(const FleetConfig& config);
    ~FleetMonitor();

    FleetMonitor(const FleetMonitor&) = delete;
    FleetMonitor& operator=(const FleetMonitor&) = delete;

    // Start the monitoring loop in a background thread
    void start();

    // Stop the background monitoring loop
    void stop();

    // Run a single monitoring cycle (for testing / manual control)
    void step();

    // ---- accessors ----
    TelemetryCollector& collector() { return *collector_; }
    AnomalyDetector& detector() { return *detector_; }
    DigitalTwin& twin() { return *twin_; }
    AlertManager& alerts() { return *alerts_; }

    const FleetConfig& config() const { return config_; }
    const FleetMetrics& metrics() const { return metrics_; }

    // Is the monitor running?
    bool running() const { return running_.load(); }

    // How many cycles have been completed?
    uint64_t cycles() const { return cycles_.load(); }

    // Register an alert callback
    void on_alert(AlertManager::AlertCallback callback);

private:
    FleetConfig config_;
    FleetMetrics metrics_;

    std::unique_ptr<TelemetryCollector> collector_;
    std::unique_ptr<AnomalyDetector>    detector_;
    std::unique_ptr<DigitalTwin>        twin_;
    std::unique_ptr<AlertManager>       alerts_;

    std::thread monitor_thread_;
    std::atomic<bool> running_{false};
    std::atomic<uint64_t> cycles_{0};

    void monitor_loop();
};

}  // namespace gs
