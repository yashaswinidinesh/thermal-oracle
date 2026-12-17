#pragma once

#include "sentinel/types.h"
#include "sentinel/fleet_monitor.h"
#include <string>

namespace gs {

// =====================================================================
// MetricsExporter
//
// Renders fleet monitoring data in Prometheus text exposition format.
// Exports:
//   - Per-GPU telemetry (latest values)
//   - Per-GPU anomaly scores (z-scores, correlations, slopes)
//   - Per-GPU health scores and twin predictions
//   - Alert counters by severity
//   - System counters (samples collected, kernels launched, etc.)
// =====================================================================

class MetricsExporter {
public:
    explicit MetricsExporter(const std::string& prefix = "gs_");

    // Render all metrics in Prometheus text exposition format
    std::string render_prometheus(const FleetMonitor& monitor) const;

    // Render a human-readable fleet summary
    std::string render_summary(const FleetMonitor& monitor) const;

private:
    std::string prefix_;

    void render_telemetry(std::string& out, const FleetMonitor& mon) const;
    void render_anomaly_scores(std::string& out, const FleetMonitor& mon) const;
    void render_health(std::string& out, const FleetMonitor& mon) const;
    void render_alerts(std::string& out, const FleetMonitor& mon) const;
    void render_system(std::string& out, const FleetMonitor& mon) const;
};

}  // namespace gs
