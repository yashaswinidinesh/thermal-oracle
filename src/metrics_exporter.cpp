#include "sentinel/metrics_exporter.h"
#include <sstream>
#include <iomanip>

namespace gs {

MetricsExporter::MetricsExporter(const std::string& prefix)
    : prefix_(prefix) {}

std::string MetricsExporter::render_prometheus(const FleetMonitor& monitor) const {
    std::string out;
    out.reserve(16384);

    render_telemetry(out, monitor);
    render_anomaly_scores(out, monitor);
    render_health(out, monitor);
    render_alerts(out, monitor);
    render_system(out, monitor);

    return out;
}

void MetricsExporter::render_telemetry(std::string& out, const FleetMonitor& mon) const {
    uint32_t nm = static_cast<uint32_t>(MetricType::kNumMetrics);

    out += "# HELP " + prefix_ + "gpu_metric GPU telemetry metric value\n";
    out += "# TYPE " + prefix_ + "gpu_metric gauge\n";

    for (uint32_t g = 0; g < mon.collector().num_gpus(); ++g) {
        auto sample = mon.collector().get_latest_sample(g);
        for (uint32_t m = 0; m < nm; ++m) {
            out += prefix_ + "gpu_metric{gpu=\"" + std::to_string(g)
                + "\",metric=\"" + metric_name(static_cast<MetricType>(m))
                + "\"} " + std::to_string(sample.values[m]) + "\n";
        }
    }
    out += "\n";
}

void MetricsExporter::render_anomaly_scores(std::string& out, const FleetMonitor& mon) const {
    uint32_t nm = static_cast<uint32_t>(MetricType::kNumMetrics);
    const auto& zs = mon.detector().last_z_scores();
    const auto& corr = mon.detector().last_correlations();

    // Z-scores
    out += "# HELP " + prefix_ + "z_score Z-score of latest sample\n";
    out += "# TYPE " + prefix_ + "z_score gauge\n";
    for (uint32_t g = 0; g < mon.config().num_gpus; ++g) {
        for (uint32_t m = 0; m < nm; ++m) {
            out += prefix_ + "z_score{gpu=\"" + std::to_string(g)
                + "\",metric=\"" + metric_name(static_cast<MetricType>(m))
                + "\"} " + std::to_string(zs[g * nm + m]) + "\n";
        }
    }
    out += "\n";

    // Correlations
    out += "# HELP " + prefix_ + "correlation Pairwise metric correlation\n";
    out += "# TYPE " + prefix_ + "correlation gauge\n";
    for (uint32_t g = 0; g < mon.config().num_gpus; ++g) {
        for (uint32_t p = 0; p < 4; ++p) {
            out += prefix_ + "correlation{gpu=\"" + std::to_string(g)
                + "\",pair=\"" + std::to_string(p)
                + "\"} " + std::to_string(corr[g * 4 + p]) + "\n";
        }
    }
    out += "\n";
}

void MetricsExporter::render_health(std::string& out, const FleetMonitor& mon) const {
    auto states = mon.twin().get_all_states();

    out += "# HELP " + prefix_ + "health_score GPU composite health score\n";
    out += "# TYPE " + prefix_ + "health_score gauge\n";
    for (const auto& s : states) {
        out += prefix_ + "health_score{gpu=\"" + std::to_string(s.gpu_id)
            + "\"} " + std::to_string(s.health_score) + "\n";
    }
    out += "\n";

    out += "# HELP " + prefix_ + "thermal_headroom Degrees below throttle temp\n";
    out += "# TYPE " + prefix_ + "thermal_headroom gauge\n";
    for (const auto& s : states) {
        out += prefix_ + "thermal_headroom{gpu=\"" + std::to_string(s.gpu_id)
            + "\"} " + std::to_string(s.thermal_headroom) + "\n";
    }
    out += "\n";

    out += "# HELP " + prefix_ + "hours_to_failure Predicted MTTF\n";
    out += "# TYPE " + prefix_ + "hours_to_failure gauge\n";
    for (const auto& s : states) {
        out += prefix_ + "hours_to_failure{gpu=\"" + std::to_string(s.gpu_id)
            + "\"} " + std::to_string(s.hours_to_failure) + "\n";
    }
    out += "\n";
}

void MetricsExporter::render_alerts(std::string& out, const FleetMonitor& mon) const {
    out += "# HELP " + prefix_ + "alerts_total Total alerts by severity\n";
    out += "# TYPE " + prefix_ + "alerts_total counter\n";
    for (uint32_t s = 0; s <= 3; ++s) {
        out += prefix_ + "alerts_total{severity=\""
            + severity_name(static_cast<AlertSeverity>(s))
            + "\"} " + std::to_string(mon.alerts().count_by_severity(
                static_cast<AlertSeverity>(s))) + "\n";
    }
    out += "\n";
}

void MetricsExporter::render_system(std::string& out, const FleetMonitor& mon) const {
    const auto& m = mon.metrics();

    out += "# HELP " + prefix_ + "samples_total Total telemetry samples collected\n";
    out += "# TYPE " + prefix_ + "samples_total counter\n";
    out += prefix_ + "samples_total " + std::to_string(m.samples_collected.load()) + "\n\n";

    out += "# HELP " + prefix_ + "anomalies_total Total anomalies detected\n";
    out += "# TYPE " + prefix_ + "anomalies_total counter\n";
    out += prefix_ + "anomalies_total " + std::to_string(m.anomalies_detected.load()) + "\n\n";

    out += "# HELP " + prefix_ + "kernels_total Total CUDA kernels launched\n";
    out += "# TYPE " + prefix_ + "kernels_total counter\n";
    out += prefix_ + "kernels_total " + std::to_string(m.kernels_launched.load()) + "\n\n";

    out += "# HELP " + prefix_ + "cycles_total Monitoring cycles completed\n";
    out += "# TYPE " + prefix_ + "cycles_total counter\n";
    out += prefix_ + "cycles_total " + std::to_string(mon.cycles()) + "\n";
}

std::string MetricsExporter::render_summary(const FleetMonitor& monitor) const {
    std::ostringstream ss;

    ss << "╔══════════════════════════════════════════════════════╗\n"
       << "║           GPU Sentinel — Fleet Health Summary       ║\n"
       << "╠══════════════════════════════════════════════════════╣\n";

    ss << "║ Fleet: " << monitor.config().num_gpus << " GPUs"
       << " | Cycles: " << monitor.cycles()
       << " | Samples: " << monitor.metrics().samples_collected.load()
       << std::string(std::max(0, 10 - static_cast<int>(
           std::to_string(monitor.metrics().samples_collected.load()).length())), ' ')
       << "║\n";

    ss << "╠══════════════════════════════════════════════════════╣\n";

    // Per-GPU health
    auto states = monitor.twin().get_all_states();
    for (const auto& s : states) {
        char health_bar[11];
        int filled = static_cast<int>(s.health_score * 10.0f);
        for (int i = 0; i < 10; ++i) {
            health_bar[i] = (i < filled) ? '#' : '.';
        }
        health_bar[10] = '\0';

        ss << "║ GPU " << std::setw(2) << s.gpu_id
           << " [" << health_bar << "] "
           << std::fixed << std::setprecision(2) << s.health_score
           << " | headroom: " << std::setprecision(1)
           << s.thermal_headroom << "C / "
           << s.power_headroom << "W";

        if (s.throttle_predicted) ss << " THROTTLE!";
        if (s.hours_to_failure < 2000) ss << " MTTF:" << s.hours_to_failure << "h";

        ss << "\n";
    }

    ss << "╠══════════════════════════════════════════════════════╣\n";

    // Alert summary
    ss << "║ Alerts: "
       << "info=" << monitor.alerts().count_by_severity(AlertSeverity::kInfo)
       << " warn=" << monitor.alerts().count_by_severity(AlertSeverity::kWarning)
       << " crit=" << monitor.alerts().count_by_severity(AlertSeverity::kCritical)
       << " emerg=" << monitor.alerts().count_by_severity(AlertSeverity::kEmergency)
       << "\n";

    // Anomaly + kernel stats
    ss << "║ Anomalies: " << monitor.metrics().anomalies_detected.load()
       << " | CUDA kernels: " << monitor.metrics().kernels_launched.load()
       << "\n";

    // Recent alerts (last 5)
    auto recent = monitor.alerts().recent_alerts(5);
    if (!recent.empty()) {
        ss << "╠══════════════════════════════════════════════════════╣\n";
        ss << "║ Recent alerts:                                      \n";
        for (const auto& a : recent) {
            ss << "║  [" << severity_name(a.severity) << "] " << a.message << "\n";
        }
    }

    ss << "╚══════════════════════════════════════════════════════╝\n";

    return ss.str();
}

}  // namespace gs
