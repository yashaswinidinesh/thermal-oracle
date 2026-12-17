#pragma once

#include "sentinel/types.h"
#include <vector>
#include <deque>
#include <unordered_map>
#include <mutex>
#include <functional>

namespace gs {

// =====================================================================
// AlertManager
//
// Converts anomalies into alerts with severity classification,
// deduplication, and cooldown. Maintains an alert history for
// pattern analysis.
//
// Alert severity is determined by:
//   - Anomaly severity (0.0-1.0)
//   - Metric type (ECC double-bit errors are always critical+)
//   - Recurrence (repeated anomalies on same GPU escalate severity)
//   - Digital twin state (low health score escalates)
//
// Deduplication: same (gpu_id, metric, anomaly_type) alerts are
// suppressed within the cooldown window to prevent alert storms.
// =====================================================================

class AlertManager {
public:
    using AlertCallback = std::function<void(const Alert&)>;

    explicit AlertManager(const FleetConfig& config);

    // Register a callback for new alerts (e.g., webhook, log, pager)
    void on_alert(AlertCallback callback);

    // Process a batch of anomalies from the detector.
    // Applies severity classification, dedup, and fires alerts.
    void process_anomalies(
        const std::vector<Anomaly>& anomalies,
        const std::vector<TwinState>& twin_states
    );

    // Acknowledge an alert (stops escalation for that alert)
    bool acknowledge(AlertId id);

    // Get recent alerts (up to max_count, most recent first)
    std::vector<Alert> recent_alerts(size_t max_count = 50) const;

    // Get active (unacknowledged) alerts
    std::vector<Alert> active_alerts() const;

    // Get alert count by severity
    uint64_t count_by_severity(AlertSeverity sev) const;

    // Total alerts fired
    uint64_t total_alerts() const { return next_alert_id_; }

private:
    FleetConfig config_;
    AlertId next_alert_id_ = 0;

    // Alert history (bounded deque)
    std::deque<Alert> history_;
    static constexpr size_t kMaxHistory = 10000;

    // Dedup: last alert time per (gpu_id, metric, anomaly_type)
    struct DedupKey {
        GpuId gpu_id;
        MetricType metric;
        AnomalyType anomaly_type;
        bool operator==(const DedupKey& o) const {
            return gpu_id == o.gpu_id && metric == o.metric
                && anomaly_type == o.anomaly_type;
        }
    };
    struct DedupHash {
        size_t operator()(const DedupKey& k) const {
            size_t h = std::hash<uint32_t>{}(k.gpu_id);
            h ^= std::hash<uint32_t>{}(static_cast<uint32_t>(k.metric)) << 8;
            h ^= std::hash<uint32_t>{}(static_cast<uint32_t>(k.anomaly_type)) << 16;
            return h;
        }
    };
    std::unordered_map<DedupKey, Timestamp, DedupHash> last_alert_time_;

    // Recurrence tracking: count of anomalies per (gpu, metric) in last N minutes
    std::unordered_map<DedupKey, uint32_t, DedupHash> recurrence_count_;

    // Registered callbacks
    std::vector<AlertCallback> callbacks_;

    // Severity counters
    uint64_t severity_counts_[4] = {0, 0, 0, 0};

    mutable std::mutex mutex_;

    AlertSeverity classify_severity(
        const Anomaly& anomaly,
        const TwinState& twin_state
    ) const;

    bool is_in_cooldown(const DedupKey& key) const;
    void fire_alert(Alert alert);
};

}  // namespace gs
