#include "sentinel/alert_manager.h"
#include <sstream>

namespace gs {

AlertManager::AlertManager(const FleetConfig& config)
    : config_(config) {}

void AlertManager::on_alert(AlertCallback callback) {
    std::lock_guard<std::mutex> lock(mutex_);
    callbacks_.push_back(std::move(callback));
}

void AlertManager::process_anomalies(
    const std::vector<Anomaly>& anomalies,
    const std::vector<TwinState>& twin_states)
{
    std::lock_guard<std::mutex> lock(mutex_);

    for (const auto& anomaly : anomalies) {
        DedupKey key{anomaly.gpu_id, anomaly.metric, anomaly.type};

        // Check cooldown
        if (is_in_cooldown(key)) continue;

        // Update recurrence count
        recurrence_count_[key]++;

        // Find twin state for this GPU
        TwinState twin{};
        if (anomaly.gpu_id < twin_states.size()) {
            twin = twin_states[anomaly.gpu_id];
        }

        // Classify severity
        AlertSeverity severity = classify_severity(anomaly, twin);

        // Build alert message
        std::ostringstream msg;
        msg << "[GPU " << anomaly.gpu_id << "] "
            << severity_name(severity) << ": "
            << anomaly.description;

        if (twin.health_score < 0.5f) {
            msg << " | health_score=" << twin.health_score;
        }
        if (twin.hours_to_failure < 2000) {
            msg << " | MTTF=" << twin.hours_to_failure << "h";
        }

        Alert alert{
            next_alert_id_++,
            anomaly.gpu_id,
            severity,
            anomaly.type,
            anomaly.metric,
            anomaly.observed,
            anomaly.expected,
            std::chrono::steady_clock::now(),
            false,
            msg.str()
        };

        fire_alert(std::move(alert));

        // Update dedup timestamp
        last_alert_time_[key] = std::chrono::steady_clock::now();
    }
}

AlertSeverity AlertManager::classify_severity(
    const Anomaly& anomaly, const TwinState& twin) const
{
    // Base severity from anomaly severity score
    AlertSeverity base = AlertSeverity::kInfo;
    if (anomaly.severity > 0.7f) {
        base = AlertSeverity::kCritical;
    } else if (anomaly.severity > 0.4f) {
        base = AlertSeverity::kWarning;
    }

    // ECC double-bit errors are always critical or higher
    if (anomaly.metric == MetricType::kEccDoubleBit) {
        base = std::max(base, AlertSeverity::kCritical);
    }

    // ECC single-bit errors escalate if rate is high
    if (anomaly.metric == MetricType::kEccSingleBit && anomaly.severity > 0.3f) {
        base = std::max(base, AlertSeverity::kWarning);
    }

    // Digital twin state can escalate
    if (twin.health_score < 0.3f) {
        base = std::max(base, AlertSeverity::kCritical);
    } else if (twin.health_score < 0.5f) {
        base = std::max(base, AlertSeverity::kWarning);
    }

    // Throttle imminent is at least warning
    if (twin.throttle_predicted) {
        base = std::max(base, AlertSeverity::kWarning);
    }

    // Recurrence escalation
    DedupKey key{anomaly.gpu_id, anomaly.metric, anomaly.type};
    auto it = recurrence_count_.find(key);
    if (it != recurrence_count_.end() && it->second > 10) {
        // 10+ recurrences: escalate by one level
        uint32_t sev = static_cast<uint32_t>(base);
        if (sev < static_cast<uint32_t>(AlertSeverity::kEmergency)) {
            base = static_cast<AlertSeverity>(sev + 1);
        }
    }

    // MTTF < 500 hours is emergency
    if (twin.hours_to_failure < 500) {
        base = AlertSeverity::kEmergency;
    }

    return base;
}

bool AlertManager::is_in_cooldown(const DedupKey& key) const {
    auto it = last_alert_time_.find(key);
    if (it == last_alert_time_.end()) return false;

    auto elapsed = std::chrono::steady_clock::now() - it->second;
    auto cooldown = std::chrono::milliseconds(config_.alert_cooldown_ms);
    return elapsed < cooldown;
}

void AlertManager::fire_alert(Alert alert) {
    // Update severity counter
    severity_counts_[static_cast<uint32_t>(alert.severity)]++;

    // Store in history
    history_.push_back(alert);
    while (history_.size() > kMaxHistory) {
        history_.pop_front();
    }

    // Notify callbacks
    for (auto& cb : callbacks_) {
        cb(alert);
    }
}

bool AlertManager::acknowledge(AlertId id) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& alert : history_) {
        if (alert.id == id) {
            alert.acknowledged = true;
            return true;
        }
    }
    return false;
}

std::vector<Alert> AlertManager::recent_alerts(size_t max_count) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<Alert> result;
    size_t start = (history_.size() > max_count) ? history_.size() - max_count : 0;
    for (size_t i = start; i < history_.size(); ++i) {
        result.push_back(history_[i]);
    }
    // Reverse to get most recent first
    std::reverse(result.begin(), result.end());
    return result;
}

std::vector<Alert> AlertManager::active_alerts() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<Alert> result;
    for (const auto& alert : history_) {
        if (!alert.acknowledged) {
            result.push_back(alert);
        }
    }
    return result;
}

uint64_t AlertManager::count_by_severity(AlertSeverity sev) const {
    return severity_counts_[static_cast<uint32_t>(sev)];
}

}  // namespace gs
