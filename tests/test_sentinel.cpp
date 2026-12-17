#include "sentinel/types.h"
#include "sentinel/telemetry_collector.h"
#include "sentinel/anomaly_detector.h"
#include "sentinel/digital_twin.h"
#include "sentinel/alert_manager.h"
#include "sentinel/fleet_monitor.h"
#include "sentinel/metrics_exporter.h"

#include <iostream>
#include <cassert>
#include <cmath>
#include <vector>
#include <string>

static int tests_run = 0;
static int tests_passed = 0;

#define TEST(name) \
    do { \
        tests_run++; \
        std::cout << "  TEST " << #name << "... "; \
        try { test_##name(); tests_passed++; std::cout << "PASSED\n"; } \
        catch (const std::exception& e) { std::cout << "FAILED: " << e.what() << "\n"; } \
    } while(0)

#define ASSERT(cond) \
    do { if (!(cond)) throw std::runtime_error("assertion failed: " #cond); } while(0)

#define ASSERT_NEAR(a, b, eps) \
    do { if (std::abs((a) - (b)) > (eps)) { \
        throw std::runtime_error("ASSERT_NEAR failed: " + std::to_string(a) \
            + " vs " + std::to_string(b)); \
    }} while(0)

using namespace gs;

// ---- Test: metric_name ----
void test_metric_names() {
    ASSERT(std::string(metric_name(MetricType::kGpuTemp)) == "gpu_temp_c");
    ASSERT(std::string(metric_name(MetricType::kGpuPower)) == "gpu_power_w");
    ASSERT(std::string(metric_name(MetricType::kEccDoubleBit)) == "ecc_dbe_count");
}

// ---- Test: severity_name ----
void test_severity_names() {
    ASSERT(std::string(severity_name(AlertSeverity::kInfo)) == "info");
    ASSERT(std::string(severity_name(AlertSeverity::kCritical)) == "critical");
    ASSERT(std::string(severity_name(AlertSeverity::kEmergency)) == "emergency");
}

// ---- Test: telemetry collector basic ----
void test_collector_basic() {
    FleetConfig config;
    config.num_gpus = 4;
    config.ts_config.window_size = 64;

    TelemetryCollector collector(config);

    // Collect a few rounds
    for (int i = 0; i < 10; ++i) {
        collector.collect_samples();
    }

    ASSERT(collector.total_samples() == 10);
    ASSERT(collector.num_gpus() == 4);

    // Check that samples have reasonable values
    auto sample = collector.get_latest_sample(0);
    ASSERT(sample.gpu_id == 0);
    ASSERT(sample.values[0] > 20.0f && sample.values[0] < 100.0f);  // temp
    ASSERT(sample.values[1] > 50.0f && sample.values[1] < 400.0f);  // power
    ASSERT(sample.values[2] >= 0.0f && sample.values[2] <= 100.0f);  // util
}

// ---- Test: telemetry ring buffer wraps ----
void test_collector_ring_buffer() {
    FleetConfig config;
    config.num_gpus = 2;
    config.ts_config.window_size = 32;

    TelemetryCollector collector(config);

    // Fill the buffer past its size
    for (int i = 0; i < 50; ++i) {
        collector.collect_samples();
    }

    ASSERT(collector.total_samples() == 50);
    // Write position should have wrapped around
    ASSERT(collector.current_position() == (50 % 32));
}

// ---- Test: anomaly detector initialization ----
void test_detector_init() {
    FleetConfig config;
    config.num_gpus = 4;

    AnomalyDetector detector(config);

    // After init, z-scores should be zero
    ASSERT(detector.last_z_scores().size() == 4 * 12);
    ASSERT(detector.last_health_scores().size() == 4);
}

// ---- Test: anomaly detection pipeline ----
void test_detection_pipeline() {
    FleetConfig config;
    config.num_gpus = 4;
    config.ts_config.window_size = 64;

    TelemetryCollector collector(config);
    AnomalyDetector detector(config);

    // Collect enough data to fill the window
    for (int i = 0; i < 80; ++i) {
        collector.collect_samples();
    }

    // Run detection
    auto anomalies = detector.detect(
        collector.device_time_series(),
        collector.device_latest_values(),
        config.ts_config.window_size);

    // Health scores should be computed
    const auto& health = detector.last_health_scores();
    ASSERT(health.size() == 4);
    for (float h : health) {
        ASSERT(h >= 0.0f && h <= 1.0f);
    }

    // Z-scores should be computed (most should be near zero for normal data)
    const auto& zs = detector.last_z_scores();
    ASSERT(zs.size() == 4 * 12);
}

// ---- Test: digital twin initialization ----
void test_twin_init() {
    FleetConfig config;
    config.num_gpus = 4;

    DigitalTwin twin(config);

    auto state = twin.get_state(0);
    ASSERT(state.gpu_id == 0);
    ASSERT(state.health_score == 1.0f);
    ASSERT(state.hours_to_failure == 8760);
}

// ---- Test: digital twin update ----
void test_twin_update() {
    FleetConfig config;
    config.num_gpus = 4;
    config.ts_config.window_size = 64;

    TelemetryCollector collector(config);
    AnomalyDetector detector(config);
    DigitalTwin twin(config);

    // Run the pipeline a few times
    for (int i = 0; i < 80; ++i) {
        collector.collect_samples();
    }

    detector.detect(
        collector.device_time_series(),
        collector.device_latest_values(),
        config.ts_config.window_size);

    // Update the twin
    twin.update(
        detector.last_means(),
        detector.last_stddevs(),
        detector.last_slopes(),
        detector.last_health_scores(),
        collector.device_latest_values());

    auto state = twin.get_state(0);
    ASSERT(state.thermal_headroom > 0.0f);  // should have some headroom
    ASSERT(state.power_headroom > 0.0f);
    ASSERT(state.predicted_temp > 0.0f);
    ASSERT(state.predicted_power > 0.0f);
}

// ---- Test: alert manager dedup ----
void test_alert_dedup() {
    FleetConfig config;
    config.alert_cooldown_ms = 5000;

    AlertManager alerts(config);

    std::vector<TwinState> twins(1);
    twins[0].gpu_id = 0;
    twins[0].health_score = 0.9f;
    twins[0].hours_to_failure = 8760;

    // Create identical anomalies
    std::vector<Anomaly> anomalies;
    anomalies.push_back({
        0, MetricType::kGpuTemp, AnomalyType::kZScoreSpike,
        0.5f, 85.0f, 60.0f, std::chrono::steady_clock::now(),
        "test anomaly"
    });

    // First batch should fire an alert
    alerts.process_anomalies(anomalies, twins);
    ASSERT(alerts.total_alerts() == 1);

    // Second batch (same anomaly) should be deduped
    alerts.process_anomalies(anomalies, twins);
    ASSERT(alerts.total_alerts() == 1);  // still 1 — deduped
}

// ---- Test: alert severity classification ----
void test_alert_severity() {
    FleetConfig config;
    config.alert_cooldown_ms = 0;  // no cooldown for testing

    AlertManager alerts(config);

    std::vector<TwinState> twins(1);
    twins[0].gpu_id = 0;

    // Test critical: ECC double-bit error
    std::vector<Anomaly> anomalies;
    anomalies.push_back({
        0, MetricType::kEccDoubleBit, AnomalyType::kZScoreSpike,
        0.3f, 1.0f, 0.0f, std::chrono::steady_clock::now(),
        "ECC DBE detected"
    });
    twins[0].health_score = 0.9f;
    twins[0].hours_to_failure = 8760;

    alerts.process_anomalies(anomalies, twins);
    auto recent = alerts.recent_alerts(1);
    ASSERT(!recent.empty());
    ASSERT(recent[0].severity >= AlertSeverity::kCritical);

    // Test emergency: low MTTF
    anomalies.clear();
    anomalies.push_back({
        0, MetricType::kGpuTemp, AnomalyType::kTrendDrift,
        0.8f, 82.0f, 65.0f, std::chrono::steady_clock::now(),
        "temp rising"
    });
    twins[0].hours_to_failure = 100;  // very low
    twins[0].health_score = 0.2f;

    alerts.process_anomalies(anomalies, twins);
    recent = alerts.recent_alerts(1);
    ASSERT(recent[0].severity == AlertSeverity::kEmergency);
}

// ---- Test: fleet monitor end-to-end ----
void test_fleet_monitor_e2e() {
    FleetConfig config;
    config.num_gpus = 4;
    config.ts_config.window_size = 64;
    config.alert_cooldown_ms = 0;

    FleetMonitor monitor(config);

    int alert_count = 0;
    monitor.on_alert([&](const Alert&) { alert_count++; });

    // Run enough cycles
    for (int i = 0; i < 200; ++i) {
        monitor.step();
    }

    ASSERT(monitor.cycles() == 200);
    ASSERT(monitor.metrics().samples_collected.load() == 200);
    ASSERT(monitor.metrics().kernels_launched.load() > 0);

    // Health scores should exist for all GPUs
    auto states = monitor.twin().get_all_states();
    ASSERT(states.size() == 4);
}

// ---- Test: metrics exporter ----
void test_metrics_exporter() {
    FleetConfig config;
    config.num_gpus = 2;
    config.ts_config.window_size = 64;

    FleetMonitor monitor(config);
    for (int i = 0; i < 80; ++i) {
        monitor.step();
    }

    MetricsExporter exporter("gs_");
    std::string prom = exporter.render_prometheus(monitor);

    ASSERT(!prom.empty());
    ASSERT(prom.find("gs_gpu_metric") != std::string::npos);
    ASSERT(prom.find("gs_health_score") != std::string::npos);
    ASSERT(prom.find("gs_alerts_total") != std::string::npos);
    ASSERT(prom.find("gs_samples_total") != std::string::npos);

    std::string summary = exporter.render_summary(monitor);
    ASSERT(!summary.empty());
    ASSERT(summary.find("GPU Sentinel") != std::string::npos);
}

// ---- Test: acknowledge alerts ----
void test_alert_acknowledge() {
    FleetConfig config;
    config.alert_cooldown_ms = 0;

    AlertManager alerts(config);

    std::vector<TwinState> twins(1);
    twins[0].gpu_id = 0;
    twins[0].health_score = 0.9f;
    twins[0].hours_to_failure = 8760;

    std::vector<Anomaly> anomalies;
    anomalies.push_back({
        0, MetricType::kGpuTemp, AnomalyType::kZScoreSpike,
        0.5f, 85.0f, 60.0f, std::chrono::steady_clock::now(),
        "test"
    });

    alerts.process_anomalies(anomalies, twins);
    ASSERT(alerts.active_alerts().size() == 1);

    // Acknowledge
    bool acked = alerts.acknowledge(0);
    ASSERT(acked);
    ASSERT(alerts.active_alerts().empty());
}

int main() {
    std::cout << "GPU Sentinel — Unit Tests\n"
              << "========================\n";

    TEST(metric_names);
    TEST(severity_names);
    TEST(collector_basic);
    TEST(collector_ring_buffer);
    TEST(detector_init);
    TEST(detection_pipeline);
    TEST(twin_init);
    TEST(twin_update);
    TEST(alert_dedup);
    TEST(alert_severity);
    TEST(fleet_monitor_e2e);
    TEST(metrics_exporter);
    TEST(alert_acknowledge);

    std::cout << "\n" << tests_passed << "/" << tests_run << " tests passed.\n";
    return (tests_passed == tests_run) ? 0 : 1;
}
