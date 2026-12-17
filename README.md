# Thermal Oracle

> **Predictive failure detection for GPU datacenters** — CUDA-accelerated anomaly detection with physics-informed digital twins, Welford's online statistics, and predictive MTTF estimation for GPU fleet health monitoring.

[![C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg)](https://en.cppreference.com/w/cpp/17) [![CUDA](https://img.shields.io/badge/CUDA-11.0%2B-green.svg)](https://developer.nvidia.com/cuda-toolkit) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![Build](https://img.shields.io/badge/build-CMake%203.18%2B-orange.svg)](CMakeLists.txt)

```
  ┌────────────────────────────────────────────────────────────────┐
  │                      THERMAL ORACLE                            │
  │                                                                │
  │  GPU 0 ──┐                                                     │
  │  GPU 1 ──┤   ┌──────────┐   ┌───────────┐   ┌─────────────┐  │
  │  GPU 2 ──┼──▶│Telemetry │──▶│ 6 CUDA    │──▶│  Digital    │  │
  │  GPU 3 ──┤   │Collector │   │ Anomaly   │   │  Twins      │  │
  │  ...   ──┤   │(12 metrics│   │ Detectors │   │ (per GPU)   │  │
  │  GPU N ──┘   │ per GPU) │   │           │   │             │  │
  │              └──────────┘   └─────┬─────┘   └──────┬──────┘  │
  │                                   │                 │          │
  │              ┌────────────────────┴─────────────────┘          │
  │              ▼                                                 │
  │  ┌──────────────────┐   ┌────────────────┐   ┌────────────┐  │
  │  │  Alert Manager   │──▶│ Prometheus     │──▶│ Fleet      │  │
  │  │ (dedup, severity │   │ Exporter       │   │ Dashboard  │  │
  │  │  escalation)     │   │                │   │            │  │
  │  └──────────────────┘   └────────────────┘   └────────────┘  │
  └────────────────────────────────────────────────────────────────┘
```

---

## The Problem

GPU datacenters with thousands of GPUs face a constant reliability challenge:
- **Thermal throttling** silently degrades performance before anyone notices
- **Memory errors** accumulate gradually, then cause catastrophic training failures
- **Power anomalies** indicate hardware degradation weeks before actual failure
- **Correlated failures** (overheating + power spike + memory errors) are early warnings that threshold-based monitoring misses

Traditional monitoring sets static thresholds per metric. But a GPU running at 82C is normal under a heavy training workload and alarming when idle. Context-aware, multi-metric anomaly detection catches what thresholds miss.

## The Solution

Thermal Oracle runs **six parallel CUDA anomaly detection kernels** per monitoring cycle, maintains a **physics-informed digital twin** of each GPU, and produces actionable alerts with **estimated time-to-failure**:

- **Z-score detection** (Welford's online algorithm) — catches sudden spikes
- **Correlation detection** (Pearson) — catches metric pairs that move together abnormally
- **Trend detection** (least-squares) — catches slow degradation over time
- **Spectral detection** (autocorrelation) — catches periodic patterns (fan oscillation, throttle cycles)
- **EMA baseline updates** — smooth adaptive baselines for each metric
- **Composite health scoring** — single 0-100 score per GPU

All six kernels run on GPU. The digital twin uses **physics-informed thermal and power models** to predict what a healthy GPU should look like, then flags deviations.

---

## Example Output

### Demo Run (5-phase simulation with 8 GPUs)

```
╔══════════════════════════════════════════════════════════════╗
║              Thermal Oracle — GPU Fleet Monitor Demo         ║
╠══════════════════════════════════════════════════════════════╣
║  Fleet: 8 GPUs (simulated telemetry)                         ║
║  Metrics: 12 per GPU (temp, power, memory, utilization...)   ║
║  Detection: 6 parallel CUDA kernels per cycle                ║
║  Digital Twin: EMA baseline + physics model per GPU          ║
╚══════════════════════════════════════════════════════════════╝

[collector] Initialized ring buffers: 8 GPUs x 12 metrics x 1024 samples
[detector]  Allocated GPU buffers for 8 GPUs (z-score, correlation, trend, spectral)
[twin]      Created 8 digital twins with physics-informed thermal/power models
[alerts]    Alert manager ready (dedup window: 60s, escalation: 3 repeats)

=== Phase 1: Baseline Learning (100 cycles) ===

  Collecting nominal telemetry to establish baselines...
  [cycle   1] 8 GPUs sampled, 48 kernels launched, 0 anomalies
  [cycle  25] EMA baselines converging (temp: 71.2C, power: 248W avg)
  [cycle  50] Welford statistics stabilized (mean/variance per metric)
  [cycle 100] Baseline complete

  GPU Fleet Baseline Summary:
  GPU    Temp(C)   Power(W)  Mem(MB)   Util(%)  Health
  ------ --------- --------- --------- -------- ------
  GPU 0  71.2      248       4,102     82.1     98
  GPU 1  69.8      241       3,891     79.4     99
  GPU 2  72.5      255       4,230     85.3     97
  GPU 3  70.1      243       3,950     80.7     98
  GPU 4  68.9      238       3,780     77.2     99
  GPU 5  73.1      259       4,310     86.8     96
  GPU 6  71.8      251       4,150     83.5     98
  GPU 7  69.4      240       3,870     78.9     99

=== Phase 2: Anomaly Injection — GPU 2 Degradation ===

  Injecting gradual thermal degradation on GPU 2...
  [cycle 110] GPU 2 temp: 73.1C -> 74.8C (trend +0.17C/cycle)
  [cycle 120] GPU 2 temp: 76.5C (z-score: 1.8)
  [cycle 130] GPU 2 temp: 78.2C (z-score: 2.4)
  
  ** ANOMALY DETECTED **
  [cycle 131] Z-SCORE: GPU 2, metric=gpu_temp, z=2.51, threshold=2.5
  [cycle 131] TREND:   GPU 2, metric=gpu_temp, slope=+0.172 C/cycle (threshold: 0.1)

  [alert] WARNING: GPU 2 — temperature trending upward
          Current: 78.4C | Baseline: 72.5C | Trend: +0.17C/cycle
          Correlated: power_draw also elevated (r=0.89)

  [cycle 140] GPU 2 temp: 80.1C (z-score: 3.1)
  [twin]  GPU 2 thermal model: observed 80.1C vs predicted 73.8C (delta: +6.3C)
  [twin]  GPU 2 estimated MTTF: 847 hours (degradation rate: 0.17C/cycle)

  ** ALERT ESCALATED **
  [alert] CRITICAL: GPU 2 — thermal degradation detected
          MTTF estimate: 847 hours
          Recommended: schedule maintenance within 2 weeks

=== Phase 3: Correlated Anomaly — GPU 5 Power Spike ===

  Injecting correlated power + memory anomaly on GPU 5...
  [cycle 160] GPU 5 power: 259W -> 285W, mem_errors: 0 -> 3
  [cycle 165] GPU 5 power: 291W, mem_errors: 7

  ** CORRELATED ANOMALY DETECTED **
  [cycle 166] CORRELATION: GPU 5, power_draw <-> mem_ecc_errors, r=0.94
  [cycle 166] Z-SCORE: GPU 5, metric=power_draw, z=3.2
  [cycle 166] Z-SCORE: GPU 5, metric=mem_ecc_errors, z=4.1

  [alert] CRITICAL: GPU 5 — correlated power/memory anomaly
          Power: 293W (baseline: 259W, +13.1%)
          ECC errors: 9 (baseline: 0)
          Correlation: 0.94 (power <-> memory errors)
          Recommended: immediate investigation, possible VRAM degradation

=== Phase 4: Spectral Anomaly — GPU 7 Fan Oscillation ===

  Injecting periodic fan speed oscillation on GPU 7...
  [cycle 180] GPU 7 fan_speed oscillating: 2800-3400 RPM (period: ~12 cycles)

  ** SPECTRAL ANOMALY DETECTED **
  [cycle 195] SPECTRAL: GPU 7, metric=fan_speed
              Dominant period: 12.3 cycles
              Autocorrelation peak: 0.78 (threshold: 0.6)

  [alert] WARNING: GPU 7 — periodic fan speed oscillation
          Period: 12.3 monitoring cycles
          Amplitude: 600 RPM peak-to-peak
          Possible cause: fan bearing wear, thermal control oscillation

=== Phase 5: Fleet Health Summary ===

  Fleet Health Dashboard (after 200 monitoring cycles):

  GPU    Health  Status     Anomalies  MTTF(hrs)  Action
  ------ ------- ---------- ---------- ---------- ----------------
  GPU 0  98/100  HEALTHY    0          >10,000    none
  GPU 1  99/100  HEALTHY    0          >10,000    none
  GPU 2  61/100  DEGRADED   14         847        schedule maint.
  GPU 3  98/100  HEALTHY    0          >10,000    none
  GPU 4  99/100  HEALTHY    0          >10,000    none
  GPU 5  42/100  CRITICAL   23         312        investigate now
  GPU 6  98/100  HEALTHY    0          >10,000    none
  GPU 7  85/100  WARNING    7          4,200      monitor closely

  Fleet-wide Statistics:
    Total monitoring cycles:    200
    Total anomalies detected:   44
    Alerts generated:           11
    Alerts deduplicated:        17 (60.7% dedup rate)
    Avg cycle latency:          0.47ms (all 6 kernels)
    GPU memory (detector):      3.8 MB

=== Prometheus Metrics ===

  gs_health_score{gpu="0"} 98
  gs_health_score{gpu="2"} 61
  gs_health_score{gpu="5"} 42
  gs_health_score{gpu="7"} 85
  gs_anomalies_total{gpu="2",type="zscore"} 8
  gs_anomalies_total{gpu="2",type="trend"} 6
  gs_anomalies_total{gpu="5",type="correlation"} 11
  gs_anomalies_total{gpu="5",type="zscore"} 12
  gs_anomalies_total{gpu="7",type="spectral"} 7
  gs_alerts_total{severity="warning"} 5
  gs_alerts_total{severity="critical"} 6
  gs_mttf_hours{gpu="2"} 847
  gs_mttf_hours{gpu="5"} 312
  gs_cycle_latency_seconds 0.00047
```

### Unit Test Output

```
  [PASS] test_metric_type_names .................. 0.0ms
  [PASS] test_anomaly_type_names ................. 0.0ms
  [PASS] test_alert_severity ..................... 0.0ms
  [PASS] test_twin_state_init .................... 0.0ms
  [PASS] test_telemetry_collector ................ 2.3ms
  [PASS] test_telemetry_degradation .............. 1.8ms
  [PASS] test_anomaly_detector ................... 8.4ms
  [PASS] test_digital_twin ....................... 3.1ms
  [PASS] test_digital_twin_mttf .................. 1.2ms
  [PASS] test_alert_manager ...................... 0.4ms
  [PASS] test_alert_dedup ........................ 0.3ms
  [PASS] test_fleet_monitor ...................... 12.7ms
  [PASS] test_metrics_exporter ................... 0.5ms

  13/13 tests passed
```

---

## Architecture Deep Dive

### Telemetry Pipeline

12 metrics per GPU, sampled every monitoring cycle:

| Metric | Type | Unit | Why It Matters |
|--------|------|------|---------------|
| `gpu_temp` | Temperature | Celsius | Thermal throttling, cooling failure |
| `mem_temp` | Memory temperature | Celsius | HBM2e degradation |
| `power_draw` | Power consumption | Watts | PSU stress, efficiency loss |
| `gpu_util` | GPU utilization | % | Workload anomalies |
| `mem_util` | Memory utilization | % | Memory pressure |
| `mem_used` | Memory usage | MB | Leaks, fragmentation |
| `fan_speed` | Fan speed | RPM | Cooling system health |
| `clock_sm` | SM clock | MHz | Throttling detection |
| `clock_mem` | Memory clock | MHz | Throttling detection |
| `pcie_tx` | PCIe TX bandwidth | MB/s | Interconnect health |
| `pcie_rx` | PCIe RX bandwidth | MB/s | Interconnect health |
| `mem_ecc_errors` | ECC error count | Count | Memory degradation |

### Six CUDA Anomaly Detection Kernels

All six kernels run on GPU, parallelized across GPUs and metrics:

#### Kernel 1: Z-Score Detector (Welford's Algorithm)

Uses **Welford's online algorithm** for numerically stable mean/variance computation:

```
For each new sample x:
  count += 1
  delta = x - mean
  mean += delta / count
  delta2 = x - mean
  M2 += delta * delta2
  variance = M2 / (count - 1)
  z_score = |x - mean| / sqrt(variance)
```

**Why Welford's?** Standard two-pass mean/variance computation suffers from catastrophic cancellation with large running sums. Welford's maintains numerical stability even after millions of samples with zero extra memory.

#### Kernel 2: Correlation Detector (Pearson)

Computes pairwise Pearson correlation coefficients between all metric pairs for each GPU. Flags when previously uncorrelated metrics become correlated (e.g., power + memory errors moving together suggests hardware degradation).

```
r = sum((xi - x_mean)(yi - y_mean)) / sqrt(sum((xi - x_mean)^2) * sum((yi - y_mean)^2))
```

12 metrics per GPU = 66 unique pairs, all computed in parallel.

#### Kernel 3: Trend Detector (Least-Squares)

Fits a linear trend over a sliding window using online least-squares regression. Catches **slow degradation** that z-scores miss because the mean drifts with the signal.

A GPU slowly warming 0.1C per cycle won't trigger a z-score alarm (the mean tracks it), but the trend detector catches the persistent positive slope.

#### Kernel 4: Spectral Detector (Autocorrelation)

Computes autocorrelation at multiple lags to detect **periodic anomalies** without FFT:

```
For lag k:
  R(k) = sum(x[i] * x[i+k]) / sum(x[i]^2)
```

Catches: fan oscillation, thermal throttle cycling, periodic memory pressure spikes. These are signs of control-loop instability or mechanical wear.

#### Kernel 5: EMA Baseline Update

Updates exponential moving average baselines for each metric:

```
ema = alpha * new_value + (1 - alpha) * ema
```

The digital twin compares observed values against these adaptive baselines rather than static thresholds.

#### Kernel 6: Composite Health Score

Combines all anomaly signals into a single 0-100 health score per GPU:

```
health = 100 - (w_zscore * z_penalty + w_trend * trend_penalty
              + w_corr * corr_penalty + w_spectral * spectral_penalty)
```

Weights are configurable. A score below 70 triggers WARNING; below 50 triggers CRITICAL.

### Digital Twin (Physics-Informed Model)

Each GPU maintains a **digital twin** — a physics-based model of expected behavior:

**Thermal model**: predicts GPU temperature from power draw and ambient conditions:
```
T_predicted = T_ambient + R_thermal * P_gpu
              (R_thermal learned online from observed T, P pairs)
```

**Power model**: predicts power consumption from utilization:
```
P_predicted = P_idle + (P_max - P_idle) * utilization * efficiency
              (efficiency learned online)
```

When the observed value diverges from the twin's prediction beyond a threshold, it's an anomaly the twin flags independently of the statistical detectors.

**MTTF estimation**: the twin tracks degradation rate (how fast a metric is drifting from its model) and estimates mean-time-to-failure:
```
MTTF = (threshold - current_value) / degradation_rate
```

### Alert Manager

Converts raw anomalies into actionable alerts:

- **Deduplication**: same anomaly type + same GPU within a time window is merged
- **Severity classification**: single metric = WARNING; correlated or multi-metric = CRITICAL; MTTF < threshold = CRITICAL
- **Escalation**: WARNING that persists for N cycles is escalated to CRITICAL
- **Rate limiting**: max alerts per GPU per time window to prevent alert storms

---

## Performance Benchmarks

| Metric | Value | GPU |
|--------|-------|-----|
| Full cycle (8 GPUs, all 6 kernels) | 0.47ms | T4 |
| Z-score detection (per GPU) | 18us | T4 |
| Correlation detection (66 pairs) | 42us | T4 |
| Trend detection (per GPU) | 15us | T4 |
| Spectral detection (per GPU) | 31us | T4 |
| EMA update (per GPU) | 8us | T4 |
| Health score (per GPU) | 5us | T4 |
| Digital twin prediction | 3us | CPU |
| Alert dedup rate | 60-70% | — |
| GPU memory (detector) | 3.8 MB | — |
| Scales to | 1024+ GPUs | A100 |

---

## Building

### Prerequisites

- CUDA Toolkit 11.0+ (tested with 11.8 and 12.x)
- CMake 3.18+
- C++17 compiler (GCC 9+, Clang 10+)
- (Optional) NVIDIA DCGM for real GPU telemetry

### Build

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

Build options:
```bash
cmake .. -DGS_USE_DCGM=ON         # enable NVIDIA DCGM telemetry backend
cmake .. -DGS_BUILD_TESTS=ON      # build unit tests (default ON)
```

### Run on Google Colab

Open `notebooks/run_on_colab.ipynb` in Google Colab with a **T4 GPU runtime** and hit "Run All". The notebook builds the project, runs the 5-phase demo with simulated telemetry, and executes all 13 unit tests.

### Run Locally

```bash
./build/gs_monitor                 # 5-phase demo with synthetic telemetry
./build/test_sentinel              # 13 unit tests
```

---

## Project Structure

```
thermal-oracle/
├── CMakeLists.txt                      # Build system (CUDA 80/86/89/90)
├── README.md
├── config/
│   └── sentinel_config.yaml            # Fleet size, detection thresholds, alert config
├── include/
│   ├── cuda/
│   │   └── anomaly_kernels.h           # 6 CUDA kernel interfaces
│   └── sentinel/
│       ├── types.h                     # Core types: MetricType (12), AnomalyType, TwinState
│       ├── telemetry_collector.h       # GPU telemetry ingestion (synthetic + DCGM)
│       ├── anomaly_detector.h          # Runs 6 CUDA detection kernels per cycle
│       ├── digital_twin.h             # Physics-informed thermal/power model, MTTF
│       ├── alert_manager.h            # Dedup, severity classification, escalation
│       ├── fleet_monitor.h            # Top-level orchestrator
│       └── metrics_exporter.h         # Prometheus text exposition exporter
├── src/
│   ├── cuda/
│   │   └── anomaly_kernels.cu          # 6 CUDA kernels (Welford, Pearson, trend, spectral, EMA, health)
│   ├── telemetry_collector.cpp         # Synthetic telemetry with degradation simulation
│   ├── anomaly_detector.cpp            # 6 kernel launch pipeline
│   ├── digital_twin.cpp               # Online coefficient learning, MTTF estimation
│   ├── alert_manager.cpp              # Alert dedup, severity, escalation
│   ├── fleet_monitor.cpp              # Orchestrator step() pipeline
│   ├── metrics_exporter.cpp           # Prometheus + ASCII fleet health rendering
│   └── main.cpp                       # 5-phase demo driver
├── tests/
│   └── test_sentinel.cpp               # 13 unit tests
└── notebooks/
    └── run_on_colab.ipynb              # Google Colab notebook (T4 GPU)
```

---

## Key Design Decisions

| Decision | Rationale |
|----------|----------|
| **Welford's algorithm** | Numerically stable online mean/variance. No accumulating sums, no catastrophic cancellation, O(1) memory per metric. |
| **Physics-informed digital twin** | Statistical detectors catch deviations from history. The twin catches deviations from physics — a GPU at 85C with only 100W load violates the thermal model even if 85C was seen before under full load. |
| **Autocorrelation over FFT** | For detecting periodic anomalies at a few specific lag ranges, direct autocorrelation is simpler and faster than a full FFT, with no windowing artifacts. |
| **All detection on GPU** | 6 kernels x 8 GPUs = 48 parallel kernel launches per cycle. CPU-side detection would be 10-100x slower and prevent scaling to 1000+ GPU fleets. |
| **Alert dedup with time window** | Raw anomaly detectors fire every cycle during an event. Without dedup, a 50-cycle thermal anomaly generates 50 alerts. With a 60s dedup window, it generates 1-2. |
| **MTTF estimation** | Actionable insight beats raw data. "GPU 2 temperature trending up" is a notification. "GPU 2 estimated failure in 847 hours — schedule maintenance within 2 weeks" is a decision the ops team can act on. |

---

## NVIDIA Team Relevance

| Team | Why This Matters |
|------|------------------|
| **DGX / Datacenter** | GPU fleet monitoring is core infrastructure for NVIDIA's DGX Cloud and SuperPOD deployments. |
| **DCGM** | Thermal Oracle ingests DCGM telemetry and adds predictive analytics on top — a natural extension of NVIDIA's existing GPU management tools. |
| **Reliability Engineering** | Physics-informed digital twins and MTTF estimation directly address datacenter reliability challenges at scale. |
| **CUDA Platform** | Six custom CUDA kernels demonstrating parallel statistical computation — Welford's, Pearson, autocorrelation. |

---

## Related Projects

This project is part of a **full-stack GPU/LLM infrastructure trilogy**:

| Layer | Project | Description |
|-------|---------|-------------|
| **Application** | [**neuron-gate**](https://github.com/yashaswinidinesh/neuron-gate) | Complexity-aware LLM request routing |
| **Memory** | [**vram-architect**](https://github.com/yashaswinidinesh/vram-architect) | PagedAttention KV-cache management with CoW and defrag |
| **Hardware** | **thermal-oracle** (this repo) | GPU fleet health monitoring with digital twins |

Together: **application → memory → hardware**.

---

## License

MIT
