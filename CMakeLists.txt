cmake_minimum_required(VERSION 3.18)
project(thermal_oracle LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# CUDA architecture targets (Ampere + Hopper)
set(CMAKE_CUDA_ARCHITECTURES 80 86 89 90)

# Options
option(GS_HAS_DCGM "Link against NVIDIA DCGM library" OFF)
option(GS_BUILD_TESTS "Build unit tests" ON)
option(GS_BUILD_BENCHMARKS "Build benchmark binaries" OFF)

# Core library
add_library(gs_core STATIC
    src/cuda/anomaly_kernels.cu
    src/telemetry_collector.cpp
    src/anomaly_detector.cpp
    src/digital_twin.cpp
    src/alert_manager.cpp
    src/fleet_monitor.cpp
    src/metrics_exporter.cpp
)
target_include_directories(gs_core PUBLIC include)
target_link_libraries(gs_core PUBLIC pthread)

if(GS_HAS_DCGM)
    target_compile_definitions(gs_core PUBLIC GS_HAS_DCGM=1)
    target_link_libraries(gs_core PUBLIC dcgm)
endif()

# Main executable
add_executable(gs_monitor src/main.cpp)
target_link_libraries(gs_monitor PRIVATE gs_core)

# Tests
if(GS_BUILD_TESTS)
    add_executable(test_sentinel tests/test_sentinel.cpp)
    target_link_libraries(test_sentinel PRIVATE gs_core)
endif()
