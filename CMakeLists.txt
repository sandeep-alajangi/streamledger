cmake_minimum_required(VERSION 3.24)
project(streamledger VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(STREAMLEDGER_BUILD_TESTS "Build C++ unit tests" ON)
option(STREAMLEDGER_NATIVE_ARCH "Enable native CPU tuning flags in Release" OFF)
set(STREAMLEDGER_SANITIZER "none" CACHE STRING "Sanitizer mode: none, asan, tsan")
set_property(CACHE STREAMLEDGER_SANITIZER PROPERTY STRINGS "none" "asan" "tsan")

find_package(Threads REQUIRED)

add_library(streamledger_compile_opts INTERFACE)
target_compile_options(streamledger_compile_opts INTERFACE
  -Wall
  -Wextra
  -Wpedantic
)

if(STREAMLEDGER_SANITIZER STREQUAL "asan")
  target_compile_options(streamledger_compile_opts INTERFACE
    -fsanitize=address,undefined
    -fno-omit-frame-pointer
    -g
  )
  target_link_options(streamledger_compile_opts INTERFACE
    -fsanitize=address,undefined
  )
elseif(STREAMLEDGER_SANITIZER STREQUAL "tsan")
  target_compile_options(streamledger_compile_opts INTERFACE
    -fsanitize=thread
    -fno-omit-frame-pointer
    -g
  )
  target_link_options(streamledger_compile_opts INTERFACE
    -fsanitize=thread
  )
endif()

if(STREAMLEDGER_NATIVE_ARCH AND CMAKE_BUILD_TYPE STREQUAL "Release")
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    target_compile_options(streamledger_compile_opts INTERFACE -mcpu=native)
  else()
    target_compile_options(streamledger_compile_opts INTERFACE -march=native)
  endif()
endif()

# Core C++20 static library
add_library(streamledger_core STATIC
  src/readers/arrow_c_abi.cpp
  src/readers/shard_reader.cpp
  src/readers/io_uring_reader.cpp
  src/prefetch/prefetch_engine.cpp
  src/dag/sha256.cpp
  src/dag/dag_compiler.cpp
  src/lineage/lineage_collector.cpp
  src/lineage/batch_combiner.cpp
  src/profiler/stall_profiler.cpp
)
target_include_directories(streamledger_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(streamledger_core
  PUBLIC Threads::Threads
  PRIVATE streamledger_compile_opts
)

# Shared C ABI library for Python ctypes / Apache Arrow C Data Interface bridge
add_library(streamledger_c SHARED
  src/readers/c_api.cpp
)
target_include_directories(streamledger_c PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(streamledger_c
  PRIVATE streamledger_core streamledger_compile_opts
)
set_target_properties(streamledger_c PROPERTIES
  OUTPUT_NAME "streamledger_c"
  VERSION ${PROJECT_VERSION}
  SOVERSION 0
)

# Standalone out-of-process Unix Domain Socket lineage collector daemon
add_executable(streamledger_lineage_daemon src/lineage/lineage_daemon_main.cpp)
target_link_libraries(streamledger_lineage_daemon PRIVATE streamledger_core streamledger_compile_opts)

# Native C++20 benchmark suites
add_executable(streamledger_bench benchmarks/streamledger_bench.cpp)
target_link_libraries(streamledger_bench PRIVATE streamledger_core streamledger_compile_opts)

add_executable(streamledger_scale_bench benchmarks/scale_stress_bench.cpp)
target_link_libraries(streamledger_scale_bench PRIVATE streamledger_core streamledger_compile_opts)

add_executable(streamledger_io_uring_bench benchmarks/io_uring_bench.cpp)
target_link_libraries(streamledger_io_uring_bench PRIVATE streamledger_core streamledger_compile_opts)

if(STREAMLEDGER_BUILD_TESTS)
  enable_testing()

  add_executable(test_readers tests/test_readers.cpp)
  target_link_libraries(test_readers PRIVATE streamledger_core streamledger_c streamledger_compile_opts)
  add_test(NAME test_readers COMMAND test_readers)

  add_executable(test_io_uring tests/test_io_uring.cpp)
  target_link_libraries(test_io_uring PRIVATE streamledger_core streamledger_c streamledger_compile_opts)
  add_test(NAME test_io_uring COMMAND test_io_uring)

  add_executable(test_prefetch tests/test_prefetch.cpp)
  target_link_libraries(test_prefetch PRIVATE streamledger_core streamledger_c streamledger_compile_opts)
  add_test(NAME test_prefetch COMMAND test_prefetch)

  add_executable(test_dag tests/test_dag.cpp)
  target_link_libraries(test_dag PRIVATE streamledger_core streamledger_c streamledger_compile_opts)
  add_test(NAME test_dag COMMAND test_dag)

  add_executable(test_lineage tests/test_lineage.cpp)
  target_link_libraries(test_lineage PRIVATE streamledger_core streamledger_c streamledger_compile_opts)
  add_test(NAME test_lineage COMMAND test_lineage)

  add_executable(test_profiler tests/test_profiler.cpp)
  target_link_libraries(test_profiler PRIVATE streamledger_core streamledger_c streamledger_compile_opts)
  add_test(NAME test_profiler COMMAND test_profiler)
endif()
