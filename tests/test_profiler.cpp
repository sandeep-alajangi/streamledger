#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

#include "streamledger/stall_profiler.hpp"
#include "test_harness.hpp"

namespace fs = std::filesystem;

SL_TEST(profiler_attributes_all_four_bottleneck_regimes) {
  // 1. Compute-bound healthy pipeline
  {
    streamledger::StallProfiler prof("healthy_compute");
    for (uint64_t s = 0; s < 20; ++s) {
      streamledger::StepTimingRecord r;
      r.step_id = s;
      r.batch_rows = 128;
      r.step_start_ns = s * 10'000'000ULL;
      r.worker_io_ns = 300'000ULL;
      r.worker_preproc_ns = 400'000ULL;
      r.queue_wait_ns = 50'000ULL;       // 0.05 ms wait (hidden behind prefetch!)
      r.h2d_copy_ns = 250'000ULL;        // 0.25 ms H2D
      r.device_compute_ns = 8'500'000ULL;  // 8.5 ms compute
      prof.record_step(r);
    }
    const auto rpt = prof.analyze();
    SL_EXPECT_EQ(std::string(streamledger::stall_cause_name(rpt.dominant_cause)),
                 std::string("DEVICE_COMPUTE"));
    SL_EXPECT_EQ(rpt.compute_bound_steps, 20U);
    SL_EXPECT_TRUE(rpt.accelerator_utilization_pct > 95.0);
  }

  // 2. Storage I/O stall injection
  {
    streamledger::StallProfiler prof("storage_io_stall");
    for (uint64_t s = 0; s < 20; ++s) {
      streamledger::StepTimingRecord r;
      r.step_id = s;
      r.batch_rows = 128;
      r.worker_io_ns = 9'000'000ULL;       // 9 ms slow storage read
      r.worker_preproc_ns = 300'000ULL;    // 0.3 ms fast C++ DAG
      r.queue_wait_ns = 7'000'000ULL;      // 7 ms exposed stall waiting on queue
      r.h2d_copy_ns = 200'000ULL;
      r.device_compute_ns = 2'000'000ULL;
      prof.record_step(r);
    }
    const auto rpt = prof.analyze();
    SL_EXPECT_EQ(std::string(streamledger::stall_cause_name(rpt.dominant_cause)),
                 std::string("STORAGE_IO"));
    SL_EXPECT_EQ(rpt.storage_io_stall_steps, 20U);
  }

  // 3. CPU preprocessing stall injection
  {
    streamledger::StallProfiler prof("cpu_preproc_stall");
    for (uint64_t s = 0; s < 20; ++s) {
      streamledger::StepTimingRecord r;
      r.step_id = s;
      r.batch_rows = 128;
      r.worker_io_ns = 200'000ULL;         // 0.2 ms mmap zero-copy
      r.worker_preproc_ns = 8'500'000ULL;  // 8.5 ms slow Python/CPU transform
      r.queue_wait_ns = 6'500'000ULL;      // 6.5 ms exposed stall waiting on queue
      r.h2d_copy_ns = 200'000ULL;
      r.device_compute_ns = 2'000'000ULL;
      prof.record_step(r);
    }
    const auto rpt = prof.analyze();
    SL_EXPECT_EQ(std::string(streamledger::stall_cause_name(rpt.dominant_cause)),
                 std::string("CPU_PREPROC"));
    SL_EXPECT_EQ(rpt.cpu_preproc_stall_steps, 20U);
  }

  // 4. Host-to-device copy stall injection
  {
    streamledger::StallProfiler prof("h2d_stall");
    for (uint64_t s = 0; s < 20; ++s) {
      streamledger::StepTimingRecord r;
      r.step_id = s;
      r.batch_rows = 128;
      r.worker_io_ns = 200'000ULL;
      r.worker_preproc_ns = 200'000ULL;
      r.queue_wait_ns = 100'000ULL;
      r.h2d_copy_ns = 6'000'000ULL;        // 6 ms unpinned synchronous H2D copy
      r.device_compute_ns = 2'000'000ULL;
      prof.record_step(r);
    }
    const auto rpt = prof.analyze();
    SL_EXPECT_EQ(std::string(streamledger::stall_cause_name(rpt.dominant_cause)),
                 std::string("H2D_COPY"));
    SL_EXPECT_EQ(rpt.h2d_copy_stall_steps, 20U);
  }
}

SL_TEST(profiler_exports_compact_chrome_perfetto_trace) {
  streamledger::StallProfiler prof("perfetto_test");
  for (uint64_t s = 0; s < 10; ++s) {
    streamledger::StepTimingRecord r;
    r.step_id = s;
    r.batch_rows = 64;
    r.step_start_ns = 1'000'000'000ULL + s * 5'000'000ULL;
    r.worker_io_ns = 400'000ULL;
    r.worker_preproc_ns = 300'000ULL;
    r.queue_wait_ns = 50'000ULL;
    r.h2d_copy_ns = 200'000ULL;
    r.device_compute_ns = 4'500'000ULL;
    prof.record_step(r);
  }

  const auto trace_path =
      fs::temp_directory_path() / "streamledger_test_perfetto_trace.json";
  prof.write_chrome_trace_json(trace_path.string(), 100);

  std::ifstream in(trace_path);
  SL_EXPECT_TRUE(in.good());
  std::string content((std::istreambuf_iterator<char>(in)),
                      std::istreambuf_iterator<char>());
  SL_EXPECT_TRUE(content.find("\"traceEvents\"") != std::string::npos);
  SL_EXPECT_TRUE(content.find("\"device_compute\"") != std::string::npos);
  SL_EXPECT_TRUE(content.find("\"storage_io\"") != std::string::npos);
  SL_EXPECT_TRUE(content.find("\"queue_wait\"") != std::string::npos);
  SL_EXPECT_TRUE(content.size() < 64 * 1024);

  fs::remove(trace_path);
}

int main() {
  return streamledger::test::run_all_tests();
}
