#ifndef STREAMLEDGER_STALL_PROFILER_HPP
#define STREAMLEDGER_STALL_PROFILER_HPP

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace streamledger {

/// Root-cause stall classification emitted automatically per step and per run.
enum class StallCause : uint8_t {
  kDeviceCompute = 0,  // Healthy compute-bound step (input pipeline fully hidden)
  kStorageIo = 1,      // Prefetch starved due to storage / shard read latency
  kCpuPreproc = 2,     // Prefetch starved due to host CPU / preprocessing latency
  kH2DCopy = 3,        // Host-to-device copy dominates step idle time
};

const char* stall_cause_name(StallCause cause) noexcept;

/// Nanosecond stage timestamps and durations for a single training step.
struct StepTimingRecord {
  uint64_t step_id{0};
  uint64_t batch_rows{0};

  // Absolute steady-clock timestamps (ns) for Chrome/Perfetto timeline export.
  uint64_t step_start_ns{0};

  // Background worker pipeline stage durations observed for this batch (ns).
  uint64_t worker_io_ns{0};
  uint64_t worker_preproc_ns{0};

  // Critical-path step timeline durations (ns).
  uint64_t queue_wait_ns{0};      // Exposed stall waiting on iterator next()
  uint64_t h2d_copy_ns{0};        // Host-to-device transfer duration
  uint64_t device_compute_ns{0};  // Accelerator fwd+bwd+opt duration

  // Derived attribution computed automatically by StallProfiler.
  StallCause attributed_cause{StallCause::kDeviceCompute};
};

struct StagePercentilesMs {
  double mean_ms{0.0};
  double p50_ms{0.0};
  double p95_ms{0.0};
  double p99_ms{0.0};
};

/// Run-level automated stall attribution report.
struct StallAttributionReport {
  uint64_t num_steps{0};
  StallCause dominant_cause{StallCause::kDeviceCompute};
  double accelerator_utilization_pct{0.0};
  double exposed_input_stall_pct{0.0};
  double steps_per_sec{0.0};

  uint64_t compute_bound_steps{0};
  uint64_t storage_io_stall_steps{0};
  uint64_t cpu_preproc_stall_steps{0};
  uint64_t h2d_copy_stall_steps{0};

  StagePercentilesMs worker_io;
  StagePercentilesMs worker_preproc;
  StagePercentilesMs queue_wait;
  StagePercentilesMs h2d_copy;
  StagePercentilesMs device_compute;
  StagePercentilesMs step_total;

  std::string recommendation;
  std::string to_json() const;
};

/// Nanosecond pipeline profiler that correlates host input stages with
/// accelerator step boundaries, auto-attributes input stalls, and exports
/// Chrome/Perfetto JSON traces.
class StallProfiler {
 public:
  explicit StallProfiler(std::string run_name = "streamledger_run");

  /// Classifies a single step record into STORAGE_IO, CPU_PREPROC, H2D_COPY,
  /// or DEVICE_COMPUTE.
  static StallCause classify_step(const StepTimingRecord& rec) noexcept;

  /// Records one training step (thread-safe).
  void record_step(StepTimingRecord rec);

  /// Clears all recorded steps.
  void reset();

  size_t num_steps() const;
  std::vector<StepTimingRecord> records() const;

  /// Computes stage percentiles, accelerator utilization, dominant bottleneck,
  /// and actionable remediation guidance.
  StallAttributionReport analyze() const;

  /// Exports a compact Chrome/Perfetto JSON trace (`traceEvents` format)
  /// directly viewable in https://ui.perfetto.dev.
  std::string to_chrome_trace_json(size_t max_steps = 120) const;
  void write_chrome_trace_json(const std::string& path,
                               size_t max_steps = 120) const;

 private:
  std::string run_name_;
  mutable std::mutex mu_;
  std::vector<StepTimingRecord> records_;
};

}  // namespace streamledger

#endif  // STREAMLEDGER_STALL_PROFILER_HPP
