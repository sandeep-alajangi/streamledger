#include "streamledger/stall_profiler.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace streamledger {

namespace {

StagePercentilesMs compute_percentiles(std::vector<double>& vals_ms) {
  StagePercentilesMs out;
  if (vals_ms.empty()) {
    return out;
  }
  const double sum = std::accumulate(vals_ms.begin(), vals_ms.end(), 0.0);
  out.mean_ms = sum / static_cast<double>(vals_ms.size());
  std::sort(vals_ms.begin(), vals_ms.end());
  auto pct = [&](double q) -> double {
    const size_t idx = static_cast<size_t>(
        std::min(static_cast<double>(vals_ms.size() - 1),
                 std::floor(q * static_cast<double>(vals_ms.size() - 1))));
    return vals_ms[idx];
  };
  out.p50_ms = pct(0.50);
  out.p95_ms = pct(0.95);
  out.p99_ms = pct(0.99);
  return out;
}

std::string json_escape(const std::string& s) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '\\':
        out += "\\\\";
        break;
      case '"':
        out += "\\\"";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20U) {
          out += "\\u00";
          out.push_back(kHex[(c >> 4U) & 0x0FU]);
          out.push_back(kHex[c & 0x0FU]);
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

std::string recommendation_for(StallCause cause) {
  switch (cause) {
    case StallCause::kDeviceCompute:
      return "Pipeline healthy: accelerator is compute-bound with input latency hidden.";
    case StallCause::kStorageIo:
      return "Storage I/O bottleneck: enable warm_start=true, increase prefetch_depth "
             "per Little's Law (depth >= lambda * W_io), and co-locate packed SLSHARD files.";
    case StallCause::kCpuPreproc:
      return "CPU preprocessing bottleneck: compile transforms into native C++20 "
             "Map-Fused DAGs outside the Python GIL and increase C++ worker threads.";
    case StallCause::kH2DCopy:
      return "Host-to-Device transfer bottleneck: enable pinned host buffers and "
             "overlap non-blocking H2D copies on a dedicated transfer stream.";
  }
  return "";
}

}  // namespace

const char* stall_cause_name(StallCause cause) noexcept {
  switch (cause) {
    case StallCause::kDeviceCompute:
      return "DEVICE_COMPUTE";
    case StallCause::kStorageIo:
      return "STORAGE_IO";
    case StallCause::kCpuPreproc:
      return "CPU_PREPROC";
    case StallCause::kH2DCopy:
      return "H2D_COPY";
  }
  return "UNKNOWN";
}

StallProfiler::StallProfiler(std::string run_name)
    : run_name_(std::move(run_name)) {}

StallCause StallProfiler::classify_step(const StepTimingRecord& rec) noexcept {
  const uint64_t total_ns =
      rec.queue_wait_ns + rec.h2d_copy_ns + rec.device_compute_ns;
  if (total_ns == 0) {
    return StallCause::kDeviceCompute;
  }

  const double compute_frac =
      static_cast<double>(rec.device_compute_ns) / static_cast<double>(total_ns);
  const double wait_frac =
      static_cast<double>(rec.queue_wait_ns) / static_cast<double>(total_ns);
  const double h2d_frac =
      static_cast<double>(rec.h2d_copy_ns) / static_cast<double>(total_ns);

  // If device compute accounts for >= 70% of critical-path step time, the
  // accelerator is well-fed (compute-bound).
  if (compute_frac >= 0.70) {
    return StallCause::kDeviceCompute;
  }

  // Exposed input stall: distinguish H2D transfer vs prefetch queue starvation.
  if (h2d_frac >= wait_frac && h2d_frac >= 0.20) {
    return StallCause::kH2DCopy;
  }

  // Queue wait dominates -> correlate with background worker stage timings to
  // pinpoint whether storage I/O or host CPU preprocessing starved the queue!
  if (rec.worker_io_ns >= rec.worker_preproc_ns) {
    return StallCause::kStorageIo;
  }
  return StallCause::kCpuPreproc;
}

void StallProfiler::record_step(StepTimingRecord rec) {
  rec.attributed_cause = classify_step(rec);
  std::lock_guard<std::mutex> lk(mu_);
  records_.push_back(rec);
}

void StallProfiler::reset() {
  std::lock_guard<std::mutex> lk(mu_);
  records_.clear();
}

size_t StallProfiler::num_steps() const {
  std::lock_guard<std::mutex> lk(mu_);
  return records_.size();
}

std::vector<StepTimingRecord> StallProfiler::records() const {
  std::lock_guard<std::mutex> lk(mu_);
  return records_;
}

StallAttributionReport StallProfiler::analyze() const {
  std::vector<StepTimingRecord> snap;
  {
    std::lock_guard<std::mutex> lk(mu_);
    snap = records_;
  }

  StallAttributionReport rpt;
  rpt.num_steps = snap.size();
  if (snap.empty()) {
    rpt.recommendation = recommendation_for(StallCause::kDeviceCompute);
    return rpt;
  }

  std::vector<double> io_ms, pre_ms, wait_ms, h2d_ms, comp_ms, tot_ms;
  io_ms.reserve(snap.size());
  pre_ms.reserve(snap.size());
  wait_ms.reserve(snap.size());
  h2d_ms.reserve(snap.size());
  comp_ms.reserve(snap.size());
  tot_ms.reserve(snap.size());

  uint64_t sum_compute_ns = 0;
  uint64_t sum_exposed_stall_ns = 0;
  uint64_t sum_total_ns = 0;

  for (const auto& s : snap) {
    const uint64_t step_tot =
        s.queue_wait_ns + s.h2d_copy_ns + s.device_compute_ns;
    sum_compute_ns += s.device_compute_ns;
    sum_exposed_stall_ns += (s.queue_wait_ns + s.h2d_copy_ns);
    sum_total_ns += step_tot;

    io_ms.push_back(static_cast<double>(s.worker_io_ns) / 1e6);
    pre_ms.push_back(static_cast<double>(s.worker_preproc_ns) / 1e6);
    wait_ms.push_back(static_cast<double>(s.queue_wait_ns) / 1e6);
    h2d_ms.push_back(static_cast<double>(s.h2d_copy_ns) / 1e6);
    comp_ms.push_back(static_cast<double>(s.device_compute_ns) / 1e6);
    tot_ms.push_back(static_cast<double>(step_tot) / 1e6);

    switch (s.attributed_cause) {
      case StallCause::kDeviceCompute:
        ++rpt.compute_bound_steps;
        break;
      case StallCause::kStorageIo:
        ++rpt.storage_io_stall_steps;
        break;
      case StallCause::kCpuPreproc:
        ++rpt.cpu_preproc_stall_steps;
        break;
      case StallCause::kH2DCopy:
        ++rpt.h2d_copy_stall_steps;
        break;
    }
  }

  rpt.worker_io = compute_percentiles(io_ms);
  rpt.worker_preproc = compute_percentiles(pre_ms);
  rpt.queue_wait = compute_percentiles(wait_ms);
  rpt.h2d_copy = compute_percentiles(h2d_ms);
  rpt.device_compute = compute_percentiles(comp_ms);
  rpt.step_total = compute_percentiles(tot_ms);

  if (sum_total_ns > 0) {
    rpt.accelerator_utilization_pct =
        100.0 * static_cast<double>(sum_compute_ns) / static_cast<double>(sum_total_ns);
    rpt.exposed_input_stall_pct =
        100.0 * static_cast<double>(sum_exposed_stall_ns) / static_cast<double>(sum_total_ns);
    rpt.steps_per_sec =
        static_cast<double>(snap.size()) / (static_cast<double>(sum_total_ns) * 1e-9);
  }

  // Pick dominant cause by highest step blame count.
  struct Pair {
    uint64_t cnt;
    StallCause cause;
  };
  const Pair counts[4] = {
      {rpt.compute_bound_steps, StallCause::kDeviceCompute},
      {rpt.storage_io_stall_steps, StallCause::kStorageIo},
      {rpt.cpu_preproc_stall_steps, StallCause::kCpuPreproc},
      {rpt.h2d_copy_stall_steps, StallCause::kH2DCopy},
  };
  Pair best = counts[0];
  for (int i = 1; i < 4; ++i) {
    if (counts[i].cnt > best.cnt) best = counts[i];
  }
  rpt.dominant_cause = best.cause;
  rpt.recommendation = recommendation_for(best.cause);
  return rpt;
}

std::string StallAttributionReport::to_json() const {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(4);
  oss << "{\n"
      << "  \"num_steps\": " << num_steps << ",\n"
      << "  \"dominant_cause\": \"" << stall_cause_name(dominant_cause) << "\",\n"
      << "  \"accelerator_utilization_pct\": " << accelerator_utilization_pct << ",\n"
      << "  \"exposed_input_stall_pct\": " << exposed_input_stall_pct << ",\n"
      << "  \"steps_per_sec\": " << steps_per_sec << ",\n"
      << "  \"step_counts\": {\n"
      << "    \"DEVICE_COMPUTE\": " << compute_bound_steps << ",\n"
      << "    \"STORAGE_IO\": " << storage_io_stall_steps << ",\n"
      << "    \"CPU_PREPROC\": " << cpu_preproc_stall_steps << ",\n"
      << "    \"H2D_COPY\": " << h2d_copy_stall_steps << "\n"
      << "  },\n"
      << "  \"stage_mean_ms\": {\n"
      << "    \"worker_io\": " << worker_io.mean_ms << ",\n"
      << "    \"worker_preproc\": " << worker_preproc.mean_ms << ",\n"
      << "    \"queue_wait\": " << queue_wait.mean_ms << ",\n"
      << "    \"h2d_copy\": " << h2d_copy.mean_ms << ",\n"
      << "    \"device_compute\": " << device_compute.mean_ms << ",\n"
      << "    \"step_total\": " << step_total.mean_ms << "\n"
      << "  },\n"
      << "  \"stage_p95_ms\": {\n"
      << "    \"queue_wait\": " << queue_wait.p95_ms << ",\n"
      << "    \"h2d_copy\": " << h2d_copy.p95_ms << ",\n"
      << "    \"device_compute\": " << device_compute.p95_ms << ",\n"
      << "    \"step_total\": " << step_total.p95_ms << "\n"
      << "  },\n"
      << "  \"recommendation\": \"" << json_escape(recommendation) << "\"\n"
      << "}";
  return oss.str();
}

std::string StallProfiler::to_chrome_trace_json(size_t max_steps) const {
  std::vector<StepTimingRecord> snap;
  {
    std::lock_guard<std::mutex> lk(mu_);
    snap = records_;
  }
  const size_t limit = std::min(snap.size(), max_steps);

  std::ostringstream oss;
  oss << std::fixed << std::setprecision(2);
  oss << "{\n  \"displayTimeUnit\": \"ms\",\n  \"traceEvents\": [\n";

  // Process & thread metadata for crisp Perfetto / Chrome Trace swimlanes.
  oss << "    {\"name\":\"process_name\",\"ph\":\"M\",\"pid\":1,\"args\":{\"name\":\"Host Input Pipeline ("
      << json_escape(run_name_) << ")\"}},\n";
  oss << "    {\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":1,\"args\":{\"name\":\"1. Storage I/O (C++ Workers)\"}},\n";
  oss << "    {\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":2,\"args\":{\"name\":\"2. CPU Preproc (Fused DAG)\"}},\n";
  oss << "    {\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":3,\"args\":{\"name\":\"3. Prefetch Queue Wait (Exposed Stall)\"}},\n";
  oss << "    {\"name\":\"process_name\",\"ph\":\"M\",\"pid\":2,\"args\":{\"name\":\"Accelerator Timeline\"}},\n";
  oss << "    {\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":2,\"tid\":1,\"args\":{\"name\":\"4. H2D Transfer\"}},\n";
  oss << "    {\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":2,\"tid\":2,\"args\":{\"name\":\"5. Device Compute (MPS/CUDA)\"}}";

  uint64_t origin_ns = 0;
  if (limit > 0 && snap[0].step_start_ns > 0) {
    origin_ns = snap[0].step_start_ns;
  }

  double synthetic_cursor_us = 0.0;
  for (size_t i = 0; i < limit; ++i) {
    const auto& s = snap[i];
    const double step_ts_us =
        (origin_ns > 0 && s.step_start_ns >= origin_ns)
            ? static_cast<double>(s.step_start_ns - origin_ns) / 1e3
            : synthetic_cursor_us;

    const double io_us = static_cast<double>(s.worker_io_ns) / 1e3;
    const double pre_us = static_cast<double>(s.worker_preproc_ns) / 1e3;
    const double wait_us = static_cast<double>(s.queue_wait_ns) / 1e3;
    const double h2d_us = static_cast<double>(s.h2d_copy_ns) / 1e3;
    const double comp_us = static_cast<double>(s.device_compute_ns) / 1e3;
    const char* cause = stall_cause_name(s.attributed_cause);

    // Background worker overlap timeline (finishes at or before queue_wait ends).
    const double worker_end_us = step_ts_us + wait_us;
    const double pre_start_us = std::max(0.0, worker_end_us - pre_us);
    const double io_start_us = std::max(0.0, pre_start_us - io_us);

    if (io_us > 0.0) {
      oss << ",\n    {\"name\":\"storage_io\",\"cat\":\"io\",\"ph\":\"X\",\"pid\":1,\"tid\":1,"
          << "\"ts\":" << io_start_us << ",\"dur\":" << io_us
          << ",\"args\":{\"step\":" << s.step_id << ",\"cause\":\"" << cause << "\"}}";
    }
    if (pre_us > 0.0) {
      oss << ",\n    {\"name\":\"cpu_preproc\",\"cat\":\"dag\",\"ph\":\"X\",\"pid\":1,\"tid\":2,"
          << "\"ts\":" << pre_start_us << ",\"dur\":" << pre_us
          << ",\"args\":{\"step\":" << s.step_id << ",\"cause\":\"" << cause << "\"}}";
    }
    oss << ",\n    {\"name\":\"queue_wait\",\"cat\":\"stall\",\"ph\":\"X\",\"pid\":1,\"tid\":3,"
        << "\"ts\":" << step_ts_us << ",\"dur\":" << wait_us
        << ",\"args\":{\"step\":" << s.step_id << ",\"cause\":\"" << cause << "\"}}";

    const double h2d_ts_us = step_ts_us + wait_us;
    oss << ",\n    {\"name\":\"h2d_copy\",\"cat\":\"h2d\",\"ph\":\"X\",\"pid\":2,\"tid\":1,"
        << "\"ts\":" << h2d_ts_us << ",\"dur\":" << h2d_us
        << ",\"args\":{\"step\":" << s.step_id << ",\"rows\":" << s.batch_rows << "}}";

    const double comp_ts_us = h2d_ts_us + h2d_us;
    oss << ",\n    {\"name\":\"device_compute\",\"cat\":\"compute\",\"ph\":\"X\",\"pid\":2,\"tid\":2,"
        << "\"ts\":" << comp_ts_us << ",\"dur\":" << comp_us
        << ",\"args\":{\"step\":" << s.step_id << ",\"cause\":\"" << cause << "\"}}";

    synthetic_cursor_us = comp_ts_us + comp_us;
  }

  oss << "\n  ]\n}\n";
  return oss.str();
}

void StallProfiler::write_chrome_trace_json(const std::string& path,
                                            size_t max_steps) const {
  const std::string json = to_chrome_trace_json(max_steps);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    throw std::runtime_error("Failed to open Perfetto trace output: " + path);
  }
  out.write(json.data(), static_cast<std::streamsize>(json.size()));
  out.flush();
  if (!out) {
    throw std::runtime_error("Failed writing Perfetto trace output: " + path);
  }
}

}  // namespace streamledger
