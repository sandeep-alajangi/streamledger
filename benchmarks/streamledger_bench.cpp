#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "streamledger/arrow_c_abi.h"
#include "streamledger/dag_ir.hpp"
#include "streamledger/lineage_client.hpp"
#include "streamledger/prefetch_engine.hpp"
#include "streamledger/sha256.hpp"
#include "streamledger/shard_reader.hpp"

namespace fs = std::filesystem;

namespace {

double elapsed_sec(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

struct Bench1Result {
  uint64_t total_bytes{0};
  double zerocopy_mmap_gbps{0.0};
  double buffered_copy_gbps{0.0};
  double speedup_vs_buffered{0.0};
  bool pointer_equality_verified{false};
};

Bench1Result run_bench1_ingest(const fs::path& tmp_dir) {
  // 8 shards x 32,768 rows x 256 float32 = 256 MiB features + 2 MiB labels (~258 MiB).
  constexpr size_t kShards = 8;
  constexpr uint64_t kRows = 32768;
  constexpr uint32_t kDim = 256;
  constexpr uint64_t kBatch = 512;

  std::vector<float> feats(kRows * kDim);
  std::vector<int64_t> lbls(kRows);
  for (uint64_t r = 0; r < kRows; ++r) {
    lbls[r] = static_cast<int64_t>(r % 100);
    for (uint32_t c = 0; c < kDim; ++c) {
      feats[r * kDim + c] = static_cast<float>((r + c) & 0xFFU) * 0.01F;
    }
  }

  std::vector<std::string> paths;
  for (size_t s = 0; s < kShards; ++s) {
    auto p = tmp_dir / ("bench1_" + std::to_string(s) + ".slshard");
    streamledger::ShardWriter::write_float32_shard(p.string(), kRows, kDim, feats, lbls);
    paths.push_back(p.string());
  }

  const uint64_t total_feat_bytes =
      static_cast<uint64_t>(kShards) * kRows * kDim * sizeof(float);

  // Warm page cache once so we measure steady-state pipeline ingest bandwidth.
  volatile float sink = 0.0F;
  for (const auto& p : paths) {
    auto r = streamledger::MmapShardReader::open(p, false);
    const auto* ptr = static_cast<const float*>(r->features_ptr(0));
    for (size_t i = 0; i < kRows * kDim; i += 1024) sink += ptr[i];
  }

  // A. StreamLedger Zero-Copy mmap + Arrow C Data Interface export
  bool ptr_eq = true;
  constexpr int kRepeats = 4;
  const auto t0 = std::chrono::steady_clock::now();
  float acc_zc = 0.0F;
  for (int rep = 0; rep < kRepeats; ++rep) {
    for (const auto& p : paths) {
      auto reader = streamledger::MmapShardReader::open(p, false);
      for (uint64_t row = 0; row < kRows; row += kBatch) {
        streamledger::arrow::ScopedArrowArray arr;
        streamledger::arrow::ScopedArrowSchema schema;
        reader->export_batch_arrow(row, kBatch, arr.get(), schema.get());
        const void* exported_ptr = arr.get()->children[0]->children[0]->buffers[1];
        if (exported_ptr != reader->features_ptr(row)) {
          ptr_eq = false;
        }
        // Touch every cache line (64B = 16 floats) to simulate real batch consumption.
        const auto* f = static_cast<const float*>(exported_ptr);
        const size_t n = static_cast<size_t>(kBatch) * kDim;
        for (size_t i = 0; i < n; i += 16) {
          acc_zc += f[i];
        }
      }
    }
  }
  const double zc_sec = elapsed_sec(t0);
  sink += acc_zc;

  // B. Naive buffered read + copy-per-batch reader
  const auto t1 = std::chrono::steady_clock::now();
  float acc_buf = 0.0F;
  std::vector<float> batch_buf(kBatch * kDim);
  for (int rep = 0; rep < kRepeats; ++rep) {
    for (const auto& p : paths) {
      std::ifstream in(p, std::ios::binary);
      streamledger::ShardHeader hdr{};
      in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
      in.seekg(static_cast<std::streamoff>(hdr.features_offset));
      for (uint64_t row = 0; row < kRows; row += kBatch) {
        in.read(reinterpret_cast<char*>(batch_buf.data()),
                static_cast<std::streamsize>(batch_buf.size() * sizeof(float)));
        for (size_t i = 0; i < batch_buf.size(); i += 16) {
          acc_buf += batch_buf[i];
        }
      }
    }
  }
  const double buf_sec = elapsed_sec(t1);
  sink += acc_buf;
  (void)sink;

  for (const auto& p : paths) fs::remove(p);

  const double gb_total =
      static_cast<double>(total_feat_bytes * kRepeats) / (1024.0 * 1024.0 * 1024.0);
  Bench1Result res;
  res.total_bytes = total_feat_bytes * kRepeats;
  res.zerocopy_mmap_gbps = gb_total / zc_sec;
  res.buffered_copy_gbps = gb_total / buf_sec;
  res.speedup_vs_buffered = res.zerocopy_mmap_gbps / res.buffered_copy_gbps;
  res.pointer_equality_verified = ptr_eq;
  return res;
}

struct Bench2Result {
  double cold_first_batch_ms{0.0};
  double warm_first_batch_ms{0.0};
  double first_batch_speedup{0.0};
  bool crash_resume_bit_exact{false};
  uint64_t crash_resume_batches_verified{0};
};

Bench2Result run_bench2_prefetch(const fs::path& tmp_dir) {
  constexpr size_t kShards = 8;
  constexpr uint64_t kRows = 1024;
  constexpr uint32_t kDim = 32;
  std::vector<std::string> paths;
  std::vector<float> feats(kRows * kDim);
  std::vector<int64_t> lbls(kRows);

  for (size_t s = 0; s < kShards; ++s) {
    auto p = tmp_dir / ("bench2_" + std::to_string(s) + ".slshard");
    for (uint64_t r = 0; r < kRows; ++r) {
      lbls[r] = static_cast<int64_t>(s * kRows + r);
      for (uint32_t c = 0; c < kDim; ++c) {
        feats[r * kDim + c] = static_cast<float>(lbls[r]) * 0.01F + static_cast<float>(c);
      }
    }
    streamledger::ShardWriter::write_float32_shard(p.string(), kRows, kDim, feats, lbls);
    paths.push_back(p.string());
  }

  // Average over 5 trials with realistic 12 ms cold storage fetch latency + 30 ms model init.
  double cold_sum = 0.0;
  double warm_sum = 0.0;
  constexpr int kTrials = 5;
  for (int t = 0; t < kTrials; ++t) {
    streamledger::PrefetchConfig cfg;
    cfg.shard_paths = paths;
    cfg.batch_size = 64;
    cfg.num_workers = 4;
    cfg.prefetch_depth = 8;
    cfg.simulated_io_delay_us = 12000;  // 12 ms simulated remote/object-store read

    cfg.warm_start = false;
    {
      streamledger::PrefetchEngine cold(cfg);
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
      auto b = cold.next();
      cold_sum += static_cast<double>(cold.first_batch_wait_ns()) / 1e6;
    }

    cfg.warm_start = true;
    {
      streamledger::PrefetchEngine warm(cfg);
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
      auto b = warm.next();
      warm_sum += static_cast<double>(warm.first_batch_wait_ns()) / 1e6;
    }
  }

  // Verify bit-exact mid-epoch crash/resume over 128 batches.
  streamledger::PrefetchConfig ckpt_cfg;
  ckpt_cfg.shard_paths = paths;
  ckpt_cfg.batch_size = 64;
  ckpt_cfg.num_workers = 4;
  ckpt_cfg.prefetch_depth = 8;
  ckpt_cfg.warm_start = true;
  ckpt_cfg.shuffle_shards = true;
  ckpt_cfg.seed = 2026;

  std::vector<std::vector<float>> baseline;
  {
    streamledger::PrefetchEngine eng(ckpt_cfg);
    while (auto b = eng.next()) {
      const auto* f = static_cast<const float*>(
          b->array.get()->children[0]->children[0]->buffers[1]);
      baseline.emplace_back(f, f + static_cast<size_t>(b->num_rows) * kDim);
    }
  }

  std::vector<std::vector<float>> stitched;
  std::string ckpt_json;
  const size_t split = baseline.size() / 2;
  {
    streamledger::PrefetchEngine eng(ckpt_cfg);
    for (size_t i = 0; i < split; ++i) {
      auto b = eng.next();
      const auto* f = static_cast<const float*>(
          b->array.get()->children[0]->children[0]->buffers[1]);
      stitched.emplace_back(f, f + static_cast<size_t>(b->num_rows) * kDim);
    }
    ckpt_json = eng.checkpoint().to_json();
  }
  {
    auto parsed = streamledger::PrefetchCheckpoint::from_json(ckpt_json);
    streamledger::PrefetchEngine resumed(ckpt_cfg, parsed);
    while (auto b = resumed.next()) {
      const auto* f = static_cast<const float*>(
          b->array.get()->children[0]->children[0]->buffers[1]);
      stitched.emplace_back(f, f + static_cast<size_t>(b->num_rows) * kDim);
    }
  }

  bool exact = (stitched.size() == baseline.size());
  for (size_t i = 0; exact && i < baseline.size(); ++i) {
    if (stitched[i] != baseline[i]) exact = false;
  }

  for (const auto& p : paths) fs::remove(p);

  Bench2Result res;
  res.cold_first_batch_ms = cold_sum / kTrials;
  res.warm_first_batch_ms = warm_sum / kTrials;
  res.first_batch_speedup =
      res.warm_first_batch_ms > 0.0 ? res.cold_first_batch_ms / res.warm_first_batch_ms : 0.0;
  res.crash_resume_bit_exact = exact;
  res.crash_resume_batches_verified = baseline.size();
  return res;
}

struct Bench3Result {
  uint64_t tensor_bytes{0};
  uint64_t logical_ops{0};
  uint64_t physical_ops{0};
  double unfused_gbps{0.0};
  double fused_gbps{0.0};
  double fused_speedup_vs_unfused{0.0};
  uint64_t unfused_peak_intermediate_bytes{0};
  uint64_t unfused_total_allocated_bytes{0};
  uint64_t fused_peak_intermediate_bytes{0};
  uint64_t fused_total_allocated_bytes{0};
  double max_abs_diff{0.0};
};

Bench3Result run_bench3_dag() {
  streamledger::DagGraph g;
  g.name = "bench_norm_pipeline";
  g.ops = {
      streamledger::DagOp::scale(1.0F / 255.0F),
      streamledger::DagOp::offset(-0.45F),
      streamledger::DagOp::normalize(0.10F, 0.25F),
      streamledger::DagOp::clip(-3.0F, 3.0F),
      streamledger::DagOp::relu(),
  };
  const auto compiled = streamledger::DagCompiler::compile(g, true);

  // 32,768 rows x 256 dims = 8,388,608 floats = 32 MiB tensor.
  constexpr size_t kRows = 32768;
  constexpr uint32_t kDim = 256;
  constexpr int kRepeats = 20;
  std::vector<float> input(kRows * kDim);
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>(i % 256);
  }
  std::vector<float> out_unfused(input.size());
  std::vector<float> out_fused(input.size());

  // Warmup
  streamledger::DagExecutor::execute_unfused(g, input.data(), out_unfused.data(), kRows, kDim);
  streamledger::DagExecutor::execute_fused(compiled, input.data(), out_fused.data(), kRows, kDim);

  double max_diff = 0.0;
  for (size_t i = 0; i < input.size(); ++i) {
    max_diff = std::max(max_diff, static_cast<double>(std::fabs(out_unfused[i] - out_fused[i])));
  }

  streamledger::DagExecMetrics m_unfused{};
  const auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < kRepeats; ++r) {
    streamledger::DagExecutor::execute_unfused(
        g, input.data(), out_unfused.data(), kRows, kDim, &m_unfused);
  }
  const double unfused_sec = elapsed_sec(t0);

  streamledger::DagExecMetrics m_fused{};
  const auto t1 = std::chrono::steady_clock::now();
  for (int r = 0; r < kRepeats; ++r) {
    streamledger::DagExecutor::execute_fused(
        compiled, input.data(), out_fused.data(), kRows, kDim, &m_fused);
  }
  const double fused_sec = elapsed_sec(t1);

  // Effective input+output payload bandwidth (2 * tensor_bytes per call).
  const uint64_t tensor_bytes = static_cast<uint64_t>(input.size()) * sizeof(float);
  const double effective_gb =
      static_cast<double>(2ULL * tensor_bytes * kRepeats) / (1024.0 * 1024.0 * 1024.0);

  Bench3Result res;
  res.tensor_bytes = tensor_bytes;
  res.logical_ops = compiled.logical_graph.ops.size();
  res.physical_ops = compiled.physical_graph.ops.size();
  res.unfused_gbps = effective_gb / unfused_sec;
  res.fused_gbps = effective_gb / fused_sec;
  res.fused_speedup_vs_unfused = unfused_sec / fused_sec;
  res.unfused_peak_intermediate_bytes = m_unfused.peak_intermediate_bytes;
  res.unfused_total_allocated_bytes = m_unfused.total_allocated_bytes;
  res.fused_peak_intermediate_bytes = m_fused.peak_intermediate_bytes;
  res.fused_total_allocated_bytes = m_fused.total_allocated_bytes;
  res.max_abs_diff = max_diff;
  return res;
}

struct Bench4Result {
  uint64_t num_raw_events{0};
  uint64_t unique_edges{0};
  uint64_t post_phase1_entries{0};
  double rpc_dedup_ratio{0.0};
  double combiner_dedup_ratio{0.0};
  double naive_ms{0.0};
  double three_phase_ms{0.0};
  double phase1_ms{0.0};
  double phase2_ms{0.0};
  double phase3_ms{0.0};
  double combiner_speedup{0.0};
  bool exact_equivalence{false};
  bool merkle_verified{false};
  bool tamper_detected{false};
};

Bench4Result run_bench4_lineage() {
  Bench4Result res;

  // A. Live UDS iterator-init dedup & Merkle tamper detection
  const std::string sock =
      "/tmp/sl_bench_lin_" + std::to_string(static_cast<long>(::getpid())) + ".sock";
  streamledger::LineageCollectorServer server(sock);
  server.start();
  {
    streamledger::LineageClient client(sock, "bench_job_1", "disp_0");
    std::vector<streamledger::ShardManifest> shards;
    for (int s = 0; s < 32; ++s) {
      shards.push_back(streamledger::ShardManifest{
          "shard_" + std::to_string(s), 65536, static_cast<uint32_t>(0x1000 + s)});
    }
    const std::string dag_hash = streamledger::Sha256::hash_hex("bench_dag_v1");
    client.register_iterator_init("bench_ds", shards, dag_hash, dag_hash);
    for (int s = 0; s < 32; ++s) {
      for (int r = 0; r < 1000; ++r) {
        client.record_worker_batch_read(shards[s].shard_id, dag_hash);
      }
    }
    res.rpc_dedup_ratio = client.stats().dedup_ratio;
    client.record_checkpoint("bench_ds", dag_hash, dag_hash, "ckpt_final",
                             streamledger::Sha256::hash_hex("ckpt_final"), 32000);
    client.flush();
    client.shutdown();
  }
  auto graph_opt = server.build_job_lineage("bench_job_1");
  if (graph_opt.has_value()) {
    res.merkle_verified = streamledger::MerkleLineage::verify_graph(*graph_opt);
    auto tampered = *graph_opt;
    tampered.shards[0].content_crc32 ^= 1U;
    res.tamper_detected = !streamledger::MerkleLineage::verify_graph(tampered);
  }
  server.stop();

  // B. 10,000,000 raw worker events -> 10,000 unique edges (1,000x collapse)
  constexpr size_t kEvents = 10'000'000;
  const auto events = streamledger::LineageBatchCombiner::generate_synthetic_events(
      kEvents, /*num_jobs=*/10, /*shards_per_job=*/500, /*dags_per_job=*/2, /*seed=*/42);

  streamledger::CombinerProfile naive_prof{};
  const auto naive_edges =
      streamledger::LineageBatchCombiner::combine_naive(events, &naive_prof);

  streamledger::CombinerProfile fast_prof{};
  const auto fast_edges = streamledger::LineageBatchCombiner::combine_three_phase(
      events, /*num_threads=*/8, /*num_partitions=*/64, &fast_prof);

  bool eq = (naive_edges.size() == fast_edges.size());
  for (size_t i = 0; eq && i < naive_edges.size(); ++i) {
    if (!(naive_edges[i] == fast_edges[i])) eq = false;
  }

  res.num_raw_events = kEvents;
  res.unique_edges = fast_edges.size();
  res.post_phase1_entries = fast_prof.post_phase1_entries;
  res.combiner_dedup_ratio = fast_prof.dedup_ratio;
  res.naive_ms = static_cast<double>(naive_prof.total_ns) / 1e6;
  res.three_phase_ms = static_cast<double>(fast_prof.total_ns) / 1e6;
  res.phase1_ms = static_cast<double>(fast_prof.phase1_prededup_ns) / 1e6;
  res.phase2_ms = static_cast<double>(fast_prof.phase2_partition_ns) / 1e6;
  res.phase3_ms = static_cast<double>(fast_prof.phase3_reduce_ns) / 1e6;
  res.combiner_speedup = res.naive_ms / std::max(res.three_phase_ms, 1e-6);
  res.exact_equivalence = eq;
  return res;
}

}  // namespace

int main(int argc, char** argv) {
  std::string out_json_path;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--json-out" && i + 1 < argc) {
      out_json_path = argv[++i];
    }
  }

  const auto tmp_dir = fs::temp_directory_path() / "streamledger_bench_tmp";
  fs::create_directories(tmp_dir);

  const auto b1 = run_bench1_ingest(tmp_dir);
  const auto b2 = run_bench2_prefetch(tmp_dir);
  const auto b3 = run_bench3_dag();
  const auto b4 = run_bench4_lineage();

  std::ostringstream oss;
  oss << std::fixed << std::setprecision(4);
  oss << "{\n"
      << "  \"bench1_arrow_ingest\": {\n"
      << "    \"total_bytes_processed\": " << b1.total_bytes << ",\n"
      << "    \"zerocopy_mmap_gbps\": " << b1.zerocopy_mmap_gbps << ",\n"
      << "    \"buffered_copy_gbps\": " << b1.buffered_copy_gbps << ",\n"
      << "    \"speedup_vs_buffered\": " << b1.speedup_vs_buffered << ",\n"
      << "    \"pointer_equality_verified\": " << (b1.pointer_equality_verified ? "true" : "false") << "\n"
      << "  },\n"
      << "  \"bench2_warm_start_prefetch\": {\n"
      << "    \"cold_first_batch_ms\": " << b2.cold_first_batch_ms << ",\n"
      << "    \"warm_first_batch_ms\": " << b2.warm_first_batch_ms << ",\n"
      << "    \"first_batch_speedup\": " << b2.first_batch_speedup << ",\n"
      << "    \"crash_resume_bit_exact\": " << (b2.crash_resume_bit_exact ? "true" : "false") << ",\n"
      << "    \"crash_resume_batches_verified\": " << b2.crash_resume_batches_verified << "\n"
      << "  },\n"
      << "  \"bench3_dag_fusion\": {\n"
      << "    \"tensor_bytes\": " << b3.tensor_bytes << ",\n"
      << "    \"logical_ops\": " << b3.logical_ops << ",\n"
      << "    \"physical_ops\": " << b3.physical_ops << ",\n"
      << "    \"unfused_effective_gbps\": " << b3.unfused_gbps << ",\n"
      << "    \"fused_effective_gbps\": " << b3.fused_gbps << ",\n"
      << "    \"fused_speedup_vs_unfused\": " << b3.fused_speedup_vs_unfused << ",\n"
      << "    \"unfused_peak_intermediate_bytes\": " << b3.unfused_peak_intermediate_bytes << ",\n"
      << "    \"unfused_total_allocated_bytes\": " << b3.unfused_total_allocated_bytes << ",\n"
      << "    \"fused_peak_intermediate_bytes\": " << b3.fused_peak_intermediate_bytes << ",\n"
      << "    \"fused_total_allocated_bytes\": " << b3.fused_total_allocated_bytes << ",\n"
      << "    \"max_abs_diff\": " << std::scientific << b3.max_abs_diff << std::fixed << "\n"
      << "  },\n"
      << "  \"bench4_lineage_combiner\": {\n"
      << "    \"num_raw_events\": " << b4.num_raw_events << ",\n"
      << "    \"unique_edges\": " << b4.unique_edges << ",\n"
      << "    \"post_phase1_entries\": " << b4.post_phase1_entries << ",\n"
      << "    \"uds_iterator_init_rpc_dedup_ratio\": " << b4.rpc_dedup_ratio << ",\n"
      << "    \"combiner_dedup_ratio\": " << b4.combiner_dedup_ratio << ",\n"
      << "    \"naive_sort_ms\": " << b4.naive_ms << ",\n"
      << "    \"three_phase_ms\": " << b4.three_phase_ms << ",\n"
      << "    \"phase1_prededup_ms\": " << b4.phase1_ms << ",\n"
      << "    \"phase2_partition_ms\": " << b4.phase2_ms << ",\n"
      << "    \"phase3_reduce_ms\": " << b4.phase3_ms << ",\n"
      << "    \"combiner_speedup\": " << b4.combiner_speedup << ",\n"
      << "    \"exact_equivalence\": " << (b4.exact_equivalence ? "true" : "false") << ",\n"
      << "    \"merkle_verified\": " << (b4.merkle_verified ? "true" : "false") << ",\n"
      << "    \"tamper_detected\": " << (b4.tamper_detected ? "true" : "false") << "\n"
      << "  }\n"
      << "}\n";

  const std::string json = oss.str();
  std::cout << json;

  if (!out_json_path.empty()) {
    std::ofstream out(out_json_path, std::ios::trunc);
    out << json;
  }

  fs::remove_all(tmp_dir);
  return 0;
}
