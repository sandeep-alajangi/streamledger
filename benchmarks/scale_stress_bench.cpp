#include <fcntl.h>
#include <sys/resource.h>
#include <unistd.h>

#ifdef __APPLE__
#include <mach/mach.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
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

uint64_t peak_rss_bytes() {
  rusage ru{};
  if (::getrusage(RUSAGE_SELF, &ru) == 0) {
#ifdef __APPLE__
    return static_cast<uint64_t>(ru.ru_maxrss);  // bytes on macOS
#else
    return static_cast<uint64_t>(ru.ru_maxrss) * 1024ULL;  // KiB on Linux
#endif
  }
  return 0;
}

struct MemorySnapshot {
  uint64_t resident_bytes{0};
  uint64_t phys_footprint_bytes{0};
};

MemorySnapshot current_memory_snapshot() {
  MemorySnapshot snap;
#ifdef __APPLE__
  mach_task_basic_info_data_t basic{};
  mach_msg_type_number_t basic_cnt = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                reinterpret_cast<task_info_t>(&basic), &basic_cnt) == KERN_SUCCESS) {
    snap.resident_bytes = static_cast<uint64_t>(basic.resident_size);
  }
  task_vm_info_data_t vm{};
  mach_msg_type_number_t vm_cnt = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO,
                reinterpret_cast<task_info_t>(&vm), &vm_cnt) == KERN_SUCCESS) {
    snap.phys_footprint_bytes = static_cast<uint64_t>(vm.phys_footprint);
  }
#endif
  return snap;
}

struct TempDirGuard {
  fs::path path;
  explicit TempDirGuard(fs::path p) : path(std::move(p)) {
    fs::create_directories(path);
  }
  ~TempDirGuard() noexcept {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

struct ScalePoint {
  uint64_t num_events{0};
  uint64_t raw_bytes{0};
  uint64_t unique_edges{0};
  uint64_t post_phase1_entries{0};
  double naive_ms{0.0};
  double three_phase_16t_ms{0.0};
  double phase1_ms{0.0};
  double phase2_ms{0.0};
  double phase3_ms{0.0};
  double speedup{0.0};
  double throughput_mevents_per_sec{0.0};
  double throughput_gbps{0.0};
  bool exact_equivalence{false};
};

struct ThreadPoint {
  size_t threads{1};
  double total_ms{0.0};
  double phase1_ms{0.0};
  double phase2_ms{0.0};
  double phase3_ms{0.0};
  double throughput_mevents_per_sec{0.0};
  double throughput_gbps{0.0};
  double speedup_vs_1t{1.0};
};

struct CorpusThreadPoint {
  size_t threads{1};
  double mmap_arrow_gbps{0.0};
  double prefetch_fused_dag_gbps{0.0};
  double prefetch_fused_wall_sec{0.0};
  double prefetch_first_batch_ms{0.0};
  double phys_footprint_mib{0.0};
  double resident_mib{0.0};
};

double benchmark_nocache_nvme_read(const std::vector<std::string>& paths,
                                   size_t num_threads,
                                   uint64_t& out_bytes) {
  std::atomic<size_t> next_idx{0};
  std::atomic<uint64_t> total_read{0};
  std::atomic<uint64_t> checksum{0};

  const auto t0 = std::chrono::steady_clock::now();
  std::vector<std::thread> workers;
  workers.reserve(num_threads);
  for (size_t t = 0; t < num_threads; ++t) {
    workers.emplace_back([&]() {
      std::vector<uint8_t> buf(4U * 1024U * 1024U);  // 4 MiB aligned read chunks
      uint64_t local_sum = 0;
      uint64_t local_bytes = 0;
      for (;;) {
        const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
        if (idx >= paths.size()) break;
        const int fd = ::open(paths[idx].c_str(), O_RDONLY);
        if (fd < 0) continue;
#ifdef F_NOCACHE
        (void)::fcntl(fd, F_NOCACHE, 1);
#endif
        for (;;) {
          const ssize_t n = ::read(fd, buf.data(), buf.size());
          if (n <= 0) break;
          local_bytes += static_cast<uint64_t>(n);
          for (ssize_t i = 0; i < n; i += 4096) {
            local_sum += buf[static_cast<size_t>(i)];
          }
        }
        ::close(fd);
      }
      total_read.fetch_add(local_bytes, std::memory_order_relaxed);
      checksum.fetch_add(local_sum, std::memory_order_relaxed);
    });
  }
  for (auto& w : workers) w.join();
  const double sec = elapsed_sec(t0);
  out_bytes = total_read.load();
  volatile uint64_t sink = checksum.load();
  (void)sink;
  return (static_cast<double>(out_bytes) / (1024.0 * 1024.0 * 1024.0)) / sec;
}

}  // namespace

int main(int argc, char** argv) {
  std::string out_json_path;
  std::string mode = "all";  // "all", "part1", or "part2"
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--json-out" && i + 1 < argc) {
      out_json_path = argv[++i];
    } else if (std::string(argv[i]) == "--mode" && i + 1 < argc) {
      mode = argv[++i];
    }
  }
  const bool run_part1 = (mode == "all" || mode == "part1");
  const bool run_part2 = (mode == "all" || mode == "part2");

  // ==========================================================================
  // PART 1: 1M -> 10M -> 50M -> 100M-Event Lineage Combiner Scaling Sweep
  // ==========================================================================
  std::vector<ScalePoint> scale_points;
  std::vector<ThreadPoint> thread_points;
  bool merkle_100m_verified = false;
  bool merkle_100m_tamper_detected = false;
  double merkle_100m_build_verify_ms = 0.0;
  uint64_t merkle_100m_shards_verified = 0;
  double combiner_peak_rss_gib = 0.0;

  if (run_part1) {
  std::cerr << "[Part 1] Running 1M -> 100M Lineage 3-Phase Combiner scaling sweep...\n";

  struct ScaleSpec {
    size_t events;
    uint32_t jobs;
    uint32_t shards_per_job;
    uint32_t dags_per_job;
  };
  // Exact 1,000x collapse multiplicity at every scale point!
  const std::vector<ScaleSpec> specs = {
      {1'000'000, 10, 50, 2},        // 32 MB   ->   1,000 unique edges
      {10'000'000, 10, 500, 2},      // 320 MB  ->  10,000 unique edges
      {50'000'000, 20, 1250, 2},     // 1.6 GB  ->  50,000 unique edges
      {100'000'000, 20, 2500, 2},    // 3.2 GB  -> 100,000 unique edges
  };

  for (const auto& sp : specs) {
    std::cerr << "  -> Generating " << (sp.events / 1'000'000) << "M events ("
              << std::fixed << std::setprecision(2)
              << (static_cast<double>(sp.events) * sizeof(streamledger::RawLineageEvent)) / 1e9
              << " GB)...\n";
    auto events = streamledger::LineageBatchCombiner::generate_synthetic_events(
        sp.events, sp.jobs, sp.shards_per_job, sp.dags_per_job, 2026);

    streamledger::CombinerProfile naive_prof{};
    auto naive_out = streamledger::LineageBatchCombiner::combine_naive(events, &naive_prof);

    streamledger::CombinerProfile fast_prof{};
    auto fast_out = streamledger::LineageBatchCombiner::combine_three_phase(
        events, /*num_threads=*/16, /*num_partitions=*/64, &fast_prof);

    bool eq = (naive_out.size() == fast_out.size());
    for (size_t i = 0; eq && i < naive_out.size(); ++i) {
      if (!(naive_out[i] == fast_out[i])) eq = false;
    }

    const uint64_t raw_bytes =
        static_cast<uint64_t>(sp.events) * sizeof(streamledger::RawLineageEvent);
    const double fast_ms = static_cast<double>(fast_prof.total_ns) / 1e6;
    const double naive_ms = static_cast<double>(naive_prof.total_ns) / 1e6;

    ScalePoint pt;
    pt.num_events = sp.events;
    pt.raw_bytes = raw_bytes;
    pt.unique_edges = fast_out.size();
    pt.post_phase1_entries = fast_prof.post_phase1_entries;
    pt.naive_ms = naive_ms;
    pt.three_phase_16t_ms = fast_ms;
    pt.phase1_ms = static_cast<double>(fast_prof.phase1_prededup_ns) / 1e6;
    pt.phase2_ms = static_cast<double>(fast_prof.phase2_partition_ns) / 1e6;
    pt.phase3_ms = static_cast<double>(fast_prof.phase3_reduce_ns) / 1e6;
    pt.speedup = naive_ms / std::max(fast_ms, 1e-6);
    pt.throughput_mevents_per_sec =
        (static_cast<double>(sp.events) / 1e6) / (fast_ms * 1e-3);
    pt.throughput_gbps =
        (static_cast<double>(raw_bytes) / (1024.0 * 1024.0 * 1024.0)) / (fast_ms * 1e-3);
    pt.exact_equivalence = eq;
    scale_points.push_back(pt);

    std::cerr << "     " << (sp.events / 1'000'000) << "M: naive=" << naive_ms
              << " ms, 3-phase(16T)=" << fast_ms << " ms (" << pt.speedup
              << "x, " << pt.throughput_mevents_per_sec << " M ev/s, eq="
              << (eq ? "true" : "false") << ")\n";

    // Free naive_out before thread sweep so memory stays lean.
    naive_out.clear();
    naive_out.shrink_to_fit();

    if (sp.events == 100'000'000) {
      // Thread scaling sweep (1T, 4T, 8T, 16T) on full 100M-event (3.2 GB) dataset!
      const std::vector<size_t> thread_counts = {1, 4, 8, 16};
      double t1_ms = 0.0;
      for (size_t nt : thread_counts) {
        streamledger::CombinerProfile tp{};
        auto out = streamledger::LineageBatchCombiner::combine_three_phase(
            events, nt, /*num_partitions=*/64, &tp);
        const double ms = static_cast<double>(tp.total_ns) / 1e6;
        if (nt == 1) t1_ms = ms;
        ThreadPoint tpt;
        tpt.threads = nt;
        tpt.total_ms = ms;
        tpt.phase1_ms = static_cast<double>(tp.phase1_prededup_ns) / 1e6;
        tpt.phase2_ms = static_cast<double>(tp.phase2_partition_ns) / 1e6;
        tpt.phase3_ms = static_cast<double>(tp.phase3_reduce_ns) / 1e6;
        tpt.throughput_mevents_per_sec =
            (static_cast<double>(sp.events) / 1e6) / (ms * 1e-3);
        tpt.throughput_gbps =
            (static_cast<double>(raw_bytes) / (1024.0 * 1024.0 * 1024.0)) / (ms * 1e-3);
        tpt.speedup_vs_1t = t1_ms / std::max(ms, 1e-6);
        thread_points.push_back(tpt);
        std::cerr << "     100M @ " << nt << "T: " << ms << " ms ("
                  << tpt.throughput_mevents_per_sec << " M ev/s, "
                  << tpt.speedup_vs_1t << "x vs 1T)\n";
      }

      // Build & verify cryptographic Merkle LineageGraph over 2,500 unique shards
      // derived from job 1000 of the 100M-event combined result!
      const auto t_m0 = std::chrono::steady_clock::now();
      std::vector<streamledger::ShardManifest> job0_shards;
      for (const auto& edge : fast_out) {
        if (edge.job_id == 1000 && edge.dag_hash_id == 0) {
          char sid[32];
          std::snprintf(sid, sizeof(sid), "shard_%05u", edge.shard_id);
          job0_shards.push_back(streamledger::ShardManifest{
              sid, edge.total_rows, static_cast<uint32_t>(edge.read_count ^ 0xA5A5U)});
        }
      }
      merkle_100m_shards_verified = job0_shards.size();
      const std::string dag_h = streamledger::Sha256::hash_hex("stress_dag_100m");
      auto graph = streamledger::MerkleLineage::build_graph(
          "job_1000", "disp_100m", "corpus_100m", std::move(job0_shards),
          dag_h, dag_h, "ckpt_100m", streamledger::Sha256::hash_hex("ckpt_100m"),
          100'000'000ULL);
      merkle_100m_verified = streamledger::MerkleLineage::verify_graph(graph);
      auto tampered = graph;
      if (!tampered.shards.empty()) {
        tampered.shards[tampered.shards.size() / 2].content_crc32 ^= 1U;
      }
      merkle_100m_tamper_detected = !streamledger::MerkleLineage::verify_graph(tampered);
      merkle_100m_build_verify_ms = elapsed_sec(t_m0) * 1e3;

      combiner_peak_rss_gib =
          static_cast<double>(peak_rss_bytes()) / (1024.0 * 1024.0 * 1024.0);
    }
  }
  }  // end run_part1

  // ==========================================================================
  // PART 2: 8.0 GiB Multi-Shard Corpus Out-of-Core Streaming Sweep
  //   64 x 128 MiB SLSHARD1 files in /tmp/streamledger_stress (RAII cleaned!)
  // ==========================================================================
  constexpr size_t kNumShards = 64;
  constexpr uint64_t kRowsPerShard = 131072;  // 131,072 * 256 * 4 = 128 MiB features/shard
  constexpr uint32_t kDim = 256;
  constexpr uint64_t kBatchRows = 4096;       // 4 MiB/batch -> 2,048 batches across 8 GiB!
  const uint64_t corpus_feature_bytes =
      static_cast<uint64_t>(kNumShards) * kRowsPerShard * kDim * sizeof(float);
  const double corpus_gib =
      static_cast<double>(corpus_feature_bytes) / (1024.0 * 1024.0 * 1024.0);

  double corpus_gen_sec = 0.0;
  double corpus_write_gbps = 0.0;
  double nvme_cold_1t_gbps = 0.0;
  double nvme_cold_8t_gbps = 0.0;
  double buffered_copy_1t_gbps = 0.0;
  double part2_baseline_phys_mib = 0.0;
  bool temp_cleaned = true;
  std::vector<CorpusThreadPoint> corpus_points;

  if (run_part2) {
  std::cerr << "\n[Part 2] Generating 8.0 GiB SLSHARD1 corpus (64 x 128 MiB) in /tmp/streamledger_stress...\n";
  TempDirGuard temp_guard(fs::path("/tmp/streamledger_stress"));

  std::vector<std::string> shard_paths(kNumShards);
  for (size_t s = 0; s < kNumShards; ++s) {
    char fname[64];
    std::snprintf(fname, sizeof(fname), "stress_shard_%03zu.slshard", s);
    shard_paths[s] = (temp_guard.path / fname).string();
  }

  // Generate 64 x 128 MiB shards in parallel across 8 threads using one shared
  // read-only template buffer (128 MiB RAM total) so disk write saturates NVMe!
  const auto t_gen0 = std::chrono::steady_clock::now();
  {
    std::vector<float> tmpl_feats(kRowsPerShard * kDim);
    std::vector<int64_t> tmpl_lbls(kRowsPerShard);
    for (uint64_t r = 0; r < kRowsPerShard; ++r) {
      tmpl_lbls[r] = static_cast<int64_t>(r % 100);
      const float base = static_cast<float>(r & 0xFFU);
      for (uint32_t c = 0; c < kDim; ++c) {
        tmpl_feats[r * kDim + c] = base + static_cast<float>(c) * 0.01F;
      }
    }
    std::atomic<size_t> next_s{0};
    std::vector<std::thread> writers;
    for (size_t t = 0; t < 8; ++t) {
      writers.emplace_back([&]() {
        for (;;) {
          const size_t s = next_s.fetch_add(1, std::memory_order_relaxed);
          if (s >= kNumShards) break;
          streamledger::ShardWriter::write_float32_shard(
              shard_paths[s], kRowsPerShard, kDim, tmpl_feats, tmpl_lbls);
        }
      });
    }
    for (auto& w : writers) w.join();
  }
  corpus_gen_sec = elapsed_sec(t_gen0);
  corpus_write_gbps = corpus_gib / corpus_gen_sec;
  std::cerr << "  -> Wrote 8.0 GiB corpus in " << corpus_gen_sec << " s ("
            << corpus_write_gbps << " GiB/s)\n";

  // 2A: Cold Uncached NVMe streaming via fcntl(F_NOCACHE) — 1T and 8T
  uint64_t nocache_bytes_1t = 0;
  nvme_cold_1t_gbps =
      benchmark_nocache_nvme_read(shard_paths, 1, nocache_bytes_1t);
  uint64_t nocache_bytes_8t = 0;
  nvme_cold_8t_gbps =
      benchmark_nocache_nvme_read(shard_paths, 8, nocache_bytes_8t);
  std::cerr << "  -> Cold uncached NVMe (F_NOCACHE): 1T=" << nvme_cold_1t_gbps
            << " GiB/s, 8T=" << nvme_cold_8t_gbps << " GiB/s\n";

  // 2B: Buffered std::ifstream copy-per-batch baseline (1T) across full 8.0 GiB
  {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> buf(kBatchRows * kDim);
    float acc = 0.0F;
    for (const auto& p : shard_paths) {
      std::ifstream in(p, std::ios::binary);
      streamledger::ShardHeader hdr{};
      in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
      in.seekg(static_cast<std::streamoff>(hdr.features_offset));
      for (uint64_t r = 0; r < kRowsPerShard; r += kBatchRows) {
        in.read(reinterpret_cast<char*>(buf.data()),
                static_cast<std::streamsize>(buf.size() * sizeof(float)));
        for (size_t i = 0; i < buf.size(); i += 16) acc += buf[i];
      }
    }
    const double sec = elapsed_sec(t0);
    volatile float sink = acc;
    (void)sink;
    buffered_copy_1t_gbps = corpus_gib / sec;
  }
  std::cerr << "  -> Buffered ifstream copy (1T, 8 GiB): " << buffered_copy_1t_gbps
            << " GiB/s\n";

  // 2C: Multi-thread scaling sweep across 1, 4, 8, 16 threads:
  //     (i) Zero-copy MmapShardReader + Arrow C ABI export touching every 64B cache line
  //     (ii) Warm-start PrefetchEngine (depth=16) + 5-Stage Map-Fused C++20 DAG
  streamledger::DagGraph dag;
  dag.name = "stress_5stage_norm";
  dag.ops = {
      streamledger::DagOp::scale(1.0F / 255.0F),
      streamledger::DagOp::offset(-0.45F),
      streamledger::DagOp::normalize(0.10F, 0.25F),
      streamledger::DagOp::clip(-3.0F, 3.0F),
      streamledger::DagOp::relu(),
  };
  auto compiled_dag = std::make_shared<streamledger::CompiledDag>(
      streamledger::DagCompiler::compile(dag, /*enable_fusion=*/true));

  part2_baseline_phys_mib =
      static_cast<double>(current_memory_snapshot().phys_footprint_bytes) /
      (1024.0 * 1024.0);
  const std::vector<size_t> corpus_threads = {1, 4, 8, 16};

  for (size_t nt : corpus_threads) {
    CorpusThreadPoint cp;
    cp.threads = nt;

    // (i) Parallel Zero-Copy MmapShardReader + Arrow C ABI across all 64 shards (8 GiB)
    {
      std::atomic<size_t> next_s{0};
      std::atomic<double> checksum{0.0};
      const auto t0 = std::chrono::steady_clock::now();
      std::vector<std::thread> workers;
      workers.reserve(nt);
      for (size_t t = 0; t < nt; ++t) {
        workers.emplace_back([&]() {
          double local = 0.0;
          for (;;) {
            const size_t s = next_s.fetch_add(1, std::memory_order_relaxed);
            if (s >= kNumShards) break;
            auto reader = streamledger::MmapShardReader::open(shard_paths[s], false);
            for (uint64_t r = 0; r < kRowsPerShard; r += kBatchRows) {
              streamledger::arrow::ScopedArrowArray arr;
              streamledger::arrow::ScopedArrowSchema schema;
              reader->export_batch_arrow(r, kBatchRows, arr.get(), schema.get());
              const auto* f = static_cast<const float*>(
                  arr.get()->children[0]->children[0]->buffers[1]);
              const size_t n = static_cast<size_t>(kBatchRows) * kDim;
              for (size_t i = 0; i < n; i += 16) local += f[i];
            }
          }
          checksum.fetch_add(local, std::memory_order_relaxed);
        });
      }
      for (auto& w : workers) w.join();
      const double sec = elapsed_sec(t0);
      cp.mmap_arrow_gbps = corpus_gib / sec;
      volatile double sink = checksum.load();
      (void)sink;
    }

    // (ii) Warm-Start PrefetchEngine + 5-Stage Map-Fused C++20 DAG across all 8 GiB!
    {
      streamledger::PrefetchConfig cfg;
      cfg.shard_paths = shard_paths;
      cfg.batch_size = kBatchRows;
      cfg.num_workers = nt;
      cfg.prefetch_depth = 16;  // Strict RAM cap: 16 x 4 MiB = 64 MiB in flight!
      cfg.warm_start = true;
      cfg.verify_crc = false;
      cfg.transform_hook = [compiled_dag](streamledger::PrefetchedBatch& batch) {
        streamledger::arrow::ScopedArrowArray out_arr;
        streamledger::arrow::ScopedArrowSchema out_schema;
        streamledger::DagExecutor::execute_arrow_batch(
            *compiled_dag, batch.array.get(), batch.schema.get(),
            out_arr.get(), out_schema.get(), /*use_fused=*/true);
        batch.array = std::move(out_arr);
        batch.schema = std::move(out_schema);
      };

      const auto t0 = std::chrono::steady_clock::now();
      streamledger::PrefetchEngine engine(cfg);
      uint64_t rows_seen = 0;
      uint64_t batches_seen = 0;
      uint64_t max_phys = 0;
      uint64_t max_res = 0;
      double acc = 0.0;
      while (auto b = engine.next()) {
        const auto* f = static_cast<const float*>(
            b->array.get()->children[0]->children[0]->buffers[1]);
        acc += f[0];
        rows_seen += b->num_rows;
        ++batches_seen;
        if ((batches_seen & 255U) == 0U) {
          auto m = current_memory_snapshot();
          max_phys = std::max(max_phys, m.phys_footprint_bytes);
          max_res = std::max(max_res, m.resident_bytes);
        }
      }
      const double sec = elapsed_sec(t0);
      volatile double sink = acc;
      (void)sink;
      cp.prefetch_fused_wall_sec = sec;
      cp.prefetch_fused_dag_gbps = corpus_gib / sec;
      cp.prefetch_first_batch_ms =
          static_cast<double>(engine.first_batch_wait_ns()) / 1e6;
      auto m_end = current_memory_snapshot();
      max_phys = std::max(max_phys, m_end.phys_footprint_bytes);
      max_res = std::max(max_res, m_end.resident_bytes);
      cp.phys_footprint_mib = static_cast<double>(max_phys) / (1024.0 * 1024.0);
      cp.resident_mib = static_cast<double>(max_res) / (1024.0 * 1024.0);
      (void)rows_seen;
    }

    corpus_points.push_back(cp);
    std::cerr << "  -> 8 GiB @ " << nt << "T: zero-copy Arrow=" << cp.mmap_arrow_gbps
              << " GiB/s | Warm Prefetch+FusedDAG=" << cp.prefetch_fused_dag_gbps
              << " GiB/s (" << cp.prefetch_fused_wall_sec
              << " s, phys_footprint=" << cp.phys_footprint_mib << " MiB)\n";
  }

  // Explicitly remove 8 GiB corpus BEFORE exiting (and RAII guard guarantees it too).
  std::error_code rm_ec;
  fs::remove_all(temp_guard.path, rm_ec);
  temp_cleaned = !fs::exists(temp_guard.path);
  std::cerr << "[Cleanup] /tmp/streamledger_stress removed: "
            << (temp_cleaned ? "true" : "false") << "\n";
  }  // end run_part2

  // Emit structured JSON report
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(4);
  oss << "{\n"
      << "  \"part1_lineage_100m_combiner\": {\n"
      << "    \"peak_rss_gib\": " << combiner_peak_rss_gib << ",\n"
      << "    \"merkle_100m_shards_verified\": " << merkle_100m_shards_verified << ",\n"
      << "    \"merkle_100m_verified\": " << (merkle_100m_verified ? "true" : "false") << ",\n"
      << "    \"merkle_100m_tamper_detected\": " << (merkle_100m_tamper_detected ? "true" : "false") << ",\n"
      << "    \"merkle_100m_build_verify_ms\": " << merkle_100m_build_verify_ms << ",\n"
      << "    \"scale_sweep\": [\n";
  for (size_t i = 0; i < scale_points.size(); ++i) {
    const auto& p = scale_points[i];
    oss << "      {\n"
        << "        \"num_events\": " << p.num_events << ",\n"
        << "        \"raw_bytes\": " << p.raw_bytes << ",\n"
        << "        \"unique_edges\": " << p.unique_edges << ",\n"
        << "        \"post_phase1_entries\": " << p.post_phase1_entries << ",\n"
        << "        \"naive_sort_ms\": " << p.naive_ms << ",\n"
        << "        \"three_phase_16t_ms\": " << p.three_phase_16t_ms << ",\n"
        << "        \"phase1_prededup_ms\": " << p.phase1_ms << ",\n"
        << "        \"phase2_partition_ms\": " << p.phase2_ms << ",\n"
        << "        \"phase3_reduce_ms\": " << p.phase3_ms << ",\n"
        << "        \"speedup_vs_naive\": " << p.speedup << ",\n"
        << "        \"throughput_mevents_per_sec\": " << p.throughput_mevents_per_sec << ",\n"
        << "        \"throughput_gib_per_sec\": " << p.throughput_gbps << ",\n"
        << "        \"exact_equivalence\": " << (p.exact_equivalence ? "true" : "false") << "\n"
        << "      }" << (i + 1 < scale_points.size() ? "," : "") << "\n";
  }
  oss << "    ],\n"
      << "    \"thread_sweep_100m\": [\n";
  for (size_t i = 0; i < thread_points.size(); ++i) {
    const auto& t = thread_points[i];
    oss << "      {\n"
        << "        \"threads\": " << t.threads << ",\n"
        << "        \"total_ms\": " << t.total_ms << ",\n"
        << "        \"phase1_ms\": " << t.phase1_ms << ",\n"
        << "        \"phase2_ms\": " << t.phase2_ms << ",\n"
        << "        \"phase3_ms\": " << t.phase3_ms << ",\n"
        << "        \"throughput_mevents_per_sec\": " << t.throughput_mevents_per_sec << ",\n"
        << "        \"throughput_gib_per_sec\": " << t.throughput_gbps << ",\n"
        << "        \"speedup_vs_1t\": " << t.speedup_vs_1t << "\n"
        << "      }" << (i + 1 < thread_points.size() ? "," : "") << "\n";
  }
  oss << "    ]\n"
      << "  },\n"
      << "  \"part2_8gib_corpus_streaming\": {\n"
      << "    \"num_shards\": " << kNumShards << ",\n"
      << "    \"shard_feature_mib\": 128,\n"
      << "    \"total_feature_gib\": " << corpus_gib << ",\n"
      << "    \"batch_rows\": " << kBatchRows << ",\n"
      << "    \"batch_mib\": 4,\n"
      << "    \"prefetch_depth\": 16,\n"
      << "    \"corpus_write_sec\": " << corpus_gen_sec << ",\n"
      << "    \"corpus_write_gib_per_sec\": " << corpus_write_gbps << ",\n"
      << "    \"cold_nvme_nocache_1t_gib_per_sec\": " << nvme_cold_1t_gbps << ",\n"
      << "    \"cold_nvme_nocache_8t_gib_per_sec\": " << nvme_cold_8t_gbps << ",\n"
      << "    \"buffered_copy_1t_gib_per_sec\": " << buffered_copy_1t_gbps << ",\n"
      << "    \"baseline_phys_footprint_mib\": " << part2_baseline_phys_mib << ",\n"
      << "    \"temp_corpus_cleaned\": " << (temp_cleaned ? "true" : "false") << ",\n"
      << "    \"thread_sweep_8gib\": [\n";
  for (size_t i = 0; i < corpus_points.size(); ++i) {
    const auto& c = corpus_points[i];
    oss << "      {\n"
        << "        \"threads\": " << c.threads << ",\n"
        << "        \"zerocopy_mmap_arrow_gib_per_sec\": " << c.mmap_arrow_gbps << ",\n"
        << "        \"warm_prefetch_fused_dag_gib_per_sec\": " << c.prefetch_fused_dag_gbps << ",\n"
        << "        \"warm_prefetch_fused_wall_sec\": " << c.prefetch_fused_wall_sec << ",\n"
        << "        \"warm_prefetch_first_batch_ms\": " << c.prefetch_first_batch_ms << ",\n"
        << "        \"peak_phys_footprint_mib\": " << c.phys_footprint_mib << ",\n"
        << "        \"peak_resident_mib\": " << c.resident_mib << "\n"
        << "      }" << (i + 1 < corpus_points.size() ? "," : "") << "\n";
  }
  oss << "    ]\n"
      << "  }\n"
      << "}\n";

  const std::string json = oss.str();
  std::cout << json;
  if (!out_json_path.empty()) {
    std::ofstream out(out_json_path, std::ios::trunc);
    out << json;
  }
  return 0;
}
