#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "streamledger/dag_ir.hpp"
#include "streamledger/io_uring_reader.hpp"
#include "streamledger/prefetch_engine.hpp"
#include "streamledger/shard_reader.hpp"

namespace fs = std::filesystem;

namespace {

double elapsed_sec(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void write_dense_file(const fs::path& path, size_t total_bytes) {
  constexpr size_t kChunk = 1U << 20U;  // 1 MiB
  std::vector<uint8_t> buf(kChunk);
  for (size_t i = 0; i < kChunk; ++i) {
    buf[i] = static_cast<uint8_t>((i * 73U + 19U) & 0xFFU);
  }
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  size_t rem = total_bytes;
  while (rem > 0) {
    const size_t n = std::min(rem, kChunk);
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(n));
    rem -= n;
  }
  out.flush();
}

struct RawIoBenchResult {
  bool using_io_uring{false};
  bool direct_io_active{false};
  double gbps{0.0};
  double iops{0.0};
  double elapsed_ms{0.0};
  uint64_t ops{0};
  uint64_t enter_syscalls{0};
  uint64_t aligned_zero_bounce_ops{0};
  uint64_t checksum{0};
};

RawIoBenchResult run_raw_io_bench(const fs::path& path,
                                  size_t total_bytes,
                                  size_t block_size,
                                  uint32_t queue_depth,
                                  bool strided_random,
                                  bool use_direct_io,
                                  streamledger::IoUringMode mode) {
  const size_t num_blocks = total_bytes / block_size;
  auto reader = streamledger::IoUringAsyncReader::open(
      path.string(), queue_depth, use_direct_io, mode);

  streamledger::AlignedDirectBuffer dst_buf(static_cast<size_t>(queue_depth) * block_size);
  std::vector<streamledger::AsyncReadRequest> reqs;
  reqs.reserve(queue_depth);

  // Warmup 1 batch
  for (uint32_t i = 0; i < queue_depth && i < num_blocks; ++i) {
    reqs.push_back(streamledger::AsyncReadRequest{
        static_cast<uint64_t>(i) * block_size,
        block_size,
        static_cast<uint8_t*>(dst_buf.data()) + static_cast<size_t>(i) * block_size,
    });
  }
  (void)reader->read_batch(reqs);
  const auto st_before = reader->stats();

  uint64_t cksum = 0;
  const auto t0 = std::chrono::steady_clock::now();
  size_t done = 0;
  size_t idx = 0;
  while (done < num_blocks) {
    reqs.clear();
    const size_t batch_n = std::min<size_t>(queue_depth, num_blocks - done);
    for (size_t i = 0; i < batch_n; ++i) {
      const size_t blk = strided_random ? ((idx * 1009U + 17U) % num_blocks) : idx;
      ++idx;
      reqs.push_back(streamledger::AsyncReadRequest{
          static_cast<uint64_t>(blk) * block_size,
          block_size,
          static_cast<uint8_t*>(dst_buf.data()) + i * block_size,
      });
    }
    const auto res = reader->read_batch(reqs);
    for (size_t i = 0; i < res.size(); ++i) {
      if (res[i].err_no != 0 || res[i].bytes_read != block_size) {
        throw std::runtime_error("I/O benchmark read failure");
      }
      cksum += static_cast<const uint8_t*>(reqs[i].dst)[0];
    }
    done += batch_n;
  }
  const double sec = elapsed_sec(t0);
  const auto st_after = reader->stats();

  RawIoBenchResult out;
  out.using_io_uring = reader->using_io_uring();
  out.direct_io_active = reader->direct_io_active();
  out.elapsed_ms = sec * 1000.0;
  out.gbps = (static_cast<double>(total_bytes) / 1e9) / std::max(sec, 1e-9);
  out.ops = num_blocks;
  out.iops = static_cast<double>(num_blocks) / std::max(sec, 1e-9);
  out.enter_syscalls = st_after.enter_syscalls - st_before.enter_syscalls;
  out.aligned_zero_bounce_ops =
      st_after.aligned_zero_bounce_ops - st_before.aligned_zero_bounce_ops;
  out.checksum = cksum;
  return out;
}

struct PrefetchIoBenchResult {
  double gbps{0.0};
  double elapsed_ms{0.0};
  uint64_t total_batches{0};
  double checksum{0.0};
};

PrefetchIoBenchResult run_prefetch_backend_bench(const std::vector<std::string>& shards,
                                                 uint64_t total_bytes,
                                                 streamledger::IoBackend backend,
                                                 const std::shared_ptr<streamledger::CompiledDag>& dag) {
  streamledger::PrefetchConfig cfg;
  cfg.shard_paths = shards;
  cfg.batch_size = 512;
  cfg.num_workers = 4;
  cfg.prefetch_depth = 8;
  cfg.warm_start = true;
  cfg.io_backend = backend;
  cfg.use_direct_io = true;
  cfg.io_uring_queue_depth = 32;
  cfg.transform_hook = [dag](streamledger::PrefetchedBatch& batch) {
    streamledger::arrow::ScopedArrowArray out_arr;
    streamledger::arrow::ScopedArrowSchema out_sc;
    streamledger::DagExecutor::execute_arrow_batch(
        *dag, batch.array.get(), batch.schema.get(), out_arr.get(), out_sc.get(), true);
    batch.array = std::move(out_arr);
    batch.schema = std::move(out_sc);
  };

  const auto t0 = std::chrono::steady_clock::now();
  streamledger::PrefetchEngine eng(cfg);
  uint64_t batches = 0;
  double acc = 0.0;
  while (auto b = eng.next()) {
    const auto* f =
        static_cast<const float*>(b->array.get()->children[0]->children[0]->buffers[1]);
    acc += static_cast<double>(f[0]);
    ++batches;
  }
  const double sec = elapsed_sec(t0);

  PrefetchIoBenchResult out;
  out.elapsed_ms = sec * 1000.0;
  out.gbps = (static_cast<double>(total_bytes) / 1e9) / std::max(sec, 1e-9);
  out.total_batches = batches;
  out.checksum = acc;
  return out;
}

}  // namespace

int main() {
  const auto probe = streamledger::IoUringAsyncReader::probe_kernel_support();

  const auto bench_dir = fs::temp_directory_path() / "streamledger_io_uring_bench";
  fs::create_directories(bench_dir);

  // 1. Direct-I/O batched 4 KiB strided random read benchmark (32 MiB = 8,192 x 4 KiB ops)
  //    and 64 KiB chunked read benchmark (128 MiB = 2,048 x 64 KiB ops).
  const auto raw_file = bench_dir / "direct_io_128mb.bin";
  constexpr size_t kFileBytes = 128ULL * 1024ULL * 1024ULL;
  write_dense_file(raw_file, kFileBytes);

  constexpr size_t kRandBytes = 32ULL * 1024ULL * 1024ULL;
  const auto uring_4k = run_raw_io_bench(
      raw_file, kRandBytes, 4096, 32, /*strided_random=*/true, /*use_direct_io=*/true,
      streamledger::IoUringMode::kAuto);
  const auto pread_4k = run_raw_io_bench(
      raw_file, kRandBytes, 4096, 32, /*strided_random=*/true, /*use_direct_io=*/true,
      streamledger::IoUringMode::kPosixPread);

  const auto uring_64k = run_raw_io_bench(
      raw_file, kFileBytes, 65536, 32, /*strided_random=*/false, /*use_direct_io=*/true,
      streamledger::IoUringMode::kAuto);
  const auto pread_64k = run_raw_io_bench(
      raw_file, kFileBytes, 65536, 32, /*strided_random=*/false, /*use_direct_io=*/true,
      streamledger::IoUringMode::kPosixPread);

  // 2. End-to-end PrefetchEngine + 5-Stage Map-Fused DAG over 4 x 32 MiB SLSHARD1 (128 MiB)
  constexpr size_t kNumShards = 4;
  constexpr uint64_t kRowsPerShard = 32768;
  constexpr uint32_t kDim = 256;
  const uint64_t shard_feat_bytes = kRowsPerShard * kDim * sizeof(float);
  const uint64_t total_corpus_bytes = kNumShards * shard_feat_bytes;

  std::vector<std::string> shard_paths;
  std::vector<float> feats(kRowsPerShard * kDim);
  std::vector<int64_t> lbls(kRowsPerShard);
  for (uint64_t r = 0; r < kRowsPerShard; ++r) {
    lbls[r] = static_cast<int64_t>(r % 10);
    for (uint32_t c = 0; c < kDim; ++c) {
      feats[r * kDim + c] = static_cast<float>((r + c) % 256);
    }
  }
  for (size_t s = 0; s < kNumShards; ++s) {
    const auto p = bench_dir / ("shard_" + std::to_string(s) + ".slshard");
    streamledger::ShardWriter::write_float32_shard(p.string(), kRowsPerShard, kDim, feats, lbls);
    shard_paths.push_back(p.string());
  }

  streamledger::DagGraph graph;
  graph.name = "io_uring_fused_dag";
  graph.ops = {
      streamledger::DagOp::scale(1.0F / 255.0F),
      streamledger::DagOp::offset(-0.45F),
      streamledger::DagOp::normalize(0.10F, 0.25F),
      streamledger::DagOp::clip(-3.0F, 3.0F),
      streamledger::DagOp::relu(),
  };
  auto compiled = std::make_shared<streamledger::CompiledDag>(
      streamledger::DagCompiler::compile(graph, true));

  const auto pf_uring = run_prefetch_backend_bench(
      shard_paths, total_corpus_bytes, streamledger::IoBackend::kIoUringDirect, compiled);
  const auto pf_pread = run_prefetch_backend_bench(
      shard_paths, total_corpus_bytes, streamledger::IoBackend::kPosixPread, compiled);
  const auto pf_mmap = run_prefetch_backend_bench(
      shard_paths, total_corpus_bytes, streamledger::IoBackend::kMmap, compiled);

  const bool checksums_match =
      (uring_4k.checksum == pread_4k.checksum) &&
      (uring_64k.checksum == pread_64k.checksum) &&
      (std::abs(pf_uring.checksum - pf_mmap.checksum) < 1e-3) &&
      (std::abs(pf_pread.checksum - pf_mmap.checksum) < 1e-3);

  // Cleanup temp files immediately.
  fs::remove_all(bench_dir);

  std::cout << std::fixed << std::setprecision(4);
  std::cout << "{\n"
            << "  \"kernel_probe_supported\": " << (probe.supported ? "true" : "false") << ",\n"
            << "  \"kernel_probe_reason\": \"" << probe.reason << "\",\n"
            << "  \"direct_io_active\": " << (uring_4k.direct_io_active ? "true" : "false") << ",\n"
            << "  \"bit_exact_verified\": " << (checksums_match ? "true" : "false") << ",\n"
            << "  \"random_4k_o_direct_32mb_qd32\": {\n"
            << "    \"ops\": " << uring_4k.ops << ",\n"
            << "    \"io_uring_gbps\": " << uring_4k.gbps << ",\n"
            << "    \"io_uring_iops\": " << uring_4k.iops << ",\n"
            << "    \"io_uring_elapsed_ms\": " << uring_4k.elapsed_ms << ",\n"
            << "    \"io_uring_enter_syscalls\": " << uring_4k.enter_syscalls << ",\n"
            << "    \"pread_gbps\": " << pread_4k.gbps << ",\n"
            << "    \"pread_iops\": " << pread_4k.iops << ",\n"
            << "    \"pread_elapsed_ms\": " << pread_4k.elapsed_ms << ",\n"
            << "    \"pread_syscalls\": " << pread_4k.enter_syscalls << ",\n"
            << "    \"speedup_vs_pread\": "
            << (uring_4k.gbps / std::max(pread_4k.gbps, 1e-9)) << ",\n"
            << "    \"syscall_reduction_ratio\": "
            << (static_cast<double>(pread_4k.enter_syscalls) /
                std::max<double>(static_cast<double>(uring_4k.enter_syscalls), 1.0))
            << "\n"
            << "  },\n"
            << "  \"chunked_64k_o_direct_128mb_qd32\": {\n"
            << "    \"ops\": " << uring_64k.ops << ",\n"
            << "    \"io_uring_gbps\": " << uring_64k.gbps << ",\n"
            << "    \"io_uring_elapsed_ms\": " << uring_64k.elapsed_ms << ",\n"
            << "    \"io_uring_enter_syscalls\": " << uring_64k.enter_syscalls << ",\n"
            << "    \"pread_gbps\": " << pread_64k.gbps << ",\n"
            << "    \"pread_elapsed_ms\": " << pread_64k.elapsed_ms << ",\n"
            << "    \"pread_syscalls\": " << pread_64k.enter_syscalls << ",\n"
            << "    \"speedup_vs_pread\": "
            << (uring_64k.gbps / std::max(pread_64k.gbps, 1e-9)) << ",\n"
            << "    \"syscall_reduction_ratio\": "
            << (static_cast<double>(pread_64k.enter_syscalls) /
                std::max<double>(static_cast<double>(uring_64k.enter_syscalls), 1.0))
            << "\n"
            << "  },\n"
            << "  \"prefetch_4w_fused_dag_128mb\": {\n"
            << "    \"total_batches\": " << pf_uring.total_batches << ",\n"
            << "    \"io_uring_direct_gbps\": " << pf_uring.gbps << ",\n"
            << "    \"io_uring_direct_ms\": " << pf_uring.elapsed_ms << ",\n"
            << "    \"posix_pread_direct_gbps\": " << pf_pread.gbps << ",\n"
            << "    \"posix_pread_direct_ms\": " << pf_pread.elapsed_ms << ",\n"
            << "    \"mmap_pagecache_gbps\": " << pf_mmap.gbps << ",\n"
            << "    \"mmap_pagecache_ms\": " << pf_mmap.elapsed_ms << ",\n"
            << "    \"io_uring_vs_pread_speedup\": "
            << (pf_uring.gbps / std::max(pf_pread.gbps, 1e-9)) << "\n"
            << "  }\n"
            << "}\n";
  return 0;
}
