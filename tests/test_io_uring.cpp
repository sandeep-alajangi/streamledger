#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "streamledger/arrow_c_abi.h"
#include "streamledger/c_api.h"
#include "streamledger/io_uring_reader.hpp"
#include "streamledger/prefetch_engine.hpp"
#include "streamledger/shard_reader.hpp"
#include "test_harness.hpp"

namespace fs = std::filesystem;

namespace {

fs::path temp_file_path(const std::string& filename) {
  auto dir = fs::temp_directory_path() / "streamledger_test_io_uring";
  fs::create_directories(dir);
  return dir / filename;
}

std::vector<uint8_t> write_pattern_file(const fs::path& path, size_t total_bytes) {
  std::vector<uint8_t> data(total_bytes);
  for (size_t i = 0; i < total_bytes; ++i) {
    data[i] = static_cast<uint8_t>((i * 131U + (i >> 8U) * 17U + 7U) & 0xFFU);
  }
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size()));
  out.flush();
  return data;
}

}  // namespace

SL_TEST(io_uring_probe_and_batched_aligned_direct_reads) {
  const auto probe = streamledger::IoUringAsyncReader::probe_kernel_support();
  SL_EXPECT_EQ(sl_io_uring_available(), probe.supported ? 1 : 0);

  // 1 MiB file = 256 x 4 KiB blocks for zero-bounce O_DIRECT testing.
  const auto path = temp_file_path("aligned_1mb.bin");
  constexpr size_t kNumBlocks = 64;
  constexpr size_t kBlockSize = 4096;
  const auto expected = write_pattern_file(path, kNumBlocks * kBlockSize);

  // 1. Auto mode (native io_uring on Linux 6.18+, graceful pread fallback otherwise).
  {
    auto reader = streamledger::IoUringAsyncReader::open(
        path.string(), /*queue_depth=*/32, /*use_direct_io=*/true,
        streamledger::IoUringMode::kAuto);
    SL_EXPECT_EQ(reader->file_size(), expected.size());
    SL_EXPECT_EQ(reader->using_io_uring(), probe.supported);

    streamledger::AlignedDirectBuffer dst_buf(kNumBlocks * kBlockSize);
    std::vector<streamledger::AsyncReadRequest> reqs;
    reqs.reserve(kNumBlocks);
    // Submit blocks in reversed/strided order to verify CQE user_data demuxing.
    for (size_t i = 0; i < kNumBlocks; ++i) {
      const size_t blk = (i * 13U) % kNumBlocks;
      reqs.push_back(streamledger::AsyncReadRequest{
          blk * kBlockSize,
          kBlockSize,
          static_cast<uint8_t*>(dst_buf.data()) + blk * kBlockSize,
      });
    }

    const auto results = reader->read_batch(reqs);
    SL_EXPECT_EQ(results.size(), kNumBlocks);
    for (const auto& r : results) {
      SL_EXPECT_EQ(r.err_no, 0);
      SL_EXPECT_EQ(r.bytes_read, kBlockSize);
    }
    SL_EXPECT_EQ(std::memcmp(dst_buf.data(), expected.data(), expected.size()), 0);

    const auto st = reader->stats();
    SL_EXPECT_EQ(st.ops_completed, kNumBlocks);
    SL_EXPECT_EQ(st.aligned_zero_bounce_ops, kNumBlocks);
    SL_EXPECT_EQ(st.bounce_buffered_ops, 0U);
    if (reader->using_io_uring()) {
      // 64 ops submitted across queue_depth=32 => dramatically fewer syscalls than 64 preads!
      SL_EXPECT_TRUE(st.enter_syscalls < kNumBlocks);
    }
  }

  // 2. Explicit POSIX pread fallback mode produces bit-exact identical output.
  {
    auto reader = streamledger::IoUringAsyncReader::open(
        path.string(), /*queue_depth=*/16, /*use_direct_io=*/false,
        streamledger::IoUringMode::kPosixPread);
    SL_EXPECT_TRUE(!reader->using_io_uring());
    std::vector<uint8_t> out(expected.size(), 0);
    const size_t got = reader->read_exact(0, out.data(), out.size());
    SL_EXPECT_EQ(got, expected.size());
    SL_EXPECT_EQ(std::memcmp(out.data(), expected.data(), expected.size()), 0);
  }

  fs::remove(path);
}

SL_TEST(io_uring_unaligned_and_eof_direct_reads) {
  const auto path = temp_file_path("unaligned_direct.bin");
  // Deliberately non-multiple-of-4096 file size (10,000 bytes).
  const auto expected = write_pattern_file(path, 10000);

  auto reader = streamledger::IoUringAsyncReader::open(
      path.string(), /*queue_depth=*/16, /*use_direct_io=*/true,
      streamledger::IoUringMode::kAuto);

  std::vector<uint8_t> b0(73, 0);
  std::vector<uint8_t> b1(519, 0);
  std::vector<uint8_t> b2(900, 0);
  std::vector<streamledger::AsyncReadRequest> reqs = {
      {13, b0.size(), b0.data()},       // Inside page 0
      {3900, b1.size(), b1.data()},     // Crosses 4096 boundary
      {9500, b2.size(), b2.data()},     // Crosses EOF (only 500 bytes available)
  };

  const auto results = reader->read_batch(reqs);
  SL_EXPECT_EQ(results[0].err_no, 0);
  SL_EXPECT_EQ(results[0].bytes_read, 73U);
  SL_EXPECT_EQ(std::memcmp(b0.data(), expected.data() + 13, 73), 0);

  SL_EXPECT_EQ(results[1].err_no, 0);
  SL_EXPECT_EQ(results[1].bytes_read, 519U);
  SL_EXPECT_EQ(std::memcmp(b1.data(), expected.data() + 3900, 519), 0);

  SL_EXPECT_EQ(results[2].err_no, 0);
  SL_EXPECT_EQ(results[2].bytes_read, 500U);
  SL_EXPECT_EQ(std::memcmp(b2.data(), expected.data() + 9500, 500), 0);

  fs::remove(path);
}

SL_TEST(io_uring_shard_reader_arrow_export_and_crc) {
  const auto path = temp_file_path("uring_shard.slshard");
  constexpr uint64_t kRows = 512;
  constexpr uint32_t kDim = 32;
  std::vector<float> feats(kRows * kDim);
  std::vector<int64_t> lbls(kRows);
  for (uint64_t r = 0; r < kRows; ++r) {
    lbls[r] = static_cast<int64_t>(r * 3 + 1);
    for (uint32_t c = 0; c < kDim; ++c) {
      feats[r * kDim + c] = static_cast<float>(r * kDim + c) * 0.125F;
    }
  }
  streamledger::ShardWriter::write_float32_shard(path.string(), kRows, kDim, feats, lbls);

  SL_EXPECT_EQ(streamledger::arrow::live_arrow_buffers(), 0);
  SL_EXPECT_EQ(streamledger::arrow::live_arrow_schemas(), 0);

  {
    auto ureader = streamledger::IoUringShardReader::open(
        path.string(), /*verify_payload_crc=*/true, /*use_direct_io=*/true, 32,
        streamledger::IoUringMode::kAuto);
    SL_EXPECT_EQ(ureader->num_records(), kRows);
    SL_EXPECT_EQ(ureader->feature_dim(), kDim);

    streamledger::arrow::ScopedArrowArray arr;
    streamledger::arrow::ScopedArrowSchema sc;
    ureader->export_batch_arrow(96, 128, arr.get(), sc.get());

    SL_EXPECT_EQ(arr.get()->length, 128);
    const auto* got_f = static_cast<const float*>(arr.get()->children[0]->children[0]->buffers[1]);
    const auto* got_l = static_cast<const int64_t*>(arr.get()->children[1]->buffers[1]);
    for (uint64_t i = 0; i < 128; ++i) {
      SL_EXPECT_EQ(got_l[i], lbls[96 + i]);
      for (uint32_t c = 0; c < kDim; ++c) {
        SL_EXPECT_NEAR(got_f[i * kDim + c], feats[(96 + i) * kDim + c], 1e-6);
      }
    }
  }

  SL_EXPECT_EQ(streamledger::arrow::live_arrow_buffers(), 0);
  SL_EXPECT_EQ(streamledger::arrow::live_arrow_schemas(), 0);

  // Corrupt payload and verify CRC detection catches it under io_uring too.
  {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    f.seekg(192);
    char b = 0;
    f.read(&b, 1);
    b ^= 0x40;
    f.seekp(192);
    f.write(&b, 1);
  }
  SL_EXPECT_THROWS(streamledger::IoUringShardReader::open(
      path.string(), /*verify_payload_crc=*/true, /*use_direct_io=*/true, 16,
      streamledger::IoUringMode::kAuto));

  fs::remove(path);
}

SL_TEST(prefetch_engine_io_uring_and_pread_match_mmap_bit_exact) {
  std::vector<std::string> shard_paths;
  constexpr uint64_t kRows = 160;
  constexpr uint32_t kDim = 16;
  for (int s = 0; s < 3; ++s) {
    const auto p = temp_file_path("pf_uring_" + std::to_string(s) + ".slshard");
    std::vector<float> feats(kRows * kDim);
    std::vector<int64_t> lbls(kRows);
    for (uint64_t r = 0; r < kRows; ++r) {
      lbls[r] = static_cast<int64_t>(s * 10000 + r);
      for (uint32_t c = 0; c < kDim; ++c) {
        feats[r * kDim + c] = static_cast<float>(s * 1000 + r * kDim + c) * 0.5F;
      }
    }
    streamledger::ShardWriter::write_float32_shard(p.string(), kRows, kDim, feats, lbls);
    shard_paths.push_back(p.string());
  }

  auto collect_all = [&](streamledger::IoBackend backend) {
    streamledger::PrefetchConfig cfg;
    cfg.shard_paths = shard_paths;
    cfg.batch_size = 32;
    cfg.num_workers = 4;
    cfg.prefetch_depth = 8;
    cfg.warm_start = true;
    cfg.shuffle_shards = true;
    cfg.epoch = 3;
    cfg.seed = 77;
    cfg.io_backend = backend;
    cfg.use_direct_io = true;

    std::vector<std::pair<std::vector<float>, std::vector<int64_t>>> out;
    streamledger::PrefetchEngine eng(cfg);
    while (auto batch = eng.next()) {
      const auto n = static_cast<size_t>(batch->num_rows);
      const auto* f =
          static_cast<const float*>(batch->array.get()->children[0]->children[0]->buffers[1]);
      const auto* l = static_cast<const int64_t*>(batch->array.get()->children[1]->buffers[1]);
      out.emplace_back(std::vector<float>(f, f + n * kDim), std::vector<int64_t>(l, l + n));
    }
    return out;
  };

  const auto mmap_batches = collect_all(streamledger::IoBackend::kMmap);
  const auto uring_batches = collect_all(streamledger::IoBackend::kIoUringDirect);
  const auto pread_batches = collect_all(streamledger::IoBackend::kPosixPread);

  SL_EXPECT_EQ(mmap_batches.size(), 15U);
  SL_EXPECT_EQ(uring_batches.size(), mmap_batches.size());
  SL_EXPECT_EQ(pread_batches.size(), mmap_batches.size());

  for (size_t i = 0; i < mmap_batches.size(); ++i) {
    SL_EXPECT_TRUE(uring_batches[i].first == mmap_batches[i].first);
    SL_EXPECT_TRUE(uring_batches[i].second == mmap_batches[i].second);
    SL_EXPECT_TRUE(pread_batches[i].first == mmap_batches[i].first);
    SL_EXPECT_TRUE(pread_batches[i].second == mmap_batches[i].second);
  }

  SL_EXPECT_EQ(streamledger::arrow::live_arrow_buffers(), 0);
  SL_EXPECT_EQ(streamledger::arrow::live_arrow_schemas(), 0);

  for (const auto& p : shard_paths) {
    fs::remove(p);
  }
}

int main() {
  return streamledger::test::run_all_tests();
}
