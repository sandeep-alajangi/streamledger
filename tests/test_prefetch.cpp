#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "streamledger/arrow_c_abi.h"
#include "streamledger/c_api.h"
#include "streamledger/prefetch_engine.hpp"
#include "streamledger/shard_reader.hpp"
#include "test_harness.hpp"

namespace fs = std::filesystem;

namespace {

fs::path test_dir() {
  auto dir = fs::temp_directory_path() / "streamledger_test_prefetch";
  fs::create_directories(dir);
  return dir;
}

std::vector<std::string> create_synthetic_shards(const std::string& prefix,
                                                 size_t num_shards,
                                                 uint64_t rows_per_shard,
                                                 uint32_t dim) {
  std::vector<std::string> paths;
  paths.reserve(num_shards);
  for (size_t s = 0; s < num_shards; ++s) {
    auto p = test_dir() / (prefix + "_" + std::to_string(s) + ".slshard");
    std::vector<float> features(rows_per_shard * dim);
    std::vector<int64_t> labels(rows_per_shard);
    for (uint64_t r = 0; r < rows_per_shard; ++r) {
      const int64_t global_id = static_cast<int64_t>(s * rows_per_shard + r);
      labels[r] = global_id;
      for (uint32_t c = 0; c < dim; ++c) {
        features[r * dim + c] =
            static_cast<float>(global_id) * 0.125F + static_cast<float>(c) * 0.01F;
      }
    }
    streamledger::ShardWriter::write_float32_shard(
        p.string(), rows_per_shard, dim, features, labels);
    paths.push_back(p.string());
  }
  return paths;
}

struct CapturedBatch {
  uint64_t batch_id{0};
  std::vector<float> features;
  std::vector<int64_t> labels;

  bool operator==(const CapturedBatch& o) const {
    return batch_id == o.batch_id && features == o.features && labels == o.labels;
  }
};

CapturedBatch capture_batch(const streamledger::PrefetchedBatch& b, uint32_t dim) {
  CapturedBatch out;
  out.batch_id = b.global_batch_id;
  const ArrowArray* arr = b.array.get();
  const ArrowArray* feat_flat = arr->children[0]->children[0];
  const ArrowArray* lbl_arr = arr->children[1];
  const auto* fptr = static_cast<const float*>(feat_flat->buffers[1]);
  const auto* lptr = static_cast<const int64_t*>(lbl_arr->buffers[1]);
  out.features.assign(fptr, fptr + static_cast<size_t>(b.num_rows) * dim);
  out.labels.assign(lptr, lptr + static_cast<size_t>(b.num_rows));
  return out;
}

void cleanup_paths(const std::vector<std::string>& paths) {
  for (const auto& p : paths) {
    fs::remove(p);
  }
}

}  // namespace

SL_TEST(bounded_lock_free_queue_mpmc_stress) {
  constexpr size_t kProducers = 4;
  constexpr size_t kConsumers = 4;
  constexpr uint64_t kPerProducer = 5000;
  constexpr uint64_t kTotal = kProducers * kPerProducer;

  streamledger::BoundedLockFreeQueue<uint64_t> q(16);
  SL_EXPECT_EQ(q.capacity(), 16U);

  std::atomic<uint64_t> consumed_count{0};
  std::atomic<uint64_t> consumed_sum{0};
  uint64_t expected_sum = 0;

  std::vector<std::thread> producers;
  std::vector<std::thread> consumers;

  for (size_t p = 0; p < kProducers; ++p) {
    const uint64_t base = p * kPerProducer + 1;
    for (uint64_t i = 0; i < kPerProducer; ++i) {
      expected_sum += (base + i);
    }
    producers.emplace_back([&, base]() {
      for (uint64_t i = 0; i < kPerProducer; ++i) {
        uint64_t v = base + i;
        while (!q.try_push(std::move(v))) {
          v = base + i;
          std::this_thread::yield();
        }
      }
    });
  }

  for (size_t c = 0; c < kConsumers; ++c) {
    consumers.emplace_back([&]() {
      uint64_t local_sum = 0;
      while (consumed_count.load(std::memory_order_relaxed) < kTotal) {
        uint64_t val = 0;
        if (q.try_pop(val)) {
          local_sum += val;
          consumed_count.fetch_add(1, std::memory_order_relaxed);
        } else {
          std::this_thread::yield();
        }
      }
      consumed_sum.fetch_add(local_sum, std::memory_order_relaxed);
    });
  }

  for (auto& t : producers) t.join();
  for (auto& t : consumers) t.join();

  SL_EXPECT_EQ(consumed_count.load(), kTotal);
  SL_EXPECT_EQ(consumed_sum.load(), expected_sum);
}

SL_TEST(warm_start_reduces_first_batch_latency) {
  const auto paths = create_synthetic_shards("warm", 4, 64, 8);

  // Cold-start: prefetch begins lazily on the first `next()` call.
  streamledger::PrefetchConfig cold_cfg;
  cold_cfg.shard_paths = paths;
  cold_cfg.batch_size = 32;
  cold_cfg.num_workers = 4;
  cold_cfg.prefetch_depth = 8;
  cold_cfg.warm_start = false;
  cold_cfg.simulated_io_delay_us = 10000;  // 10 ms simulated I/O latency

  streamledger::PrefetchEngine cold_engine(cold_cfg);
  // Simulate model initialization / accelerator warmup before step 0.
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  auto cold_b0 = cold_engine.next();
  SL_EXPECT_TRUE(cold_b0.has_value());
  const double cold_wait_ms = static_cast<double>(cold_engine.first_batch_wait_ns()) / 1e6;

  // Warm-start: background workers immediately prefetch during model init.
  streamledger::PrefetchConfig warm_cfg = cold_cfg;
  warm_cfg.warm_start = true;
  streamledger::PrefetchEngine warm_engine(warm_cfg);
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  auto warm_b0 = warm_engine.next();
  SL_EXPECT_TRUE(warm_b0.has_value());
  const double warm_wait_ms = static_cast<double>(warm_engine.first_batch_wait_ns()) / 1e6;

  // Cold wait must pay >= ~10 ms I/O; warm wait must be dramatically lower (< 3 ms).
  SL_EXPECT_TRUE(cold_wait_ms >= 8.0);
  SL_EXPECT_TRUE(warm_wait_ms < cold_wait_ms * 0.35);

  cold_b0.reset();
  warm_b0.reset();
  cold_engine.stop();
  warm_engine.stop();
  cleanup_paths(paths);
}

SL_TEST(bounded_backpressure_and_early_stop_zero_leaks) {
  const auto paths = create_synthetic_shards("bp", 4, 256, 8);
  SL_EXPECT_EQ(streamledger::arrow::live_arrow_buffers(), 0);

  {
    streamledger::PrefetchConfig cfg;
    cfg.shard_paths = paths;
    cfg.batch_size = 16;  // 64 total batches
    cfg.num_workers = 4;
    cfg.prefetch_depth = 4;  // Tight bound: at most 4 in-flight batches!
    cfg.warm_start = true;

    streamledger::PrefetchEngine engine(cfg);
    // Let workers saturate the bounded ring.
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    const uint64_t produced_while_idle = engine.batches_produced();
    SL_EXPECT_TRUE(produced_while_idle <= engine.ring_capacity());

    // Consume just 3 batches and destroy engine early (mid-epoch cancellation).
    for (int i = 0; i < 3; ++i) {
      auto b = engine.next();
      SL_EXPECT_TRUE(b.has_value());
      SL_EXPECT_EQ(b->global_batch_id, static_cast<uint64_t>(i));
    }
  }

  SL_EXPECT_EQ(streamledger::arrow::live_arrow_buffers(), 0);
  SL_EXPECT_EQ(streamledger::arrow::live_arrow_schemas(), 0);
  cleanup_paths(paths);
}

SL_TEST(deterministic_rank_world_size_sharding) {
  // Case 1: num_shards (8) >= world_size (4) -> shard-level disjoint partitioning.
  {
    const auto paths = create_synthetic_shards("rank8", 8, 50, 4);
    std::set<int64_t> seen;
    for (uint32_t rank = 0; rank < 4; ++rank) {
      streamledger::PrefetchConfig cfg;
      cfg.shard_paths = paths;
      cfg.batch_size = 16;
      cfg.num_workers = 2;
      cfg.prefetch_depth = 4;
      cfg.shuffle_shards = true;
      cfg.epoch = 3;
      cfg.seed = 1337;
      cfg.rank = rank;
      cfg.world_size = 4;

      streamledger::PrefetchEngine engine(cfg);
      while (auto b = engine.next()) {
        auto cap = capture_batch(*b, 4);
        for (int64_t lbl : cap.labels) {
          SL_EXPECT_TRUE(seen.insert(lbl).second);  // Strictly disjoint across ranks!
        }
      }
    }
    SL_EXPECT_EQ(seen.size(), 8U * 50U);
    cleanup_paths(paths);
  }

  // Case 2: num_shards (2) < world_size (4) -> slice-level disjoint partitioning.
  {
    const auto paths = create_synthetic_shards("rank2", 2, 100, 4);
    std::set<int64_t> seen;
    for (uint32_t rank = 0; rank < 4; ++rank) {
      streamledger::PrefetchConfig cfg;
      cfg.shard_paths = paths;
      cfg.batch_size = 12;
      cfg.num_workers = 2;
      cfg.prefetch_depth = 4;
      cfg.rank = rank;
      cfg.world_size = 4;

      streamledger::PrefetchEngine engine(cfg);
      while (auto b = engine.next()) {
        auto cap = capture_batch(*b, 4);
        for (int64_t lbl : cap.labels) {
          SL_EXPECT_TRUE(seen.insert(lbl).second);
        }
      }
    }
    SL_EXPECT_EQ(seen.size(), 2U * 100U);
    cleanup_paths(paths);
  }
}

SL_TEST(bit_exact_mid_epoch_crash_resume_checkpoint) {
  constexpr uint32_t kDim = 12;
  const auto paths = create_synthetic_shards("ckpt", 6, 130, kDim);

  streamledger::PrefetchConfig cfg;
  cfg.shard_paths = paths;
  cfg.batch_size = 24;
  cfg.num_workers = 4;
  cfg.prefetch_depth = 8;
  cfg.warm_start = true;
  cfg.shuffle_shards = true;
  cfg.epoch = 7;
  cfg.seed = 9001;
  cfg.rank = 1;
  cfg.world_size = 2;

  // Baseline uninterrupted epoch run.
  std::vector<CapturedBatch> baseline;
  {
    streamledger::PrefetchEngine engine(cfg);
    while (auto b = engine.next()) {
      baseline.push_back(capture_batch(*b, kDim));
    }
  }
  SL_EXPECT_TRUE(baseline.size() > 10);

  // Simulated crash after consuming exactly `kCrashStep` batches!
  const size_t kCrashStep = baseline.size() / 2;
  std::vector<CapturedBatch> stitched;
  std::string ckpt_json;
  {
    streamledger::PrefetchEngine engine(cfg);
    for (size_t i = 0; i < kCrashStep; ++i) {
      auto b = engine.next();
      SL_EXPECT_TRUE(b.has_value());
      stitched.push_back(capture_batch(*b, kDim));
    }
    ckpt_json = engine.checkpoint().to_json();
    // Engine destroyed here -> simulates sudden process termination.
  }

  // Resume from serialized checkpoint JSON and drain remaining batches.
  {
    auto parsed = streamledger::PrefetchCheckpoint::from_json(ckpt_json);
    SL_EXPECT_EQ(parsed.batches_consumed, kCrashStep);
    streamledger::PrefetchEngine resumed(cfg, parsed);
    while (auto b = resumed.next()) {
      stitched.push_back(capture_batch(*b, kDim));
    }
    auto eof_ckpt = resumed.checkpoint();
    SL_EXPECT_EQ(eof_ckpt.batches_consumed, baseline.size());
  }

  // Prove 100% bit-exact equivalence across the entire epoch!
  SL_EXPECT_EQ(stitched.size(), baseline.size());
  for (size_t i = 0; i < baseline.size(); ++i) {
    SL_EXPECT_TRUE(stitched[i] == baseline[i]);
  }

  SL_EXPECT_EQ(streamledger::arrow::live_arrow_buffers(), 0);
  SL_EXPECT_EQ(streamledger::arrow::live_arrow_schemas(), 0);
  cleanup_paths(paths);
}

int main() {
  return streamledger::test::run_all_tests();
}
