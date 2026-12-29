#ifndef STREAMLEDGER_PREFETCH_ENGINE_HPP
#define STREAMLEDGER_PREFETCH_ENGINE_HPP

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "streamledger/arrow_c_abi.h"
#include "streamledger/shard_reader.hpp"

namespace streamledger {

/// Cache-line alignment constant to eliminate false sharing across cores.
inline constexpr size_t kCacheLineBytes = 64;

/// Lock-free bounded MPMC ring buffer (Vyukov sequence-counter protocol).
///
/// Memory ordering contract:
///   - Producers claim `enqueue_pos_` via relaxed CAS, acquire-load the target
///     slot's `seq` (ensuring prior consumer read completed), write `storage`,
///     and release-store `seq = pos + 1`.
///   - Consumers claim `dequeue_pos_` via relaxed CAS, acquire-load `seq`
///     (ensuring producer write is visible), move out `storage`, and
///     release-store `seq = pos + mask + 1`.
///   - Capacity is rounded up to a power of two for bitmask indexing.
template <typename T>
class BoundedLockFreeQueue {
 public:
  explicit BoundedLockFreeQueue(size_t min_capacity)
      : capacity_(next_power_of_two(min_capacity < 2 ? 2 : min_capacity)),
        mask_(capacity_ - 1),
        slots_(capacity_) {
    for (size_t i = 0; i < capacity_; ++i) {
      slots_[i].seq.store(i, std::memory_order_relaxed);
    }
  }

  BoundedLockFreeQueue(const BoundedLockFreeQueue&) = delete;
  BoundedLockFreeQueue& operator=(const BoundedLockFreeQueue&) = delete;

  bool try_push(T&& item) {
    Slot* slot = nullptr;
    size_t pos = enqueue_pos_.load(std::memory_order_relaxed);
    for (;;) {
      slot = &slots_[pos & mask_];
      const size_t seq = slot->seq.load(std::memory_order_acquire);
      const intptr_t diff = static_cast<intptr_t>(seq) - static_cast<intptr_t>(pos);
      if (diff == 0) {
        if (enqueue_pos_.compare_exchange_weak(
                pos, pos + 1, std::memory_order_relaxed)) {
          break;
        }
      } else if (diff < 0) {
        return false;  // Full (backpressure)
      } else {
        pos = enqueue_pos_.load(std::memory_order_relaxed);
      }
    }
    slot->data.emplace(std::move(item));
    slot->seq.store(pos + 1, std::memory_order_release);
    return true;
  }

  bool try_pop(T& out) {
    Slot* slot = nullptr;
    size_t pos = dequeue_pos_.load(std::memory_order_relaxed);
    for (;;) {
      slot = &slots_[pos & mask_];
      const size_t seq = slot->seq.load(std::memory_order_acquire);
      const intptr_t diff =
          static_cast<intptr_t>(seq) - static_cast<intptr_t>(pos + 1);
      if (diff == 0) {
        if (dequeue_pos_.compare_exchange_weak(
                pos, pos + 1, std::memory_order_relaxed)) {
          break;
        }
      } else if (diff < 0) {
        return false;  // Empty
      } else {
        pos = dequeue_pos_.load(std::memory_order_relaxed);
      }
    }
    out = std::move(*slot->data);
    slot->data.reset();
    slot->seq.store(pos + mask_ + 1, std::memory_order_release);
    return true;
  }

  size_t capacity() const noexcept { return capacity_; }

 private:
  struct alignas(kCacheLineBytes) Slot {
    std::atomic<size_t> seq{0};
    std::optional<T> data;
  };

  static size_t next_power_of_two(size_t n) noexcept {
    size_t p = 1;
    while (p < n) {
      p <<= 1U;
    }
    return p;
  }

  const size_t capacity_;
  const size_t mask_;
  std::vector<Slot> slots_;
  alignas(kCacheLineBytes) std::atomic<size_t> enqueue_pos_{0};
  alignas(kCacheLineBytes) std::atomic<size_t> dequeue_pos_{0};
};

/// Deterministic resumable iterator checkpoint serialized as canonical JSON.
struct PrefetchCheckpoint {
  uint32_t version{1};
  uint64_t epoch{0};
  uint64_t seed{0};
  uint32_t rank{0};
  uint32_t world_size{1};
  uint64_t batch_size{64};
  uint64_t shard_index{0};     // Index within this rank's deterministic shard plan
  uint64_t record_offset{0};   // Exact next row offset inside that shard
  uint64_t batches_consumed{0};
  std::string shard_path;

  std::string to_json() const;
  static PrefetchCheckpoint from_json(const std::string& json);
};

/// A prefetched zero-copy Arrow batch produced by a background C++ worker thread.
struct PrefetchedBatch {
  uint64_t global_batch_id{0};
  uint64_t shard_index{0};
  uint64_t start_row{0};
  uint64_t num_rows{0};
  std::string shard_path;

  // Stage timing in nanoseconds for stall attribution & profiling.
  uint64_t produce_start_ns{0};
  uint64_t io_ready_ns{0};
  uint64_t produce_end_ns{0};

  // Zero-copy Arrow RecordBatch ("features": FixedSizeList, "labels": Int64).
  arrow::ScopedArrowArray array;
  arrow::ScopedArrowSchema schema;
};

/// Storage I/O backend used by background PrefetchEngine worker threads.
enum class IoBackend : uint32_t {
  kMmap = 0,          // Zero-copy POSIX mmap (default)
  kIoUringDirect = 1, // Linux io_uring batched O_DIRECT async reads (auto-fallback to pread)
  kPosixPread = 2,    // POSIX pread fallback
};

/// Configuration for the C++20 warm-start PrefetchEngine.
///
/// Queueing bound (Little's Law):
///   To hide storage/preprocessing latency W_io at step arrival rate lambda:
///     prefetch_depth >= ceil(lambda * W_io) + num_workers.
struct PrefetchConfig {
  std::vector<std::string> shard_paths;
  uint64_t batch_size{64};
  size_t num_workers{4};
  size_t prefetch_depth{8};   // Bounded queue capacity (strict RAM backpressure)
  bool warm_start{true};      // Start background workers immediately at construction
  bool verify_crc{false};     // Verify full shard payload CRC32 on open
  bool shuffle_shards{false}; // Deterministic SplitMix64 shard shuffle per (seed, epoch)
  bool drop_last{false};
  uint64_t epoch{0};
  uint64_t seed{42};
  uint32_t rank{0};
  uint32_t world_size{1};

  /// Storage I/O backend for background workers (default: zero-copy mmap).
  IoBackend io_backend{IoBackend::kMmap};
  bool use_direct_io{true};
  uint32_t io_uring_queue_depth{32};

  /// Optional artificial I/O latency per batch (microseconds) for deterministic
  /// cold-vs-warm latency testing and stall-injection experiments.
  uint64_t simulated_io_delay_us{0};

  /// Optional custom per-batch worker hook executed on background threads
  /// right after mmap zero-copy export (e.g., native C++ DAG preprocessing).
  std::function<void(PrefetchedBatch&)> transform_hook;
};

/// Deterministic plan entry representing one scheduled batch slice.
struct ScheduledBatchTask {
  uint64_t global_batch_id{0};
  uint64_t plan_shard_index{0};
  uint64_t start_row{0};
  uint64_t count{0};
};

/// Thread-safe, warm-start, deterministic, resumable C++20 prefetch engine.
///
/// Architecture:
///   1. Deterministic Sharding: Given (shard_paths, seed, epoch, rank, world_size),
///      computes a rank-disjoint shard/slice plan deterministically without any
///      coordinator RPCs.
///   2. Sequence-Indexed Lock-Free Reorder Ring:
///      Workers execute in parallel claiming monotonic `ticket = produce_seq++`.
///      Each worker writes into `ring[ticket & mask]` once its slot state equals
///      `ticket` (bounded backpressure: workers can never run more than
///      `ring_capacity` batches ahead of the consumer), then release-stores
///      `state = ticket + 1`. The consumer reads strictly in ticket order
///      `0, 1, 2, ...`, guaranteeing 100% bit-exact deterministic batch order
///      regardless of worker thread interleaving!
///   3. Warm-Start:
///      When `warm_start=true`, worker threads spawn immediately in the
///      constructor so batches are already prefetched in the ring before the
///      training loop calls `next()` for the first step.
///   4. Exact Resumable Checkpointing:
///      `checkpoint()` returns the exact `(shard_index, record_offset)` cursor
///      after the most recently consumed batch. `from_checkpoint()` resumes
///      from that exact offset with bit-exact identical remaining batches.
class PrefetchEngine {
 public:
  explicit PrefetchEngine(PrefetchConfig config);
  PrefetchEngine(PrefetchConfig config, const PrefetchCheckpoint& resume_from);
  ~PrefetchEngine() noexcept;

  PrefetchEngine(const PrefetchEngine&) = delete;
  PrefetchEngine& operator=(const PrefetchEngine&) = delete;

  /// Explicitly starts workers if created with `warm_start=false`. Safe to call
  /// multiple times (idempotent).
  void start();

  /// Stops background workers and wakes any blocked threads.
  void stop() noexcept;

  /// Retrieves the next deterministic batch in order, or std::nullopt at EOF.
  /// If `warm_start=false`, triggers lazy worker startup on the first call.
  std::optional<PrefetchedBatch> next();

  /// Captures an exact deterministic JSON-serializable checkpoint representing
  /// the next unconsumed shard and record offset.
  PrefetchCheckpoint checkpoint() const;

  /// Introspection & diagnostics.
  uint64_t total_batches() const noexcept { return tasks_.size(); }
  uint64_t batches_consumed() const noexcept { return consumed_count_; }
  uint64_t batches_produced() const noexcept {
    return produced_count_.load(std::memory_order_acquire);
  }
  size_t ring_capacity() const noexcept { return ring_capacity_; }
  uint64_t first_batch_wait_ns() const noexcept { return first_batch_wait_ns_; }
  const std::vector<std::string>& assigned_shards() const noexcept {
    return assigned_shards_;
  }

 private:
  struct alignas(kCacheLineBytes) ReorderSlot {
    std::atomic<uint64_t> state{0};
    std::optional<PrefetchedBatch> batch;
  };

  void init_plan(const PrefetchCheckpoint* resume_from);
  void worker_loop(size_t worker_id);
  std::shared_ptr<MmapShardReader> get_or_open_shard(
      uint64_t plan_shard_index,
      std::vector<std::shared_ptr<MmapShardReader>>& local_cache);

  PrefetchConfig config_;
  std::vector<std::string> assigned_shards_;
  std::vector<uint64_t> assigned_shard_rows_;
  std::vector<ScheduledBatchTask> tasks_;

  const size_t ring_capacity_;
  const size_t ring_mask_;
  std::vector<ReorderSlot> ring_;

  alignas(kCacheLineBytes) std::atomic<uint64_t> next_produce_idx_{0};
  alignas(kCacheLineBytes) std::atomic<uint64_t> produced_count_{0};
  alignas(kCacheLineBytes) std::atomic<bool> stop_requested_{false};
  alignas(kCacheLineBytes) std::atomic<bool> has_error_{false};

  // Consumer-owned state (accessed only on consumer thread).
  uint64_t next_consume_idx_{0};
  uint64_t consumed_count_{0};
  uint64_t initial_batches_consumed_{0};
  uint64_t first_batch_wait_ns_{0};
  bool started_{false};

  // Slow-path parking primitives (touched only when ring is completely full/empty).
  alignas(kCacheLineBytes) std::atomic<uint32_t> consumer_waiters_{0};
  alignas(kCacheLineBytes) std::atomic<uint32_t> producer_waiters_{0};
  std::mutex wake_mutex_;
  std::condition_variable cv_producer_;
  std::condition_variable cv_consumer_;

  std::mutex error_mutex_;
  std::exception_ptr worker_error_;

  std::vector<std::thread> workers_;
};

}  // namespace streamledger

#endif  // STREAMLEDGER_PREFETCH_ENGINE_HPP
