#include "streamledger/prefetch_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "streamledger/io_uring_reader.hpp"

namespace streamledger {

namespace {

uint64_t now_steady_ns() noexcept {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

size_t next_pow2(size_t v) noexcept {
  size_t p = 1;
  while (p < v) {
    p <<= 1U;
  }
  return p;
}

/// Deterministic SplitMix64 PRNG (identical across all platforms/compilers).
class SplitMix64 {
 public:
  explicit SplitMix64(uint64_t seed) noexcept : state_(seed) {}

  uint64_t next() noexcept {
    uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
  }

 private:
  uint64_t state_;
};

std::string json_escape(const std::string& s) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char ch : s) {
    switch (ch) {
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
        if (ch < 0x20U) {
          out += "\\u00";
          out.push_back(kHex[(ch >> 4U) & 0x0FU]);
          out.push_back(kHex[ch & 0x0FU]);
        } else {
          out.push_back(static_cast<char>(ch));
        }
        break;
    }
  }
  return out;
}

std::string extract_json_string_field(const std::string& json, const std::string& key) {
  const std::string needle = "\"" + key + "\"";
  const size_t key_pos = json.find(needle);
  if (key_pos == std::string::npos) {
    throw std::runtime_error("Checkpoint JSON missing string field: " + key);
  }
  const size_t colon = json.find(':', key_pos + needle.size());
  if (colon == std::string::npos) {
    throw std::runtime_error("Malformed checkpoint JSON near field: " + key);
  }
  const size_t open_q = json.find('"', colon + 1);
  if (open_q == std::string::npos) {
    throw std::runtime_error("Expected string value for checkpoint field: " + key);
  }
  std::string out;
  for (size_t i = open_q + 1; i < json.size(); ++i) {
    if (json[i] == '\\' && i + 1 < json.size()) {
      ++i;
      switch (json[i]) {
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        default:
          out.push_back(json[i]);
          break;
      }
    } else if (json[i] == '"') {
      return out;
    } else {
      out.push_back(json[i]);
    }
  }
  throw std::runtime_error("Unterminated string value in checkpoint JSON: " + key);
}

uint64_t extract_json_u64_field(const std::string& json, const std::string& key) {
  const std::string needle = "\"" + key + "\"";
  const size_t key_pos = json.find(needle);
  if (key_pos == std::string::npos) {
    throw std::runtime_error("Checkpoint JSON missing integer field: " + key);
  }
  const size_t colon = json.find(':', key_pos + needle.size());
  if (colon == std::string::npos) {
    throw std::runtime_error("Malformed checkpoint JSON near field: " + key);
  }
  size_t p = colon + 1;
  while (p < json.size() && (json[p] == ' ' || json[p] == '\t' || json[p] == '\n' || json[p] == '\r')) {
    ++p;
  }
  size_t end = p;
  while (end < json.size() && json[end] >= '0' && json[end] <= '9') {
    ++end;
  }
  if (end == p) {
    throw std::runtime_error("Expected unsigned integer for checkpoint field: " + key);
  }
  return std::stoull(json.substr(p, end - p));
}

}  // namespace

// ============================================================================
// PrefetchCheckpoint
// ============================================================================

std::string PrefetchCheckpoint::to_json() const {
  std::ostringstream oss;
  oss << "{\n"
      << "  \"version\": " << version << ",\n"
      << "  \"epoch\": " << epoch << ",\n"
      << "  \"seed\": " << seed << ",\n"
      << "  \"rank\": " << rank << ",\n"
      << "  \"world_size\": " << world_size << ",\n"
      << "  \"batch_size\": " << batch_size << ",\n"
      << "  \"shard_index\": " << shard_index << ",\n"
      << "  \"record_offset\": " << record_offset << ",\n"
      << "  \"batches_consumed\": " << batches_consumed << ",\n"
      << "  \"shard_path\": \"" << json_escape(shard_path) << "\"\n"
      << "}";
  return oss.str();
}

PrefetchCheckpoint PrefetchCheckpoint::from_json(const std::string& json) {
  PrefetchCheckpoint ckpt;
  ckpt.version = static_cast<uint32_t>(extract_json_u64_field(json, "version"));
  if (ckpt.version != 1) {
    throw std::runtime_error("Unsupported PrefetchCheckpoint version: " +
                             std::to_string(ckpt.version));
  }
  ckpt.epoch = extract_json_u64_field(json, "epoch");
  ckpt.seed = extract_json_u64_field(json, "seed");
  ckpt.rank = static_cast<uint32_t>(extract_json_u64_field(json, "rank"));
  ckpt.world_size = static_cast<uint32_t>(extract_json_u64_field(json, "world_size"));
  ckpt.batch_size = extract_json_u64_field(json, "batch_size");
  ckpt.shard_index = extract_json_u64_field(json, "shard_index");
  ckpt.record_offset = extract_json_u64_field(json, "record_offset");
  ckpt.batches_consumed = extract_json_u64_field(json, "batches_consumed");
  ckpt.shard_path = extract_json_string_field(json, "shard_path");
  return ckpt;
}

// ============================================================================
// PrefetchEngine
// ============================================================================

PrefetchEngine::PrefetchEngine(PrefetchConfig config)
    : config_(std::move(config)),
      ring_capacity_(next_pow2(std::max<size_t>(2, config_.prefetch_depth))),
      ring_mask_(ring_capacity_ - 1),
      ring_(ring_capacity_) {
  init_plan(nullptr);
  if (config_.warm_start) {
    start();
  }
}

PrefetchEngine::PrefetchEngine(PrefetchConfig config,
                               const PrefetchCheckpoint& resume_from)
    : config_(std::move(config)),
      ring_capacity_(next_pow2(std::max<size_t>(2, config_.prefetch_depth))),
      ring_mask_(ring_capacity_ - 1),
      ring_(ring_capacity_) {
  init_plan(&resume_from);
  if (config_.warm_start) {
    start();
  }
}

PrefetchEngine::~PrefetchEngine() noexcept {
  stop();
  for (auto& slot : ring_) {
    slot.batch.reset();
  }
}

void PrefetchEngine::init_plan(const PrefetchCheckpoint* resume_from) {
  if (config_.shard_paths.empty()) {
    throw std::invalid_argument("PrefetchConfig::shard_paths must not be empty");
  }
  if (config_.batch_size == 0) {
    throw std::invalid_argument("PrefetchConfig::batch_size must be >= 1");
  }
  if (config_.world_size == 0 || config_.rank >= config_.world_size) {
    throw std::invalid_argument("Invalid rank/world_size configuration");
  }
  if (config_.num_workers == 0) {
    config_.num_workers = 1;
  }

  // Validate checkpoint compatibility if resuming.
  if (resume_from != nullptr) {
    if (resume_from->rank != config_.rank ||
        resume_from->world_size != config_.world_size ||
        resume_from->epoch != config_.epoch ||
        resume_from->seed != config_.seed ||
        resume_from->batch_size != config_.batch_size) {
      throw std::invalid_argument(
          "PrefetchCheckpoint metadata (rank/world_size/epoch/seed/batch_size) "
          "does not match PrefetchConfig");
    }
  }

  // 1. Deterministic ordering (optional SplitMix64 Fisher-Yates shuffle).
  std::vector<std::string> ordered_shards = config_.shard_paths;
  if (config_.shuffle_shards && ordered_shards.size() > 1) {
    const uint64_t combined_seed =
        config_.seed ^ (config_.epoch * 0x9E3779B97F4A7C15ULL + 0x517CC1B727220A95ULL);
    SplitMix64 rng(combined_seed);
    for (size_t i = ordered_shards.size() - 1; i > 0; --i) {
      const size_t j = static_cast<size_t>(rng.next() % (i + 1));
      std::swap(ordered_shards[i], ordered_shards[j]);
    }
  }

  // 2. Deterministic rank/world_size partitioning:
  //    - If num_shards >= world_size: assign disjoint shards round-robin.
  //    - If num_shards <  world_size: assign disjoint record ranges per shard.
  const bool shard_level_partition = ordered_shards.size() >= config_.world_size;
  if (shard_level_partition) {
    for (size_t i = 0; i < ordered_shards.size(); ++i) {
      if (i % config_.world_size == config_.rank) {
        assigned_shards_.push_back(ordered_shards[i]);
      }
    }
  } else {
    assigned_shards_ = ordered_shards;
  }

  // Read lightweight 80B headers (without payload CRC) to construct the exact
  // deterministic batch schedule upfront.
  assigned_shard_rows_.reserve(assigned_shards_.size());
  uint64_t global_batch_id = 0;

  for (size_t s = 0; s < assigned_shards_.size(); ++s) {
    auto header_reader =
        MmapShardReader::open(assigned_shards_[s], /*verify_payload_crc=*/false);
    const uint64_t total_rows = header_reader->num_records();
    assigned_shard_rows_.push_back(total_rows);

    uint64_t range_begin = 0;
    uint64_t range_end = total_rows;
    if (!shard_level_partition) {
      const uint64_t base_chunk = total_rows / config_.world_size;
      const uint64_t rem = total_rows % config_.world_size;
      range_begin =
          config_.rank * base_chunk + std::min<uint64_t>(config_.rank, rem);
      range_end = range_begin + base_chunk + (config_.rank < rem ? 1 : 0);
    }

    for (uint64_t row = range_begin; row < range_end; row += config_.batch_size) {
      const uint64_t count = std::min(config_.batch_size, range_end - row);
      if (config_.drop_last && count < config_.batch_size) {
        break;
      }
      tasks_.push_back(ScheduledBatchTask{
          global_batch_id++, static_cast<uint64_t>(s), row, count});
    }
  }

  // 3. Apply exact checkpoint resume cursor if provided.
  if (resume_from != nullptr) {
    initial_batches_consumed_ = resume_from->batches_consumed;
    if (resume_from->shard_index >= assigned_shards_.size()) {
      // Checkpoint was recorded at EOF.
      next_produce_idx_.store(tasks_.size(), std::memory_order_relaxed);
      next_consume_idx_ = tasks_.size();
    } else {
      if (!resume_from->shard_path.empty() &&
          assigned_shards_[static_cast<size_t>(resume_from->shard_index)] !=
              resume_from->shard_path) {
        throw std::invalid_argument(
            "Checkpoint shard_path mismatch at shard_index=" +
            std::to_string(resume_from->shard_index));
      }
      // Find first scheduled task at or after (shard_index, record_offset).
      size_t resume_idx = tasks_.size();
      for (size_t i = 0; i < tasks_.size(); ++i) {
        const auto& t = tasks_[i];
        if (t.plan_shard_index > resume_from->shard_index ||
            (t.plan_shard_index == resume_from->shard_index &&
             t.start_row >= resume_from->record_offset)) {
          resume_idx = i;
          break;
        }
      }
      next_produce_idx_.store(resume_idx, std::memory_order_relaxed);
      next_consume_idx_ = resume_idx;
    }
  }

  // Initialize reorder ring states starting from `next_consume_idx_`.
  // Slot `(idx & ring_mask_)` is ready for producer ticket `idx`.
  for (size_t i = 0; i < ring_capacity_; ++i) {
    const uint64_t ticket = next_consume_idx_ + i;
    ring_[ticket & ring_mask_].state.store(ticket, std::memory_order_relaxed);
  }
}

void PrefetchEngine::start() {
  if (started_) {
    return;
  }
  started_ = true;
  if (next_consume_idx_ >= tasks_.size()) {
    return;
  }
  const size_t n_workers = std::min<size_t>(
      config_.num_workers, static_cast<size_t>(tasks_.size() - next_consume_idx_));
  workers_.reserve(n_workers);
  for (size_t w = 0; w < n_workers; ++w) {
    workers_.emplace_back(&PrefetchEngine::worker_loop, this, w);
  }
}

void PrefetchEngine::stop() noexcept {
  stop_requested_.store(true, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lock(wake_mutex_);
    cv_producer_.notify_all();
    cv_consumer_.notify_all();
  }
  for (auto& t : workers_) {
    if (t.joinable()) {
      t.join();
    }
  }
  workers_.clear();
}

std::shared_ptr<MmapShardReader> PrefetchEngine::get_or_open_shard(
    uint64_t plan_shard_index,
    std::vector<std::shared_ptr<MmapShardReader>>& local_cache) {
  auto& cached = local_cache[static_cast<size_t>(plan_shard_index)];
  if (!cached) {
    auto uptr = MmapShardReader::open(
        assigned_shards_[static_cast<size_t>(plan_shard_index)],
        config_.verify_crc);
    cached = std::shared_ptr<MmapShardReader>(std::move(uptr));
  }
  return cached;
}

void PrefetchEngine::worker_loop(size_t /*worker_id*/) {
  std::vector<std::shared_ptr<MmapShardReader>> local_cache(assigned_shards_.size());
  std::vector<std::unique_ptr<IoUringShardReader>> local_uring_cache(assigned_shards_.size());

  try {
    for (;;) {
      if (stop_requested_.load(std::memory_order_acquire)) {
        return;
      }

      const uint64_t ticket =
          next_produce_idx_.fetch_add(1, std::memory_order_relaxed);
      if (ticket >= tasks_.size()) {
        return;
      }

      const auto& task = tasks_[static_cast<size_t>(ticket)];
      ReorderSlot& slot = ring_[ticket & ring_mask_];

      // Bounded backpressure: wait until consumer frees `slot` for `ticket`.
      // Fast path checks atomic without locking; slow path parks cleanly on cv.
      int spins = 0;
      while (slot.state.load(std::memory_order_acquire) != ticket) {
        if (stop_requested_.load(std::memory_order_acquire)) {
          return;
        }
        if (spins < 32) {
          ++spins;
          std::this_thread::yield();
        } else {
          std::unique_lock<std::mutex> lk(wake_mutex_);
          producer_waiters_.fetch_add(1, std::memory_order_seq_cst);
          cv_producer_.wait(lk, [&] {
            return stop_requested_.load(std::memory_order_acquire) ||
                   slot.state.load(std::memory_order_acquire) == ticket;
          });
          producer_waiters_.fetch_sub(1, std::memory_order_relaxed);
        }
      }

      if (stop_requested_.load(std::memory_order_acquire)) {
        return;
      }

      // Produce Arrow batch from configured storage I/O backend.
      PrefetchedBatch batch;
      batch.global_batch_id = task.global_batch_id;
      batch.shard_index = task.plan_shard_index;
      batch.start_row = task.start_row;
      batch.num_rows = task.count;
      batch.shard_path = assigned_shards_[static_cast<size_t>(task.plan_shard_index)];
      batch.produce_start_ns = now_steady_ns();

      if (config_.simulated_io_delay_us > 0) {
        std::this_thread::sleep_for(
            std::chrono::microseconds(config_.simulated_io_delay_us));
      }

      if (config_.io_backend == IoBackend::kMmap) {
        auto reader = get_or_open_shard(task.plan_shard_index, local_cache);
        reader->export_batch_arrow(
            task.start_row, task.count, batch.array.get(), batch.schema.get());
      } else {
        auto& ureader = local_uring_cache[static_cast<size_t>(task.plan_shard_index)];
        if (!ureader) {
          const IoUringMode mode = (config_.io_backend == IoBackend::kPosixPread)
                                       ? IoUringMode::kPosixPread
                                       : IoUringMode::kAuto;
          ureader = IoUringShardReader::open(
              assigned_shards_[static_cast<size_t>(task.plan_shard_index)],
              config_.verify_crc,
              config_.use_direct_io,
              config_.io_uring_queue_depth,
              mode);
        }
        ureader->export_batch_arrow(
            task.start_row, task.count, batch.array.get(), batch.schema.get());
      }
      batch.io_ready_ns = now_steady_ns();

      if (config_.transform_hook) {
        config_.transform_hook(batch);
      }
      batch.produce_end_ns = now_steady_ns();

      // Publish into slot with seq_cst so Dekker check against consumer_waiters_
      // is strictly ordered (zero missed wakeups, zero mutex traffic on fast path).
      slot.batch.emplace(std::move(batch));
      slot.state.store(ticket + 1, std::memory_order_seq_cst);
      produced_count_.fetch_add(1, std::memory_order_release);

      if (consumer_waiters_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(wake_mutex_);
        cv_consumer_.notify_one();
      }
    }
  } catch (...) {
    {
      std::lock_guard<std::mutex> lk(error_mutex_);
      if (!worker_error_) {
        worker_error_ = std::current_exception();
      }
    }
    has_error_.store(true, std::memory_order_release);
    stop_requested_.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(wake_mutex_);
    }
    cv_consumer_.notify_all();
    cv_producer_.notify_all();
  }
}

std::optional<PrefetchedBatch> PrefetchEngine::next() {
  const uint64_t t_call = now_steady_ns();
  if (!started_) {
    start();
  }

  if (next_consume_idx_ >= tasks_.size()) {
    return std::nullopt;
  }

  const uint64_t ticket = next_consume_idx_;
  ReorderSlot& slot = ring_[ticket & ring_mask_];

  int spins = 0;
  while (slot.state.load(std::memory_order_acquire) != ticket + 1) {
    if (has_error_.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> lk(error_mutex_);
      if (worker_error_) {
        std::rethrow_exception(worker_error_);
      }
    }
    if (stop_requested_.load(std::memory_order_acquire)) {
      return std::nullopt;
    }
    if (spins < 32) {
      ++spins;
      std::this_thread::yield();
    } else {
      std::unique_lock<std::mutex> lk(wake_mutex_);
      consumer_waiters_.fetch_add(1, std::memory_order_seq_cst);
      cv_consumer_.wait(lk, [&] {
        return has_error_.load(std::memory_order_acquire) ||
               stop_requested_.load(std::memory_order_acquire) ||
               slot.state.load(std::memory_order_acquire) == ticket + 1;
      });
      consumer_waiters_.fetch_sub(1, std::memory_order_relaxed);
    }
  }

  PrefetchedBatch out = std::move(*slot.batch);
  slot.batch.reset();

  // Release slot for future wrap-around ticket `ticket + ring_capacity_`.
  slot.state.store(ticket + ring_capacity_, std::memory_order_seq_cst);
  if (producer_waiters_.load(std::memory_order_seq_cst) > 0) {
    std::lock_guard<std::mutex> lk(wake_mutex_);
    cv_producer_.notify_all();
  }

  if (consumed_count_ == 0) {
    first_batch_wait_ns_ = now_steady_ns() - t_call;
  }
  ++next_consume_idx_;
  ++consumed_count_;
  return out;
}

PrefetchCheckpoint PrefetchEngine::checkpoint() const {
  PrefetchCheckpoint ckpt;
  ckpt.version = 1;
  ckpt.epoch = config_.epoch;
  ckpt.seed = config_.seed;
  ckpt.rank = config_.rank;
  ckpt.world_size = config_.world_size;
  ckpt.batch_size = config_.batch_size;
  ckpt.batches_consumed = initial_batches_consumed_ + consumed_count_;

  if (next_consume_idx_ >= tasks_.size()) {
    ckpt.shard_index = assigned_shards_.size();
    ckpt.record_offset = 0;
    ckpt.shard_path = "";
  } else {
    const auto& next_task = tasks_[static_cast<size_t>(next_consume_idx_)];
    ckpt.shard_index = next_task.plan_shard_index;
    ckpt.record_offset = next_task.start_row;
    ckpt.shard_path = assigned_shards_[static_cast<size_t>(next_task.plan_shard_index)];
  }
  return ckpt;
}

}  // namespace streamledger
