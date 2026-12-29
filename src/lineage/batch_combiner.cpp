#include "streamledger/lineage_client.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

namespace streamledger {

namespace {

uint64_t now_steady_ns() noexcept {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

inline uint64_t mix64(uint64_t x) noexcept {
  x ^= x >> 30U;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27U;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31U;
  return x;
}

inline uint64_t hash_edge_key(uint64_t job_id,
                              uint32_t shard_id,
                              uint32_t dag_hash_id) noexcept {
  const uint64_t k2 =
      (static_cast<uint64_t>(shard_id) << 32U) | static_cast<uint64_t>(dag_hash_id);
  return mix64(job_id ^ mix64(k2 + 0x9e3779b97f4a7c15ULL));
}

inline bool edge_key_less(const CombinedLineageEdge& a,
                          const CombinedLineageEdge& b) noexcept {
  if (a.job_id != b.job_id) return a.job_id < b.job_id;
  if (a.shard_id != b.shard_id) return a.shard_id < b.shard_id;
  return a.dag_hash_id < b.dag_hash_id;
}

/// Cache-friendly flat open-addressed linear-probing aggregation map.
/// Avoids node-based pointer chasing of std::unordered_map and stays L2-cache
/// resident during Phase 1 pre-dedup and Phase 3 partition reduction.
class FlatLineageAggMap {
 public:
  explicit FlatLineageAggMap(size_t initial_pow2_capacity = 4096)
      : slots_(initial_pow2_capacity), mask_(initial_pow2_capacity - 1) {}

  void add_raw(const RawLineageEvent& ev) {
    if ((size_ + 1) * 10 >= slots_.size() * 7) {
      rehash(slots_.size() * 2);
    }
    const uint64_t h = hash_edge_key(ev.job_id, ev.shard_id, ev.dag_hash_id);
    size_t idx = static_cast<size_t>(h) & mask_;
    for (;;) {
      Slot& s = slots_[idx];
      if (!s.occupied) {
        s.occupied = true;
        s.hash = h;
        s.edge = CombinedLineageEdge{
            ev.job_id, ev.shard_id, ev.dag_hash_id,
            1ULL, static_cast<uint64_t>(ev.num_rows),
            ev.timestamp_ns, ev.timestamp_ns};
        ++size_;
        return;
      }
      if (s.hash == h && s.edge.job_id == ev.job_id &&
          s.edge.shard_id == ev.shard_id &&
          s.edge.dag_hash_id == ev.dag_hash_id) {
        s.edge.read_count += 1ULL;
        s.edge.total_rows += static_cast<uint64_t>(ev.num_rows);
        if (ev.timestamp_ns < s.edge.min_timestamp_ns) {
          s.edge.min_timestamp_ns = ev.timestamp_ns;
        }
        if (ev.timestamp_ns > s.edge.max_timestamp_ns) {
          s.edge.max_timestamp_ns = ev.timestamp_ns;
        }
        return;
      }
      idx = (idx + 1) & mask_;
    }
  }

  void merge_partial(const CombinedLineageEdge& partial, uint64_t h) {
    if ((size_ + 1) * 10 >= slots_.size() * 7) {
      rehash(slots_.size() * 2);
    }
    size_t idx = static_cast<size_t>(h) & mask_;
    for (;;) {
      Slot& s = slots_[idx];
      if (!s.occupied) {
        s.occupied = true;
        s.hash = h;
        s.edge = partial;
        ++size_;
        return;
      }
      if (s.hash == h && s.edge.job_id == partial.job_id &&
          s.edge.shard_id == partial.shard_id &&
          s.edge.dag_hash_id == partial.dag_hash_id) {
        s.edge.read_count += partial.read_count;
        s.edge.total_rows += partial.total_rows;
        if (partial.min_timestamp_ns < s.edge.min_timestamp_ns) {
          s.edge.min_timestamp_ns = partial.min_timestamp_ns;
        }
        if (partial.max_timestamp_ns > s.edge.max_timestamp_ns) {
          s.edge.max_timestamp_ns = partial.max_timestamp_ns;
        }
        return;
      }
      idx = (idx + 1) & mask_;
    }
  }

  template <typename Fn>
  void for_each(Fn&& fn) const {
    for (const auto& s : slots_) {
      if (s.occupied) {
        fn(s.edge, s.hash);
      }
    }
  }

  size_t size() const noexcept { return size_; }

 private:
  struct Slot {
    bool occupied{false};
    uint64_t hash{0};
    CombinedLineageEdge edge{};
  };

  void rehash(size_t new_cap) {
    std::vector<Slot> next(new_cap);
    const size_t next_mask = new_cap - 1;
    for (const auto& s : slots_) {
      if (!s.occupied) continue;
      size_t idx = static_cast<size_t>(s.hash) & next_mask;
      while (next[idx].occupied) {
        idx = (idx + 1) & next_mask;
      }
      next[idx] = s;
    }
    slots_ = std::move(next);
    mask_ = next_mask;
  }

  std::vector<Slot> slots_;
  size_t mask_{0};
  size_t size_{0};
};

size_t next_pow2_min(size_t v, size_t min_val) noexcept {
  size_t p = min_val;
  while (p < v) p <<= 1U;
  return p;
}

}  // namespace

std::vector<RawLineageEvent> LineageBatchCombiner::generate_synthetic_events(
    size_t num_events,
    uint32_t num_jobs,
    uint32_t shards_per_job,
    uint32_t dags_per_job,
    uint64_t seed) {
  std::vector<RawLineageEvent> events(num_events);
  uint64_t state = seed ^ 0x9e3779b97f4a7c15ULL;
  for (size_t i = 0; i < num_events; ++i) {
    state += 0x9e3779b97f4a7c15ULL;
    const uint64_t r = mix64(state);
    RawLineageEvent ev;
    ev.job_id = 1000ULL + (r % num_jobs);
    ev.shard_id = static_cast<uint32_t>((r >> 16U) % shards_per_job);
    ev.dag_hash_id = static_cast<uint32_t>((r >> 32U) % dags_per_job);
    ev.worker_id = static_cast<uint32_t>((r >> 44U) % 64U);
    ev.num_rows = 64U + static_cast<uint32_t>((r >> 52U) & 0x3FU);
    ev.timestamp_ns = 1700000000000000000ULL + static_cast<uint64_t>(i) * 100ULL;
    events[i] = ev;
  }
  return events;
}

std::vector<CombinedLineageEdge> LineageBatchCombiner::combine_naive(
    const std::vector<RawLineageEvent>& events,
    CombinerProfile* out_profile) {
  const uint64_t t0 = now_steady_ns();
  std::vector<CombinedLineageEdge> out;
  if (events.empty()) {
    if (out_profile) {
      *out_profile = CombinerProfile{};
    }
    return out;
  }

  // Naive unpartitioned global sort over all N raw events (O(N log N) over full RAM).
  std::vector<RawLineageEvent> sorted = events;
  std::sort(sorted.begin(), sorted.end(),
            [](const RawLineageEvent& a, const RawLineageEvent& b) {
              if (a.job_id != b.job_id) return a.job_id < b.job_id;
              if (a.shard_id != b.shard_id) return a.shard_id < b.shard_id;
              return a.dag_hash_id < b.dag_hash_id;
            });

  CombinedLineageEdge cur{
      sorted[0].job_id, sorted[0].shard_id, sorted[0].dag_hash_id,
      1ULL, static_cast<uint64_t>(sorted[0].num_rows),
      sorted[0].timestamp_ns, sorted[0].timestamp_ns};

  for (size_t i = 1; i < sorted.size(); ++i) {
    const auto& ev = sorted[i];
    if (ev.job_id == cur.job_id && ev.shard_id == cur.shard_id &&
        ev.dag_hash_id == cur.dag_hash_id) {
      cur.read_count += 1ULL;
      cur.total_rows += static_cast<uint64_t>(ev.num_rows);
      if (ev.timestamp_ns < cur.min_timestamp_ns) cur.min_timestamp_ns = ev.timestamp_ns;
      if (ev.timestamp_ns > cur.max_timestamp_ns) cur.max_timestamp_ns = ev.timestamp_ns;
    } else {
      out.push_back(cur);
      cur = CombinedLineageEdge{
          ev.job_id, ev.shard_id, ev.dag_hash_id,
          1ULL, static_cast<uint64_t>(ev.num_rows),
          ev.timestamp_ns, ev.timestamp_ns};
    }
  }
  out.push_back(cur);

  const uint64_t total_ns = now_steady_ns() - t0;
  if (out_profile) {
    out_profile->input_events = events.size();
    out_profile->post_phase1_entries = events.size();
    out_profile->output_unique_edges = out.size();
    out_profile->phase1_prededup_ns = 0;
    out_profile->phase2_partition_ns = 0;
    out_profile->phase3_reduce_ns = total_ns;
    out_profile->total_ns = total_ns;
    out_profile->dedup_ratio =
        out.empty() ? 1.0 : static_cast<double>(events.size()) / static_cast<double>(out.size());
  }
  return out;
}

std::vector<CombinedLineageEdge> LineageBatchCombiner::combine_three_phase(
    const std::vector<RawLineageEvent>& events,
    size_t num_threads,
    size_t num_partitions,
    CombinerProfile* out_profile) {
  const uint64_t t_start = now_steady_ns();
  std::vector<CombinedLineageEdge> result;
  if (events.empty()) {
    if (out_profile) *out_profile = CombinerProfile{};
    return result;
  }

  const size_t n_threads = std::max<size_t>(1, std::min(num_threads, events.size()));
  const size_t n_parts = next_pow2_min(num_partitions, 8);
  const size_t part_mask = n_parts - 1;

  // --------------------------------------------------------------------------
  // Phase 1: Parallel thread-local flat open-addressed pre-deduplication.
  // Sweeps N raw events in parallel across disjoint slices, collapsing
  // duplicate worker reads ~1000x before ANY cross-thread shuffling occurs.
  // --------------------------------------------------------------------------
  const uint64_t t_p1 = now_steady_ns();
  std::vector<FlatLineageAggMap> local_maps;
  local_maps.reserve(n_threads);
  for (size_t t = 0; t < n_threads; ++t) {
    local_maps.emplace_back(4096);
  }

  {
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    const size_t chunk = (events.size() + n_threads - 1) / n_threads;
    for (size_t t = 0; t < n_threads; ++t) {
      const size_t begin = t * chunk;
      const size_t end = std::min(begin + chunk, events.size());
      if (begin >= end) continue;
      workers.emplace_back([&, t, begin, end]() {
        auto& map = local_maps[t];
        for (size_t i = begin; i < end; ++i) {
          map.add_raw(events[i]);
        }
      });
    }
    for (auto& w : workers) w.join();
  }
  const uint64_t phase1_ns = now_steady_ns() - t_p1;

  // --------------------------------------------------------------------------
  // Phase 2: Cache-resident hash-partitioned shuffle of pre-deduped partials.
  // Moves only `post_phase1_entries` (~1000x smaller than raw `events`).
  // --------------------------------------------------------------------------
  const uint64_t t_p2 = now_steady_ns();
  struct HashedPartial {
    CombinedLineageEdge edge;
    uint64_t hash;
  };
  // Matrix: thread_buckets[t][p] -> zero write contention across threads!
  std::vector<std::vector<std::vector<HashedPartial>>> thread_buckets(
      n_threads, std::vector<std::vector<HashedPartial>>(n_parts));

  uint64_t post_phase1_entries = 0;
  for (const auto& m : local_maps) {
    post_phase1_entries += m.size();
  }

  {
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (size_t t = 0; t < n_threads; ++t) {
      workers.emplace_back([&, t]() {
        auto& buckets = thread_buckets[t];
        local_maps[t].for_each([&](const CombinedLineageEdge& edge, uint64_t h) {
          const size_t p = static_cast<size_t>(h >> 32U) & part_mask;
          buckets[p].push_back(HashedPartial{edge, h});
        });
      });
    }
    for (auto& w : workers) w.join();
  }
  const uint64_t phase2_ns = now_steady_ns() - t_p2;

  // --------------------------------------------------------------------------
  // Phase 3: Parallel partition-local final reduction + deterministic merge.
  // Each partition is processed independently in L1/L2 cache with zero locks.
  // --------------------------------------------------------------------------
  const uint64_t t_p3 = now_steady_ns();
  std::vector<std::vector<CombinedLineageEdge>> part_outputs(n_parts);
  {
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    const size_t parts_per_thread = (n_parts + n_threads - 1) / n_threads;
    for (size_t t = 0; t < n_threads; ++t) {
      const size_t p_begin = t * parts_per_thread;
      const size_t p_end = std::min(p_begin + parts_per_thread, n_parts);
      if (p_begin >= p_end) continue;
      workers.emplace_back([&, p_begin, p_end]() {
        for (size_t p = p_begin; p < p_end; ++p) {
          FlatLineageAggMap reducer(256);
          for (size_t src_t = 0; src_t < n_threads; ++src_t) {
            for (const auto& item : thread_buckets[src_t][p]) {
              reducer.merge_partial(item.edge, item.hash);
            }
          }
          auto& out_vec = part_outputs[p];
          out_vec.reserve(reducer.size());
          reducer.for_each([&](const CombinedLineageEdge& edge, uint64_t) {
            out_vec.push_back(edge);
          });
        }
      });
    }
    for (auto& w : workers) w.join();
  }

  size_t total_unique = 0;
  for (const auto& pv : part_outputs) total_unique += pv.size();
  result.reserve(total_unique);
  for (auto& pv : part_outputs) {
    result.insert(result.end(), pv.begin(), pv.end());
  }
  std::sort(result.begin(), result.end(), edge_key_less);

  const uint64_t phase3_ns = now_steady_ns() - t_p3;
  const uint64_t total_ns = now_steady_ns() - t_start;

  if (out_profile) {
    out_profile->input_events = events.size();
    out_profile->post_phase1_entries = post_phase1_entries;
    out_profile->output_unique_edges = result.size();
    out_profile->phase1_prededup_ns = phase1_ns;
    out_profile->phase2_partition_ns = phase2_ns;
    out_profile->phase3_reduce_ns = phase3_ns;
    out_profile->total_ns = total_ns;
    out_profile->dedup_ratio =
        result.empty() ? 1.0
                       : static_cast<double>(events.size()) /
                             static_cast<double>(result.size());
  }
  return result;
}

}  // namespace streamledger
