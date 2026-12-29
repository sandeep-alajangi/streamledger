#ifndef STREAMLEDGER_LINEAGE_CLIENT_HPP
#define STREAMLEDGER_LINEAGE_CLIENT_HPP

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace streamledger {

/// Lock-free cache-line-padded SPSC ring buffer for zero-blocking hot-path
/// lineage telemetry emission.
///
/// Memory ordering contract:
///   - Producer reads `head_` (acquire) and updates `tail_` (release).
///   - Consumer reads `tail_` (acquire) and updates `head_` (release).
///   - Never blocks or allocates on the hot path; returns false if full.
template <typename T>
class SpscRingBuffer {
 public:
  explicit SpscRingBuffer(size_t min_capacity)
      : capacity_(next_pow2(min_capacity < 2 ? 2 : min_capacity)),
        mask_(capacity_ - 1),
        storage_(capacity_) {}

  SpscRingBuffer(const SpscRingBuffer&) = delete;
  SpscRingBuffer& operator=(const SpscRingBuffer&) = delete;

  bool try_push(T&& item) noexcept {
    const size_t tail = tail_.load(std::memory_order_relaxed);
    const size_t next_tail = tail + 1;
    if (next_tail - head_.load(std::memory_order_acquire) > capacity_) {
      return false;
    }
    storage_[tail & mask_] = std::move(item);
    tail_.store(next_tail, std::memory_order_release);
    return true;
  }

  bool try_pop(T& out) noexcept {
    const size_t head = head_.load(std::memory_order_relaxed);
    if (head == tail_.load(std::memory_order_acquire)) {
      return false;
    }
    out = std::move(storage_[head & mask_]);
    head_.store(head + 1, std::memory_order_release);
    return true;
  }

  size_t capacity() const noexcept { return capacity_; }
  size_t approx_size() const noexcept {
    const size_t t = tail_.load(std::memory_order_acquire);
    const size_t h = head_.load(std::memory_order_acquire);
    return t >= h ? (t - h) : 0;
  }

 private:
  static size_t next_pow2(size_t n) noexcept {
    size_t p = 1;
    while (p < n) p <<= 1U;
    return p;
  }

  const size_t capacity_;
  const size_t mask_;
  std::vector<T> storage_;
  alignas(64) std::atomic<size_t> head_{0};
  alignas(64) std::atomic<size_t> tail_{0};
};

// ============================================================================
// Cryptographic Merkle-Rooted Lineage Graph
//   Dataset -> Shards (Merkle Root) -> TransformDAG -> Checkpoint
// ============================================================================

struct ShardManifest {
  std::string shard_id;
  uint64_t num_records{0};
  uint32_t content_crc32{0};
};

struct MerkleProofStep {
  std::string sibling_hash;
  bool sibling_is_left{false};
};

struct MerkleProof {
  size_t leaf_index{0};
  std::string leaf_hash;
  std::vector<MerkleProofStep> steps;
};

struct LineageGraph {
  std::string job_id;
  std::string dispatcher_id;
  std::string dataset_id;
  std::vector<ShardManifest> shards;  // Sorted canonically by shard_id

  // Cryptographic SHA-256 hashes
  std::vector<std::string> shard_leaf_hashes;
  std::string dataset_merkle_root;
  std::string dag_logical_hash;
  std::string dag_physical_hash;
  std::string dag_node_hash;
  std::string checkpoint_id;
  std::string checkpoint_payload_hash;
  uint64_t checkpoint_batches_consumed{0};
  std::string graph_root_hash;

  /// Exports a human-auditable JSON summary of the lineage graph.
  std::string to_json() const;

  /// Exports a full relational JSON payload including sorted `shards`,
  /// `shard_leaf_hashes`, and optional O(log S) `merkle_proofs` suitable for
  /// direct ingestion into DuckDB SQL (`streamledger.lineage_sql`).
  std::string to_detailed_json(bool include_proofs = true) const;
};

class MerkleLineage {
 public:
  static std::string compute_shard_leaf_hash(const ShardManifest& shard);
  static std::string compute_merkle_root(const std::vector<std::string>& leaf_hashes);
  static MerkleProof generate_proof(const std::vector<std::string>& leaf_hashes,
                                    size_t leaf_index);
  static bool verify_proof(const MerkleProof& proof,
                           const std::string& expected_root);

  /// Builds a fully linked cryptographic LineageGraph from manifests + DAG + checkpoint.
  static LineageGraph build_graph(const std::string& job_id,
                                  const std::string& dispatcher_id,
                                  const std::string& dataset_id,
                                  std::vector<ShardManifest> shards,
                                  const std::string& dag_logical_hash,
                                  const std::string& dag_physical_hash,
                                  const std::string& checkpoint_id,
                                  const std::string& checkpoint_payload_hash,
                                  uint64_t checkpoint_batches_consumed);

  /// Recomputes every cryptographic link end-to-end and returns false if ANY
  /// shard metadata, DAG hash, checkpoint metadata, or root hash was tampered.
  static bool verify_graph(const LineageGraph& graph,
                           std::string* out_error = nullptr);
};

// ============================================================================
// Wire Event Types for Out-of-Process UDS Collector
// ============================================================================

enum class LineageEventKind : uint8_t {
  kIteratorInitShard = 1,  // Registered once per (job_id, shard_id, dag_hash)
  kCheckpointEmit = 2,     // Recorded at checkpoint boundary
};

struct LineageWireEvent {
  LineageEventKind kind{LineageEventKind::kIteratorInitShard};
  std::string job_id;
  std::string dispatcher_id;
  std::string dataset_id;
  std::string shard_id;
  uint64_t num_records{0};
  uint32_t content_crc32{0};
  std::string dag_logical_hash;
  std::string dag_physical_hash;
  std::string checkpoint_id;
  std::string checkpoint_payload_hash;
  uint64_t timestamp_ns{0};
};

/// Out-of-process / background Unix Domain Socket (AF_UNIX) lineage collector.
///
/// Receives length-prefixed batched frames over a Unix domain socket,
/// deduplicates by (job_id, shard_id, dag_logical_hash), and materializes
/// verified Merkle-rooted LineageGraph records per job.
class LineageCollectorServer {
 public:
  explicit LineageCollectorServer(std::string socket_path);
  ~LineageCollectorServer() noexcept;

  LineageCollectorServer(const LineageCollectorServer&) = delete;
  LineageCollectorServer& operator=(const LineageCollectorServer&) = delete;

  /// Binds and listens on the Unix domain socket and starts the accept/read loop.
  void start();
  void stop() noexcept;

  const std::string& socket_path() const noexcept { return socket_path_; }

  uint64_t received_frames() const noexcept {
    return received_frames_.load(std::memory_order_acquire);
  }
  uint64_t unique_shard_registrations() const;
  uint64_t total_checkpoint_events() const;

  /// Builds the Merkle-rooted LineageGraph for the given `job_id`.
  std::optional<LineageGraph> build_job_lineage(const std::string& job_id) const;

 private:
  struct JobRecord {
    std::string job_id;
    std::string dispatcher_id;
    std::string dataset_id;
    std::string dag_logical_hash;
    std::string dag_physical_hash;
    std::unordered_map<std::string, ShardManifest> shards;
    std::unordered_set<std::string> shard_dag_edges;
    std::string checkpoint_id;
    std::string checkpoint_payload_hash;
    uint64_t checkpoint_batches_consumed{0};
  };

  void serve_loop();
  void ingest_event(const LineageWireEvent& ev);

  std::string socket_path_;
  int listen_fd_{-1};
  std::atomic<bool> running_{false};
  std::atomic<uint64_t> received_frames_{0};
  std::thread server_thread_;

  mutable std::mutex state_mutex_;
  std::unordered_map<std::string, JobRecord> jobs_;
  uint64_t total_checkpoints_{0};
};

/// Non-blocking lineage client with iterator-init deduplication and SPSC ring.
///
/// Key architectural invariant (~1,000x RPC dedup):
///   Shards are registered ONCE per (job_id, shard_id, dag_hash) at iterator
///   initialization using propagated `(job_id, dispatcher_id)` context.
///   Subsequent per-batch worker reads hit an O(1) local dedup check and emit
///   ZERO RPCs. Queued registrations drain asynchronously over a Unix domain
///   socket via a dedicated flusher thread (zero hot-path blocking!).
class LineageClient {
 public:
  struct Stats {
    uint64_t total_worker_reads{0};
    uint64_t emitted_rpc_events{0};
    uint64_t deduplicated_reads{0};
    uint64_t dropped_ring_full{0};
    uint64_t flushed_events{0};
    uint64_t failed_send_events{0};
    double dedup_ratio{1.0};
  };

  LineageClient(std::string socket_path,
                std::string job_id,
                std::string dispatcher_id,
                size_t ring_capacity = 4096);
  ~LineageClient() noexcept;

  LineageClient(const LineageClient&) = delete;
  LineageClient& operator=(const LineageClient&) = delete;

  /// Registers the shard manifest once at iterator construction.
  /// Returns the number of new RPC events enqueued (0 if already registered).
  size_t register_iterator_init(const std::string& dataset_id,
                                const std::vector<ShardManifest>& shards,
                                const std::string& dag_logical_hash,
                                const std::string& dag_physical_hash);

  /// Records a worker batch read on the data-loading hot path.
  /// If already registered at iterator init, executes in O(1) with ZERO RPCs!
  void record_worker_batch_read(const std::string& shard_id,
                                const std::string& dag_logical_hash);

  /// Records a checkpoint lineage edge (TransformDAG -> Checkpoint) non-blockingly.
  bool record_checkpoint(const std::string& dataset_id,
                         const std::string& dag_logical_hash,
                         const std::string& dag_physical_hash,
                         const std::string& checkpoint_id,
                         const std::string& checkpoint_payload_hash,
                         uint64_t batches_consumed);

  /// Flushes all currently queued ring events to the UDS collector.
  void flush();
  void shutdown() noexcept;

  Stats stats() const noexcept;

 private:
  void flusher_loop();
  bool send_batch_over_uds(const std::vector<LineageWireEvent>& batch);

  uint64_t client_instance_id_{0};
  std::string socket_path_;
  std::string job_id_;
  std::string dispatcher_id_;

  SpscRingBuffer<LineageWireEvent> ring_;
  mutable std::shared_mutex dedup_mutex_;
  // Transparent-lookup nested map: shard_id -> set<dag_logical_hash> (zero alloc on hot read).
  std::map<std::string, std::set<std::string, std::less<>>, std::less<>> registered_shards_;

  std::atomic<uint64_t> total_worker_reads_{0};
  std::atomic<uint64_t> emitted_rpc_events_{0};
  std::atomic<uint64_t> deduplicated_reads_{0};
  std::atomic<uint64_t> dropped_ring_full_{0};
  std::atomic<uint64_t> flushed_events_{0};
  std::atomic<uint64_t> failed_send_events_{0};
  std::atomic<bool> stop_{false};

  std::thread flusher_thread_;
};

// ============================================================================
// 3-Phase Vectorized Batch Combiner (10M+ Worker Lineage Events)
// ============================================================================

/// Compact 32-byte raw lineage telemetry record produced by distributed workers.
struct RawLineageEvent {
  uint64_t job_id{0};
  uint32_t shard_id{0};
  uint32_t dag_hash_id{0};
  uint32_t worker_id{0};
  uint32_t num_rows{0};
  uint64_t timestamp_ns{0};
};
static_assert(sizeof(RawLineageEvent) == 32, "RawLineageEvent must be 32 bytes");

/// Deduplicated lineage edge produced by both naive and 3-phase combiners.
struct CombinedLineageEdge {
  uint64_t job_id{0};
  uint32_t shard_id{0};
  uint32_t dag_hash_id{0};
  uint64_t read_count{0};
  uint64_t total_rows{0};
  uint64_t min_timestamp_ns{0};
  uint64_t max_timestamp_ns{0};

  bool operator==(const CombinedLineageEdge& o) const noexcept {
    return job_id == o.job_id && shard_id == o.shard_id &&
           dag_hash_id == o.dag_hash_id && read_count == o.read_count &&
           total_rows == o.total_rows && min_timestamp_ns == o.min_timestamp_ns &&
           max_timestamp_ns == o.max_timestamp_ns;
  }
};

struct CombinerProfile {
  uint64_t input_events{0};
  uint64_t post_phase1_entries{0};
  uint64_t output_unique_edges{0};
  uint64_t phase1_prededup_ns{0};
  uint64_t phase2_partition_ns{0};
  uint64_t phase3_reduce_ns{0};
  uint64_t total_ns{0};
  double dedup_ratio{1.0};
};

class LineageBatchCombiner {
 public:
  /// Generates deterministic synthetic distributed worker events with controllable
  /// multiplicity (e.g., 10M raw events collapsing to ~10K unique edges -> 1000x).
  static std::vector<RawLineageEvent> generate_synthetic_events(
      size_t num_events,
      uint32_t num_jobs,
      uint32_t shards_per_job,
      uint32_t dags_per_job,
      uint64_t seed = 42);

  /// Naive unpartitioned global sort + scan baseline.
  static std::vector<CombinedLineageEdge> combine_naive(
      const std::vector<RawLineageEvent>& events,
      CombinerProfile* out_profile = nullptr);

  /// Profiled 3-phase hash-partitioned pre-dedup combiner:
  ///   Phase 1: Parallel thread-local flat open-addressed pre-deduplication.
  ///   Phase 2: Cache-friendly hash partitioning of pre-deduped partial aggregates.
  ///   Phase 3: Parallel partition-local final reduction + deterministic merge sort.
  static std::vector<CombinedLineageEdge> combine_three_phase(
      const std::vector<RawLineageEvent>& events,
      size_t num_threads = 8,
      size_t num_partitions = 64,
      CombinerProfile* out_profile = nullptr);
};

}  // namespace streamledger

#endif  // STREAMLEDGER_LINEAGE_CLIENT_HPP
