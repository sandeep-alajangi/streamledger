#include "streamledger/lineage_client.hpp"

#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "streamledger/sha256.hpp"

namespace streamledger {

namespace {

uint64_t now_steady_ns() noexcept {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

std::string u32_hex(uint32_t v) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%08x", v);
  return std::string(buf);
}

std::string hash_pair(const std::string& left, const std::string& right) {
  Sha256 h;
  h.update("NODE:");
  h.update(left);
  h.update(":");
  h.update(right);
  return Sha256::to_hex(h.finalize());
}

// Compact binary wire framing for UDS transport.
void push_u8(std::vector<uint8_t>& b, uint8_t v) { b.push_back(v); }
void push_u32(std::vector<uint8_t>& b, uint32_t v) {
  for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFU));
}
void push_u64(std::vector<uint8_t>& b, uint64_t v) {
  for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFU));
}
void push_str(std::vector<uint8_t>& b, const std::string& s) {
  push_u32(b, static_cast<uint32_t>(s.size()));
  b.insert(b.end(), s.begin(), s.end());
}

bool read_u8(const uint8_t* p, size_t len, size_t& pos, uint8_t& out) {
  if (pos + 1 > len) return false;
  out = p[pos++];
  return true;
}
bool read_u32(const uint8_t* p, size_t len, size_t& pos, uint32_t& out) {
  if (pos + 4 > len) return false;
  out = static_cast<uint32_t>(p[pos]) |
        (static_cast<uint32_t>(p[pos + 1]) << 8U) |
        (static_cast<uint32_t>(p[pos + 2]) << 16U) |
        (static_cast<uint32_t>(p[pos + 3]) << 24U);
  pos += 4;
  return true;
}
bool read_u64(const uint8_t* p, size_t len, size_t& pos, uint64_t& out) {
  if (pos + 8 > len) return false;
  out = 0;
  for (int i = 0; i < 8; ++i) {
    out |= static_cast<uint64_t>(p[pos + i]) << (i * 8);
  }
  pos += 8;
  return true;
}
bool read_str(const uint8_t* p, size_t len, size_t& pos, std::string& out) {
  uint32_t slen = 0;
  if (!read_u32(p, len, pos, slen) || pos + slen > len) return false;
  out.assign(reinterpret_cast<const char*>(p + pos), slen);
  pos += slen;
  return true;
}

std::vector<uint8_t> encode_event_batch(const std::vector<LineageWireEvent>& events) {
  std::vector<uint8_t> payload;
  payload.reserve(events.size() * 192);
  push_u32(payload, static_cast<uint32_t>(events.size()));
  for (const auto& ev : events) {
    push_u8(payload, static_cast<uint8_t>(ev.kind));
    push_str(payload, ev.job_id);
    push_str(payload, ev.dispatcher_id);
    push_str(payload, ev.dataset_id);
    push_str(payload, ev.shard_id);
    push_u64(payload, ev.num_records);
    push_u32(payload, ev.content_crc32);
    push_str(payload, ev.dag_logical_hash);
    push_str(payload, ev.dag_physical_hash);
    push_str(payload, ev.checkpoint_id);
    push_str(payload, ev.checkpoint_payload_hash);
    push_u64(payload, ev.timestamp_ns);
  }

  std::vector<uint8_t> frame;
  frame.reserve(4 + payload.size());
  push_u32(frame, static_cast<uint32_t>(payload.size()));
  frame.insert(frame.end(), payload.begin(), payload.end());
  return frame;
}

bool decode_event_batch(const uint8_t* data,
                        size_t len,
                        std::vector<LineageWireEvent>& out) {
  size_t pos = 0;
  uint32_t count = 0;
  if (!read_u32(data, len, pos, count)) return false;
  out.clear();
  out.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    LineageWireEvent ev;
    uint8_t kind_raw = 0;
    if (!read_u8(data, len, pos, kind_raw)) return false;
    ev.kind = static_cast<LineageEventKind>(kind_raw);
    if (!read_str(data, len, pos, ev.job_id) ||
        !read_str(data, len, pos, ev.dispatcher_id) ||
        !read_str(data, len, pos, ev.dataset_id) ||
        !read_str(data, len, pos, ev.shard_id) ||
        !read_u64(data, len, pos, ev.num_records) ||
        !read_u32(data, len, pos, ev.content_crc32) ||
        !read_str(data, len, pos, ev.dag_logical_hash) ||
        !read_str(data, len, pos, ev.dag_physical_hash) ||
        !read_str(data, len, pos, ev.checkpoint_id) ||
        !read_str(data, len, pos, ev.checkpoint_payload_hash) ||
        !read_u64(data, len, pos, ev.timestamp_ns)) {
      return false;
    }
    out.push_back(std::move(ev));
  }
  return true;
}

bool write_all_fd(int fd, const uint8_t* data, size_t len) {
  size_t written = 0;
  while (written < len) {
    const ssize_t n = ::send(fd, data + written, len - written, 0);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    written += static_cast<size_t>(n);
  }
  return true;
}

bool read_exact_fd(int fd, uint8_t* data, size_t len) {
  size_t got = 0;
  while (got < len) {
    const ssize_t n = ::recv(fd, data + got, len - got, 0);
    if (n == 0) return false;
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    got += static_cast<size_t>(n);
  }
  return true;
}

}  // namespace

// ============================================================================
// MerkleLineage & LineageGraph
// ============================================================================

std::string LineageGraph::to_json() const {
  std::ostringstream oss;
  oss << "{\n"
      << "  \"job_id\": \"" << job_id << "\",\n"
      << "  \"dispatcher_id\": \"" << dispatcher_id << "\",\n"
      << "  \"dataset_id\": \"" << dataset_id << "\",\n"
      << "  \"num_shards\": " << shards.size() << ",\n"
      << "  \"dataset_merkle_root\": \"" << dataset_merkle_root << "\",\n"
      << "  \"dag_logical_hash\": \"" << dag_logical_hash << "\",\n"
      << "  \"dag_physical_hash\": \"" << dag_physical_hash << "\",\n"
      << "  \"dag_node_hash\": \"" << dag_node_hash << "\",\n"
      << "  \"checkpoint_id\": \"" << checkpoint_id << "\",\n"
      << "  \"checkpoint_payload_hash\": \"" << checkpoint_payload_hash << "\",\n"
      << "  \"checkpoint_batches_consumed\": " << checkpoint_batches_consumed << ",\n"
      << "  \"graph_root_hash\": \"" << graph_root_hash << "\"\n"
      << "}";
  return oss.str();
}

std::string MerkleLineage::compute_shard_leaf_hash(const ShardManifest& shard) {
  Sha256 h;
  h.update("SHARD:");
  h.update(shard.shard_id);
  h.update(":");
  h.update(u32_hex(shard.content_crc32));
  h.update(":");
  h.update(std::to_string(shard.num_records));
  return Sha256::to_hex(h.finalize());
}

std::string MerkleLineage::compute_merkle_root(
    const std::vector<std::string>& leaf_hashes) {
  if (leaf_hashes.empty()) {
    return Sha256::hash_hex("EMPTY_DATASET");
  }
  std::vector<std::string> level = leaf_hashes;
  while (level.size() > 1) {
    std::vector<std::string> next;
    next.reserve((level.size() + 1) / 2);
    for (size_t i = 0; i < level.size(); i += 2) {
      const std::string& left = level[i];
      const std::string& right = (i + 1 < level.size()) ? level[i + 1] : level[i];
      next.push_back(hash_pair(left, right));
    }
    level = std::move(next);
  }
  return level[0];
}

MerkleProof MerkleLineage::generate_proof(
    const std::vector<std::string>& leaf_hashes, size_t leaf_index) {
  if (leaf_index >= leaf_hashes.size()) {
    throw std::out_of_range("Merkle proof leaf_index out of range");
  }
  MerkleProof proof;
  proof.leaf_index = leaf_index;
  proof.leaf_hash = leaf_hashes[leaf_index];

  std::vector<std::string> level = leaf_hashes;
  size_t idx = leaf_index;
  while (level.size() > 1) {
    const bool is_right = (idx % 2 == 1);
    const size_t sib_idx = is_right ? (idx - 1) : std::min(idx + 1, level.size() - 1);
    proof.steps.push_back(MerkleProofStep{level[sib_idx], is_right});

    std::vector<std::string> next;
    next.reserve((level.size() + 1) / 2);
    for (size_t i = 0; i < level.size(); i += 2) {
      const std::string& left = level[i];
      const std::string& right = (i + 1 < level.size()) ? level[i + 1] : level[i];
      next.push_back(hash_pair(left, right));
    }
    level = std::move(next);
    idx /= 2;
  }
  return proof;
}

bool MerkleLineage::verify_proof(const MerkleProof& proof,
                                 const std::string& expected_root) {
  std::string current = proof.leaf_hash;
  for (const auto& step : proof.steps) {
    if (step.sibling_is_left) {
      current = hash_pair(step.sibling_hash, current);
    } else {
      current = hash_pair(current, step.sibling_hash);
    }
  }
  return current == expected_root;
}

LineageGraph MerkleLineage::build_graph(
    const std::string& job_id,
    const std::string& dispatcher_id,
    const std::string& dataset_id,
    std::vector<ShardManifest> shards,
    const std::string& dag_logical_hash,
    const std::string& dag_physical_hash,
    const std::string& checkpoint_id,
    const std::string& checkpoint_payload_hash,
    uint64_t checkpoint_batches_consumed) {
  std::sort(shards.begin(), shards.end(),
            [](const ShardManifest& a, const ShardManifest& b) {
              return a.shard_id < b.shard_id;
            });

  LineageGraph g;
  g.job_id = job_id;
  g.dispatcher_id = dispatcher_id;
  g.dataset_id = dataset_id;
  g.shards = std::move(shards);
  g.shard_leaf_hashes.reserve(g.shards.size());
  for (const auto& s : g.shards) {
    g.shard_leaf_hashes.push_back(compute_shard_leaf_hash(s));
  }
  g.dataset_merkle_root = compute_merkle_root(g.shard_leaf_hashes);
  g.dag_logical_hash = dag_logical_hash;
  g.dag_physical_hash = dag_physical_hash;

  {
    Sha256 h;
    h.update("DAG:");
    h.update(g.dataset_id);
    h.update(":");
    h.update(g.dataset_merkle_root);
    h.update(":");
    h.update(g.dag_logical_hash);
    h.update(":");
    h.update(g.dag_physical_hash);
    g.dag_node_hash = Sha256::to_hex(h.finalize());
  }

  g.checkpoint_id = checkpoint_id;
  g.checkpoint_payload_hash = checkpoint_payload_hash;
  g.checkpoint_batches_consumed = checkpoint_batches_consumed;

  {
    Sha256 h;
    h.update("CKPT:");
    h.update(g.dag_node_hash);
    h.update(":");
    h.update(g.job_id);
    h.update(":");
    h.update(g.dispatcher_id);
    h.update(":");
    h.update(g.checkpoint_id);
    h.update(":");
    h.update(g.checkpoint_payload_hash);
    h.update(":");
    h.update(std::to_string(g.checkpoint_batches_consumed));
    g.graph_root_hash = Sha256::to_hex(h.finalize());
  }

  return g;
}

bool MerkleLineage::verify_graph(const LineageGraph& graph,
                                 std::string* out_error) {
  if (graph.shards.size() != graph.shard_leaf_hashes.size()) {
    if (out_error) *out_error = "Shard count mismatch vs shard_leaf_hashes";
    return false;
  }

  std::vector<std::string> recomputed_leaves;
  recomputed_leaves.reserve(graph.shards.size());
  for (size_t i = 0; i < graph.shards.size(); ++i) {
    const std::string leaf = compute_shard_leaf_hash(graph.shards[i]);
    if (leaf != graph.shard_leaf_hashes[i]) {
      if (out_error) {
        *out_error = "Shard leaf tamper detected at index " + std::to_string(i) +
                     " (" + graph.shards[i].shard_id + ")";
      }
      return false;
    }
    recomputed_leaves.push_back(leaf);
  }

  const std::string expected_ds_root = compute_merkle_root(recomputed_leaves);
  if (expected_ds_root != graph.dataset_merkle_root) {
    if (out_error) *out_error = "Dataset Merkle root mismatch";
    return false;
  }

  std::string expected_dag_node;
  {
    Sha256 h;
    h.update("DAG:");
    h.update(graph.dataset_id);
    h.update(":");
    h.update(expected_ds_root);
    h.update(":");
    h.update(graph.dag_logical_hash);
    h.update(":");
    h.update(graph.dag_physical_hash);
    expected_dag_node = Sha256::to_hex(h.finalize());
  }
  if (expected_dag_node != graph.dag_node_hash) {
    if (out_error) *out_error = "TransformDAG node hash tamper detected";
    return false;
  }

  std::string expected_root;
  {
    Sha256 h;
    h.update("CKPT:");
    h.update(expected_dag_node);
    h.update(":");
    h.update(graph.job_id);
    h.update(":");
    h.update(graph.dispatcher_id);
    h.update(":");
    h.update(graph.checkpoint_id);
    h.update(":");
    h.update(graph.checkpoint_payload_hash);
    h.update(":");
    h.update(std::to_string(graph.checkpoint_batches_consumed));
    expected_root = Sha256::to_hex(h.finalize());
  }
  if (expected_root != graph.graph_root_hash) {
    if (out_error) *out_error = "Checkpoint / Lineage root tamper detected";
    return false;
  }

  return true;
}

// ============================================================================
// LineageCollectorServer (Unix Domain Socket Daemon)
// ============================================================================

LineageCollectorServer::LineageCollectorServer(std::string socket_path)
    : socket_path_(std::move(socket_path)) {}

LineageCollectorServer::~LineageCollectorServer() noexcept {
  stop();
}

void LineageCollectorServer::start() {
  if (running_.load(std::memory_order_acquire)) {
    return;
  }
  if (socket_path_.size() >= sizeof(sockaddr_un::sun_path)) {
    throw std::invalid_argument("Unix domain socket path exceeds sun_path limit: " +
                                socket_path_);
  }

  ::unlink(socket_path_.c_str());

  listen_fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (listen_fd_ < 0) {
    throw std::runtime_error(std::string("socket(AF_UNIX) failed: ") +
                             std::strerror(errno));
  }

  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, socket_path_.c_str(), sizeof(addr.sun_path) - 1);

  if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    const int err = errno;
    ::close(listen_fd_);
    listen_fd_ = -1;
    throw std::runtime_error("bind(" + socket_path_ + ") failed: " +
                             std::strerror(err));
  }

  if (::listen(listen_fd_, 32) != 0) {
    const int err = errno;
    ::close(listen_fd_);
    listen_fd_ = -1;
    throw std::runtime_error(std::string("listen failed: ") +
                             std::strerror(err));
  }

  running_.store(true, std::memory_order_release);
  server_thread_ = std::thread(&LineageCollectorServer::serve_loop, this);
}

void LineageCollectorServer::stop() noexcept {
  const bool was_running = running_.exchange(false, std::memory_order_acq_rel);
  if (was_running && server_thread_.joinable()) {
    server_thread_.join();
  }
  if (listen_fd_ >= 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
  if (!socket_path_.empty()) {
    ::unlink(socket_path_.c_str());
  }
}

void LineageCollectorServer::serve_loop() {
  while (running_.load(std::memory_order_acquire)) {
    pollfd pfd{};
    pfd.fd = listen_fd_;
    pfd.events = POLLIN;
    const int rc = ::poll(&pfd, 1, 20 /*ms*/);
    if (rc <= 0) {
      continue;
    }
    if ((pfd.revents & POLLIN) != 0) {
      const int client_fd = ::accept(listen_fd_, nullptr, nullptr);
      if (client_fd >= 0) {
        handle_client_fd(client_fd);
        ::close(client_fd);
      }
    }
  }
}

void LineageCollectorServer::handle_client_fd(int client_fd) {
  std::vector<uint8_t> payload;
  std::vector<LineageWireEvent> batch;
  for (;;) {
    uint8_t len_buf[4];
    if (!read_exact_fd(client_fd, len_buf, 4)) {
      return;
    }
    size_t pos = 0;
    uint32_t payload_len = 0;
    read_u32(len_buf, 4, pos, payload_len);
    if (payload_len == 0 || payload_len > 64U * 1024U * 1024U) {
      return;
    }
    payload.resize(payload_len);
    if (!read_exact_fd(client_fd, payload.data(), payload_len)) {
      return;
    }
    if (decode_event_batch(payload.data(), payload.size(), batch)) {
      for (const auto& ev : batch) {
        ingest_event(ev);
      }
      received_frames_.fetch_add(1, std::memory_order_release);
      const uint8_t ack = 0xAC;
      (void)::send(client_fd, &ack, 1, 0);
    }
  }
}

void LineageCollectorServer::ingest_event(const LineageWireEvent& ev) {
  std::lock_guard<std::mutex> lk(state_mutex_);
  auto& rec = jobs_[ev.job_id];
  if (rec.job_id.empty()) {
    rec.job_id = ev.job_id;
    rec.dispatcher_id = ev.dispatcher_id;
    rec.dataset_id = ev.dataset_id;
    rec.dag_logical_hash = ev.dag_logical_hash;
    rec.dag_physical_hash = ev.dag_physical_hash;
  }
  if (ev.kind == LineageEventKind::kIteratorInitShard) {
    rec.shards[ev.shard_id] =
        ShardManifest{ev.shard_id, ev.num_records, ev.content_crc32};
  } else if (ev.kind == LineageEventKind::kCheckpointEmit) {
    rec.checkpoint_id = ev.checkpoint_id;
    rec.checkpoint_payload_hash = ev.checkpoint_payload_hash;
    rec.checkpoint_batches_consumed = ev.num_records;
    ++total_checkpoints_;
  }
}

uint64_t LineageCollectorServer::unique_shard_registrations() const {
  std::lock_guard<std::mutex> lk(state_mutex_);
  uint64_t total = 0;
  for (const auto& [_, rec] : jobs_) {
    total += rec.shards.size();
  }
  return total;
}

uint64_t LineageCollectorServer::total_checkpoint_events() const {
  std::lock_guard<std::mutex> lk(state_mutex_);
  return total_checkpoints_;
}

std::optional<LineageGraph> LineageCollectorServer::build_job_lineage(
    const std::string& job_id) const {
  std::lock_guard<std::mutex> lk(state_mutex_);
  auto it = jobs_.find(job_id);
  if (it == jobs_.end()) {
    return std::nullopt;
  }
  const auto& rec = it->second;
  std::vector<ShardManifest> shards;
  shards.reserve(rec.shards.size());
  for (const auto& [_, manifest] : rec.shards) {
    shards.push_back(manifest);
  }
  return MerkleLineage::build_graph(
      rec.job_id, rec.dispatcher_id, rec.dataset_id, std::move(shards),
      rec.dag_logical_hash, rec.dag_physical_hash, rec.checkpoint_id,
      rec.checkpoint_payload_hash, rec.checkpoint_batches_consumed);
}

// ============================================================================
// LineageClient (Non-blocking SPSC Ring + Iterator-Init Dedup)
// ============================================================================

LineageClient::LineageClient(std::string socket_path,
                             std::string job_id,
                             std::string dispatcher_id,
                             size_t ring_capacity)
    : socket_path_(std::move(socket_path)),
      job_id_(std::move(job_id)),
      dispatcher_id_(std::move(dispatcher_id)),
      ring_(ring_capacity) {
  flusher_thread_ = std::thread(&LineageClient::flusher_loop, this);
}

LineageClient::~LineageClient() noexcept {
  shutdown();
}

size_t LineageClient::register_iterator_init(
    const std::string& dataset_id,
    const std::vector<ShardManifest>& shards,
    const std::string& dag_logical_hash,
    const std::string& dag_physical_hash) {
  size_t enqueued = 0;
  std::lock_guard<std::mutex> lk(dedup_mutex_);
  for (const auto& shard : shards) {
    const std::string key = job_id_ + "|" + shard.shard_id + "|" + dag_logical_hash;
    if (!registered_keys_.insert(key).second) {
      continue;  // Already registered once for this job + shard + DAG!
    }
    LineageWireEvent ev;
    ev.kind = LineageEventKind::kIteratorInitShard;
    ev.job_id = job_id_;
    ev.dispatcher_id = dispatcher_id_;
    ev.dataset_id = dataset_id;
    ev.shard_id = shard.shard_id;
    ev.num_records = shard.num_records;
    ev.content_crc32 = shard.content_crc32;
    ev.dag_logical_hash = dag_logical_hash;
    ev.dag_physical_hash = dag_physical_hash;
    ev.timestamp_ns = now_steady_ns();

    if (ring_.try_push(std::move(ev))) {
      emitted_rpc_events_.fetch_add(1, std::memory_order_release);
      ++enqueued;
    } else {
      dropped_ring_full_.fetch_add(1, std::memory_order_relaxed);
    }
  }
  return enqueued;
}

void LineageClient::record_worker_batch_read(const std::string& shard_id,
                                             const std::string& dag_logical_hash) {
  total_worker_reads_.fetch_add(1, std::memory_order_relaxed);
  const std::string key = job_id_ + "|" + shard_id + "|" + dag_logical_hash;
  std::lock_guard<std::mutex> lk(dedup_mutex_);
  if (registered_keys_.find(key) != registered_keys_.end()) {
    // Already registered at iterator initialization -> ZERO hot-path RPCs!
    deduplicated_reads_.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  // Fallback if caller skipped iterator_init registration: register lazily once.
  registered_keys_.insert(key);
  LineageWireEvent ev;
  ev.kind = LineageEventKind::kIteratorInitShard;
  ev.job_id = job_id_;
  ev.dispatcher_id = dispatcher_id_;
  ev.shard_id = shard_id;
  ev.dag_logical_hash = dag_logical_hash;
  ev.timestamp_ns = now_steady_ns();
  if (ring_.try_push(std::move(ev))) {
    emitted_rpc_events_.fetch_add(1, std::memory_order_release);
  } else {
    dropped_ring_full_.fetch_add(1, std::memory_order_relaxed);
  }
}

bool LineageClient::record_checkpoint(const std::string& dataset_id,
                                      const std::string& dag_logical_hash,
                                      const std::string& dag_physical_hash,
                                      const std::string& checkpoint_id,
                                      const std::string& checkpoint_payload_hash,
                                      uint64_t batches_consumed) {
  LineageWireEvent ev;
  ev.kind = LineageEventKind::kCheckpointEmit;
  ev.job_id = job_id_;
  ev.dispatcher_id = dispatcher_id_;
  ev.dataset_id = dataset_id;
  ev.num_records = batches_consumed;
  ev.dag_logical_hash = dag_logical_hash;
  ev.dag_physical_hash = dag_physical_hash;
  ev.checkpoint_id = checkpoint_id;
  ev.checkpoint_payload_hash = checkpoint_payload_hash;
  ev.timestamp_ns = now_steady_ns();

  std::lock_guard<std::mutex> lk(dedup_mutex_);
  if (ring_.try_push(std::move(ev))) {
    emitted_rpc_events_.fetch_add(1, std::memory_order_release);
    return true;
  }
  dropped_ring_full_.fetch_add(1, std::memory_order_relaxed);
  return false;
}

void LineageClient::flush() {
  const uint64_t target = emitted_rpc_events_.load(std::memory_order_acquire);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (flushed_events_.load(std::memory_order_acquire) < target &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
}

void LineageClient::shutdown() noexcept {
  if (!stop_.exchange(true, std::memory_order_acq_rel)) {
    if (flusher_thread_.joinable()) {
      flusher_thread_.join();
    }
  }
}

LineageClient::Stats LineageClient::stats() const noexcept {
  Stats s;
  s.total_worker_reads = total_worker_reads_.load(std::memory_order_relaxed);
  s.emitted_rpc_events = emitted_rpc_events_.load(std::memory_order_acquire);
  s.deduplicated_reads = deduplicated_reads_.load(std::memory_order_relaxed);
  s.dropped_ring_full = dropped_ring_full_.load(std::memory_order_relaxed);
  s.dedup_ratio = s.emitted_rpc_events > 0
                      ? static_cast<double>(s.total_worker_reads) /
                            static_cast<double>(s.emitted_rpc_events)
                      : 1.0;
  return s;
}

void LineageClient::flusher_loop() {
  std::vector<LineageWireEvent> batch;
  batch.reserve(256);

  for (;;) {
    batch.clear();
    LineageWireEvent ev;
    while (batch.size() < 256 && ring_.try_pop(ev)) {
      batch.push_back(std::move(ev));
    }

    if (!batch.empty()) {
      send_batch_over_uds(batch);
      flushed_events_.fetch_add(batch.size(), std::memory_order_release);
      continue;
    }

    if (stop_.load(std::memory_order_acquire)) {
      // Drain any stragglers pushed right before stop.
      while (ring_.try_pop(ev)) {
        batch.push_back(std::move(ev));
      }
      if (!batch.empty()) {
        send_batch_over_uds(batch);
        flushed_events_.fetch_add(batch.size(), std::memory_order_release);
      }
      return;
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
}

void LineageClient::send_batch_over_uds(
    const std::vector<LineageWireEvent>& batch) {
  if (socket_path_.empty() || socket_path_.size() >= sizeof(sockaddr_un::sun_path)) {
    return;
  }
  const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) {
    return;
  }
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, socket_path_.c_str(), sizeof(addr.sun_path) - 1);

  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
    timeval tv{};
    tv.tv_sec = 0;
    tv.tv_usec = 500000;
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    const auto frame = encode_event_batch(batch);
    if (write_all_fd(fd, frame.data(), frame.size())) {
      uint8_t ack = 0;
      (void)::recv(fd, &ack, 1, 0);
    }
  }
  ::close(fd);
}

}  // namespace streamledger
