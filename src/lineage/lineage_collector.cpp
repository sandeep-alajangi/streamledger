#include "streamledger/lineage_client.hpp"

#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "streamledger/sha256.hpp"

namespace streamledger {

namespace {

constexpr size_t kMaxFrameBytes = 64U * 1024U * 1024U;
constexpr size_t kMinWireEventBytes = 1 + 4 * 8 + 8 + 4 + 8;  // 53 bytes minimum per wire event

std::atomic<uint64_t> g_next_client_id{1};

uint64_t now_steady_ns() noexcept {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

void suppress_sigpipe(int fd) noexcept {
#ifdef SO_NOSIGPIPE
  int one = 1;
  (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#else
  (void)fd;
#endif
}

int send_flags_nosigpipe() noexcept {
#ifdef MSG_NOSIGNAL
  return MSG_NOSIGNAL;
#else
  return 0;
#endif
}

bool set_nonblocking(int fd) noexcept {
  const int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags < 0) return false;
  return ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

std::string json_escape(std::string_view s) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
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
        if (c < 0x20U) {
          out += "\\u00";
          out.push_back(kHex[(c >> 4U) & 0x0FU]);
          out.push_back(kHex[c & 0x0FU]);
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

std::string u32_hex(uint32_t v) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%08x", v);
  return std::string(buf);
}

/// Length-prefixed SHA-256 field update (eliminates delimiter collision ambiguity).
void update_lp(Sha256& h, std::string_view field) noexcept {
  const uint32_t len = static_cast<uint32_t>(field.size());
  uint8_t le[4] = {
      static_cast<uint8_t>(len & 0xFFU),
      static_cast<uint8_t>((len >> 8U) & 0xFFU),
      static_cast<uint8_t>((len >> 16U) & 0xFFU),
      static_cast<uint8_t>((len >> 24U) & 0xFFU),
  };
  h.update(le, sizeof(le));
  h.update(field);
}

std::string hash_pair(const std::string& left, const std::string& right) {
  Sha256 h;
  h.update("NODE");
  update_lp(h, left);
  update_lp(h, right);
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
  if (pos >= len) return false;
  out = p[pos++];
  return true;
}
bool read_u32(const uint8_t* p, size_t len, size_t& pos, uint32_t& out) {
  if (pos > len || len - pos < 4) return false;
  out = static_cast<uint32_t>(p[pos]) |
        (static_cast<uint32_t>(p[pos + 1]) << 8U) |
        (static_cast<uint32_t>(p[pos + 2]) << 16U) |
        (static_cast<uint32_t>(p[pos + 3]) << 24U);
  pos += 4;
  return true;
}
bool read_u64(const uint8_t* p, size_t len, size_t& pos, uint64_t& out) {
  if (pos > len || len - pos < 8) return false;
  out = 0;
  for (int i = 0; i < 8; ++i) {
    out |= static_cast<uint64_t>(p[pos + i]) << (i * 8);
  }
  pos += 8;
  return true;
}
bool read_str(const uint8_t* p, size_t len, size_t& pos, std::string& out) {
  uint32_t slen = 0;
  if (!read_u32(p, len, pos, slen) || slen > len - pos) return false;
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
  // Bound reserve by remaining byte count to prevent OOM DoS on malformed frames.
  if (count > (len - pos) / kMinWireEventBytes) return false;
  out.clear();
  out.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    LineageWireEvent ev;
    uint8_t kind_raw = 0;
    if (!read_u8(data, len, pos, kind_raw)) return false;
    if (kind_raw != static_cast<uint8_t>(LineageEventKind::kIteratorInitShard) &&
        kind_raw != static_cast<uint8_t>(LineageEventKind::kCheckpointEmit)) {
      return false;
    }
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
  return pos == len;  // Reject trailing unexpected bytes.
}

bool write_all_fd(int fd, const uint8_t* data, size_t len) {
  size_t written = 0;
  const int flags = send_flags_nosigpipe();
  while (written < len) {
    const ssize_t n = ::send(fd, data + written, len - written, flags);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    written += static_cast<size_t>(n);
  }
  return true;
}

struct HotPathMruCache {
  uint64_t client_id{0};
  std::string shard_id;
  std::string dag_hash;
};

}  // namespace

// ============================================================================
// MerkleLineage & LineageGraph
// ============================================================================

std::string LineageGraph::to_json() const {
  std::ostringstream oss;
  oss << "{\n"
      << "  \"job_id\": \"" << json_escape(job_id) << "\",\n"
      << "  \"dispatcher_id\": \"" << json_escape(dispatcher_id) << "\",\n"
      << "  \"dataset_id\": \"" << json_escape(dataset_id) << "\",\n"
      << "  \"num_shards\": " << shards.size() << ",\n"
      << "  \"dataset_merkle_root\": \"" << json_escape(dataset_merkle_root) << "\",\n"
      << "  \"dag_logical_hash\": \"" << json_escape(dag_logical_hash) << "\",\n"
      << "  \"dag_physical_hash\": \"" << json_escape(dag_physical_hash) << "\",\n"
      << "  \"dag_node_hash\": \"" << json_escape(dag_node_hash) << "\",\n"
      << "  \"checkpoint_id\": \"" << json_escape(checkpoint_id) << "\",\n"
      << "  \"checkpoint_payload_hash\": \"" << json_escape(checkpoint_payload_hash) << "\",\n"
      << "  \"checkpoint_batches_consumed\": " << checkpoint_batches_consumed << ",\n"
      << "  \"graph_root_hash\": \"" << json_escape(graph_root_hash) << "\"\n"
      << "}";
  return oss.str();
}

std::string LineageGraph::to_detailed_json(bool include_proofs) const {
  std::ostringstream oss;
  oss << "{\n"
      << "  \"job_id\": \"" << json_escape(job_id) << "\",\n"
      << "  \"dispatcher_id\": \"" << json_escape(dispatcher_id) << "\",\n"
      << "  \"dataset_id\": \"" << json_escape(dataset_id) << "\",\n"
      << "  \"num_shards\": " << shards.size() << ",\n"
      << "  \"dataset_merkle_root\": \"" << json_escape(dataset_merkle_root) << "\",\n"
      << "  \"dag_logical_hash\": \"" << json_escape(dag_logical_hash) << "\",\n"
      << "  \"dag_physical_hash\": \"" << json_escape(dag_physical_hash) << "\",\n"
      << "  \"dag_node_hash\": \"" << json_escape(dag_node_hash) << "\",\n"
      << "  \"checkpoint_id\": \"" << json_escape(checkpoint_id) << "\",\n"
      << "  \"checkpoint_payload_hash\": \"" << json_escape(checkpoint_payload_hash) << "\",\n"
      << "  \"checkpoint_batches_consumed\": " << checkpoint_batches_consumed << ",\n"
      << "  \"graph_root_hash\": \"" << json_escape(graph_root_hash) << "\",\n"
      << "  \"shards\": [";
  for (size_t i = 0; i < shards.size(); ++i) {
    if (i > 0) oss << ",";
    const auto& s = shards[i];
    const std::string leaf =
        (i < shard_leaf_hashes.size()) ? shard_leaf_hashes[i]
                                       : MerkleLineage::compute_shard_leaf_hash(s);
    oss << "\n    {\"shard_id\": \"" << json_escape(s.shard_id)
        << "\", \"num_records\": " << s.num_records
        << ", \"content_crc32\": " << s.content_crc32
        << ", \"leaf_hash\": \"" << json_escape(leaf) << "\"}";
  }
  oss << (shards.empty() ? "],\n" : "\n  ],\n");
  oss << "  \"merkle_proofs\": [";
  if (include_proofs && !shard_leaf_hashes.empty()) {
    for (size_t i = 0; i < shard_leaf_hashes.size(); ++i) {
      if (i > 0) oss << ",";
      const auto proof = MerkleLineage::generate_proof(shard_leaf_hashes, i);
      const std::string sid = (i < shards.size()) ? shards[i].shard_id : "";
      oss << "\n    {\"shard_id\": \"" << json_escape(sid)
          << "\", \"leaf_index\": " << proof.leaf_index
          << ", \"leaf_hash\": \"" << json_escape(proof.leaf_hash)
          << "\", \"steps\": [";
      for (size_t j = 0; j < proof.steps.size(); ++j) {
        if (j > 0) oss << ", ";
        oss << "{\"sibling_hash\": \"" << json_escape(proof.steps[j].sibling_hash)
            << "\", \"sibling_is_left\": "
            << (proof.steps[j].sibling_is_left ? "true" : "false") << "}";
      }
      oss << "]}";
    }
    oss << "\n  ]\n";
  } else {
    oss << "]\n";
  }
  oss << "}";
  return oss.str();
}

std::string MerkleLineage::compute_shard_leaf_hash(const ShardManifest& shard) {
  Sha256 h;
  h.update("SHARD");
  update_lp(h, shard.shard_id);
  update_lp(h, u32_hex(shard.content_crc32));
  update_lp(h, std::to_string(shard.num_records));
  return Sha256::to_hex(h.finalize());
}

std::string MerkleLineage::compute_merkle_root(
    const std::vector<std::string>& leaf_hashes) {
  if (leaf_hashes.empty()) {
    return Sha256::hash_hex("EMPTY_DATASET");
  }
  // Odd-leaf promotion (never duplicates the trailing leaf), preventing
  // CVE-2012-2459 second-preimage ambiguity where [A, B, C] == [A, B, C, C].
  std::vector<std::string> level = leaf_hashes;
  while (level.size() > 1) {
    std::vector<std::string> next;
    next.reserve((level.size() + 1) / 2);
    for (size_t i = 0; i < level.size(); i += 2) {
      if (i + 1 < level.size()) {
        next.push_back(hash_pair(level[i], level[i + 1]));
      } else {
        next.push_back(level[i]);  // Promote unpaired odd node cleanly.
      }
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
    if (is_right) {
      proof.steps.push_back(MerkleProofStep{level[idx - 1], /*sibling_is_left=*/true});
    } else if (idx + 1 < level.size()) {
      proof.steps.push_back(MerkleProofStep{level[idx + 1], /*sibling_is_left=*/false});
    }
    // Else: idx is the promoted odd trailing node at this level -> no sibling step.

    std::vector<std::string> next;
    next.reserve((level.size() + 1) / 2);
    for (size_t i = 0; i < level.size(); i += 2) {
      if (i + 1 < level.size()) {
        next.push_back(hash_pair(level[i], level[i + 1]));
      } else {
        next.push_back(level[i]);
      }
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
    h.update("DAG");
    update_lp(h, g.dataset_id);
    update_lp(h, std::to_string(g.shards.size()));
    update_lp(h, g.dataset_merkle_root);
    update_lp(h, g.dag_logical_hash);
    update_lp(h, g.dag_physical_hash);
    g.dag_node_hash = Sha256::to_hex(h.finalize());
  }

  g.checkpoint_id = checkpoint_id;
  g.checkpoint_payload_hash = checkpoint_payload_hash;
  g.checkpoint_batches_consumed = checkpoint_batches_consumed;

  {
    Sha256 h;
    h.update("CKPT");
    update_lp(h, g.dag_node_hash);
    update_lp(h, g.job_id);
    update_lp(h, g.dispatcher_id);
    update_lp(h, g.checkpoint_id);
    update_lp(h, g.checkpoint_payload_hash);
    update_lp(h, std::to_string(g.checkpoint_batches_consumed));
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

  // Enforce strict canonical ascending unique shard_id ordering.
  for (size_t i = 1; i < graph.shards.size(); ++i) {
    if (!(graph.shards[i - 1].shard_id < graph.shards[i].shard_id)) {
      if (out_error) {
        *out_error = "Non-canonical or duplicate shard_id ordering at index " +
                     std::to_string(i);
      }
      return false;
    }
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
    h.update("DAG");
    update_lp(h, graph.dataset_id);
    update_lp(h, std::to_string(graph.shards.size()));
    update_lp(h, expected_ds_root);
    update_lp(h, graph.dag_logical_hash);
    update_lp(h, graph.dag_physical_hash);
    expected_dag_node = Sha256::to_hex(h.finalize());
  }
  if (expected_dag_node != graph.dag_node_hash) {
    if (out_error) *out_error = "TransformDAG node hash tamper detected";
    return false;
  }

  std::string expected_root;
  {
    Sha256 h;
    h.update("CKPT");
    update_lp(h, expected_dag_node);
    update_lp(h, graph.job_id);
    update_lp(h, graph.dispatcher_id);
    update_lp(h, graph.checkpoint_id);
    update_lp(h, graph.checkpoint_payload_hash);
    update_lp(h, std::to_string(graph.checkpoint_batches_consumed));
    expected_root = Sha256::to_hex(h.finalize());
  }
  if (expected_root != graph.graph_root_hash) {
    if (out_error) *out_error = "Checkpoint / Lineage root tamper detected";
    return false;
  }

  return true;
}

// ============================================================================
// LineageCollectorServer (Non-Blocking poll() Multi-Client UDS Daemon)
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
  suppress_sigpipe(listen_fd_);
  (void)set_nonblocking(listen_fd_);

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

  if (::listen(listen_fd_, 64) != 0) {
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
  struct ClientConn {
    int fd{-1};
    uint8_t len_buf[4]{};
    size_t len_got{0};
    uint32_t expected_len{0};
    std::vector<uint8_t> payload;
    size_t payload_got{0};
  };

  std::vector<ClientConn> clients;
  std::vector<pollfd> pfds;
  std::vector<LineageWireEvent> decoded_batch;

  auto close_all = [&]() {
    for (auto& c : clients) {
      if (c.fd >= 0) ::close(c.fd);
    }
    clients.clear();
  };

  while (running_.load(std::memory_order_acquire)) {
    pfds.clear();
    pfds.reserve(1 + clients.size());
    pfds.push_back(pollfd{listen_fd_, POLLIN, 0});
    for (const auto& c : clients) {
      pfds.push_back(pollfd{c.fd, POLLIN, 0});
    }

    const int rc = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), 20 /*ms*/);
    if (rc < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (rc == 0) {
      continue;
    }

    // 1. Accept any pending client connections (non-blocking).
    if ((pfds[0].revents & POLLIN) != 0) {
      for (;;) {
        const int cfd = ::accept(listen_fd_, nullptr, nullptr);
        if (cfd < 0) {
          if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) break;
          break;
        }
        suppress_sigpipe(cfd);
        (void)set_nonblocking(cfd);
        ClientConn conn;
        conn.fd = cfd;
        clients.push_back(std::move(conn));
      }
    }

    // 2. Service readable clients concurrently without blocking on idle peers.
    const size_t polled_clients = pfds.size() - 1;
    std::vector<size_t> to_remove;
    for (size_t i = 0; i < polled_clients; ++i) {
      const short rev = pfds[i + 1].revents;
      if (rev == 0) continue;

      auto& c = clients[i];
      bool close_conn = false;

      if ((rev & POLLIN) != 0) {
        for (;;) {
          if (c.expected_len == 0) {
            const ssize_t n = ::recv(c.fd, c.len_buf + c.len_got, 4 - c.len_got, 0);
            if (n > 0) {
              c.len_got += static_cast<size_t>(n);
              if (c.len_got == 4) {
                size_t p = 0;
                read_u32(c.len_buf, 4, p, c.expected_len);
                if (c.expected_len == 0 || c.expected_len > kMaxFrameBytes) {
                  close_conn = true;
                  break;
                }
                c.payload.resize(c.expected_len);
                c.payload_got = 0;
              }
            } else if (n == 0) {
              close_conn = true;
              break;
            } else {
              if (errno == EAGAIN || errno == EWOULDBLOCK) break;
              if (errno == EINTR) continue;
              close_conn = true;
              break;
            }
          } else {
            const ssize_t n = ::recv(c.fd, c.payload.data() + c.payload_got,
                                     c.expected_len - c.payload_got, 0);
            if (n > 0) {
              c.payload_got += static_cast<size_t>(n);
              if (c.payload_got == c.expected_len) {
                if (decode_event_batch(c.payload.data(), c.payload.size(), decoded_batch)) {
                  for (const auto& ev : decoded_batch) {
                    ingest_event(ev);
                  }
                  received_frames_.fetch_add(1, std::memory_order_release);
                  const uint8_t ack = 0xAC;
                  (void)::send(c.fd, &ack, 1, send_flags_nosigpipe());
                } else {
                  close_conn = true;
                  break;
                }
                c.len_got = 0;
                c.expected_len = 0;
                c.payload_got = 0;
              }
            } else if (n == 0) {
              close_conn = true;
              break;
            } else {
              if (errno == EAGAIN || errno == EWOULDBLOCK) break;
              if (errno == EINTR) continue;
              close_conn = true;
              break;
            }
          }
        }
      }

      if (!close_conn && (rev & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
        close_conn = true;
      }
      if (close_conn) {
        to_remove.push_back(i);
      }
    }

    // Remove closed connections in reverse index order.
    for (auto it = to_remove.rbegin(); it != to_remove.rend(); ++it) {
      const size_t idx = *it;
      ::close(clients[idx].fd);
      clients.erase(clients.begin() + static_cast<std::ptrdiff_t>(idx));
    }
  }

  close_all();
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
    std::string edge_key;
    edge_key.reserve(ev.shard_id.size() + 1 + ev.dag_logical_hash.size());
    edge_key.append(ev.shard_id);
    edge_key.push_back('\0');
    edge_key.append(ev.dag_logical_hash);
    rec.shard_dag_edges.insert(std::move(edge_key));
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
    total += rec.shard_dag_edges.size();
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
// LineageClient (Zero-Alloc Hot Path + Non-blocking SPSC Ring)
// ============================================================================

LineageClient::LineageClient(std::string socket_path,
                             std::string job_id,
                             std::string dispatcher_id,
                             size_t ring_capacity)
    : client_instance_id_(g_next_client_id.fetch_add(1, std::memory_order_relaxed)),
      socket_path_(std::move(socket_path)),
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
  std::unique_lock<std::shared_mutex> lk(dedup_mutex_);
  for (const auto& shard : shards) {
    auto& dag_set = registered_shards_[shard.shard_id];
    if (dag_set.find(dag_logical_hash) != dag_set.end()) {
      continue;  // Already registered once for this (job, shard, dag)!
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

    // Only mark registered AFTER ring_.try_push succeeds so transient ring-full
    // events can be retried cleanly rather than silently lost forever.
    if (ring_.try_push(std::move(ev))) {
      dag_set.insert(dag_logical_hash);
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

  // Fast path 1: Thread-local MRU hit -> ZERO locks, ZERO heap allocations!
  thread_local HotPathMruCache t_mru;
  if (t_mru.client_id == client_instance_id_ &&
      t_mru.shard_id == shard_id &&
      t_mru.dag_hash == dag_logical_hash) {
    deduplicated_reads_.fetch_add(1, std::memory_order_relaxed);
    return;
  }

  // Fast path 2: Shared reader lock + transparent lookup -> ZERO heap allocations!
  {
    std::shared_lock<std::shared_mutex> slk(dedup_mutex_);
    auto it = registered_shards_.find(std::string_view(shard_id));
    if (it != registered_shards_.end() &&
        it->second.find(std::string_view(dag_logical_hash)) != it->second.end()) {
      deduplicated_reads_.fetch_add(1, std::memory_order_relaxed);
      t_mru.client_id = client_instance_id_;
      t_mru.shard_id = shard_id;
      t_mru.dag_hash = dag_logical_hash;
      return;
    }
  }

  // Slow path: lazy fallback registration if caller skipped iterator_init.
  std::unique_lock<std::shared_mutex> ulk(dedup_mutex_);
  auto& dag_set = registered_shards_[shard_id];
  if (dag_set.find(dag_logical_hash) != dag_set.end()) {
    deduplicated_reads_.fetch_add(1, std::memory_order_relaxed);
    t_mru.client_id = client_instance_id_;
    t_mru.shard_id = shard_id;
    t_mru.dag_hash = dag_logical_hash;
    return;
  }

  LineageWireEvent ev;
  ev.kind = LineageEventKind::kIteratorInitShard;
  ev.job_id = job_id_;
  ev.dispatcher_id = dispatcher_id_;
  ev.shard_id = shard_id;
  ev.dag_logical_hash = dag_logical_hash;
  ev.timestamp_ns = now_steady_ns();
  if (ring_.try_push(std::move(ev))) {
    dag_set.insert(dag_logical_hash);
    emitted_rpc_events_.fetch_add(1, std::memory_order_release);
    t_mru.client_id = client_instance_id_;
    t_mru.shard_id = shard_id;
    t_mru.dag_hash = dag_logical_hash;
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

  std::unique_lock<std::shared_mutex> lk(dedup_mutex_);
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
  while (flushed_events_.load(std::memory_order_acquire) +
             failed_send_events_.load(std::memory_order_acquire) <
         target &&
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
  s.flushed_events = flushed_events_.load(std::memory_order_acquire);
  s.failed_send_events = failed_send_events_.load(std::memory_order_acquire);
  s.dedup_ratio = s.emitted_rpc_events > 0
                      ? static_cast<double>(s.total_worker_reads) /
                            static_cast<double>(s.emitted_rpc_events)
                      : 1.0;
  return s;
}

void LineageClient::flusher_loop() {
  std::vector<LineageWireEvent> batch;
  batch.reserve(256);

  auto dispatch = [&](const std::vector<LineageWireEvent>& b) {
    if (send_batch_over_uds(b)) {
      flushed_events_.fetch_add(b.size(), std::memory_order_release);
    } else {
      failed_send_events_.fetch_add(b.size(), std::memory_order_release);
    }
  };

  for (;;) {
    batch.clear();
    LineageWireEvent ev;
    while (batch.size() < 256 && ring_.try_pop(ev)) {
      batch.push_back(std::move(ev));
    }

    if (!batch.empty()) {
      dispatch(batch);
      continue;
    }

    if (stop_.load(std::memory_order_acquire)) {
      while (ring_.try_pop(ev)) {
        batch.push_back(std::move(ev));
      }
      if (!batch.empty()) {
        dispatch(batch);
      }
      return;
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
}

bool LineageClient::send_batch_over_uds(
    const std::vector<LineageWireEvent>& batch) {
  if (socket_path_.empty() || socket_path_.size() >= sizeof(sockaddr_un::sun_path)) {
    return false;
  }
  const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) {
    return false;
  }
  suppress_sigpipe(fd);

  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, socket_path_.c_str(), sizeof(addr.sun_path) - 1);

  bool ok = false;
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
    timeval tv{};
    tv.tv_sec = 0;
    tv.tv_usec = 500000;
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    const auto frame = encode_event_batch(batch);
    if (write_all_fd(fd, frame.data(), frame.size())) {
      uint8_t ack = 0;
      const ssize_t n = ::recv(fd, &ack, 1, 0);
      ok = (n == 1 && ack == 0xAC);
    }
  }
  ::close(fd);
  return ok;
}

}  // namespace streamledger
