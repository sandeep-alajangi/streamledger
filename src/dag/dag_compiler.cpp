#include "streamledger/dag_ir.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "streamledger/sha256.hpp"

namespace streamledger {

namespace {

constexpr char kDagBinaryMagic[6] = {'S', 'L', 'D', 'A', 'G', '1'};
constexpr size_t kCacheTileElems = 4096;  // 16 KiB float32 tile -> L1d resident

uint64_t now_steady_ns() noexcept {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

uint32_t float_to_bits(float v) noexcept {
  // Canonicalize -0.0f to +0.0f so hashes are IEEE-754 deterministic.
  if (v == 0.0F) {
    v = 0.0F;
  }
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

float bits_to_float(uint32_t bits) noexcept {
  float v = 0.0F;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

std::string format_canonical_float(float v) {
  if (v == 0.0F) {
    v = 0.0F;
  }
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(v));
  return std::string(buf);
}

std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 4);
  for (char c : s) {
    if (c == '\\' || c == '"') {
      out.push_back('\\');
    }
    out.push_back(c);
  }
  return out;
}

// Lightweight recursive-descent JSON reader for DAG IR parsing.
class SimpleJsonParser {
 public:
  explicit SimpleJsonParser(std::string_view src) : src_(src) {}

  void skip_ws() {
    while (pos_ < src_.size() &&
           (src_[pos_] == ' ' || src_[pos_] == '\t' || src_[pos_] == '\n' ||
            src_[pos_] == '\r')) {
      ++pos_;
    }
  }

  bool consume_if(char c) {
    skip_ws();
    if (pos_ < src_.size() && src_[pos_] == c) {
      ++pos_;
      return true;
    }
    return false;
  }

  void expect(char c) {
    if (!consume_if(c)) {
      throw std::runtime_error(std::string("DAG JSON parse error: expected '") + c +
                               "' at offset " + std::to_string(pos_));
    }
  }

  std::string parse_string() {
    expect('"');
    std::string out;
    while (pos_ < src_.size()) {
      char c = src_[pos_++];
      if (c == '\\') {
        if (pos_ >= src_.size()) {
          throw std::runtime_error("DAG JSON: unterminated escape");
        }
        char esc = src_[pos_++];
        switch (esc) {
          case '"':
          case '\\':
          case '/':
            out.push_back(esc);
            break;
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
            out.push_back(esc);
            break;
        }
      } else if (c == '"') {
        return out;
      } else {
        out.push_back(c);
      }
    }
    throw std::runtime_error("DAG JSON: unterminated string");
  }

  double parse_number() {
    skip_ws();
    const size_t start = pos_;
    if (pos_ < src_.size() && (src_[pos_] == '-' || src_[pos_] == '+')) {
      ++pos_;
    }
    while (pos_ < src_.size() &&
           ((src_[pos_] >= '0' && src_[pos_] <= '9') || src_[pos_] == '.' ||
            src_[pos_] == 'e' || src_[pos_] == 'E' || src_[pos_] == '+' ||
            src_[pos_] == '-')) {
      ++pos_;
    }
    if (pos_ == start) {
      throw std::runtime_error("DAG JSON: expected number at offset " +
                               std::to_string(pos_));
    }
    return std::stod(std::string(src_.substr(start, pos_ - start)));
  }

  void skip_value() {
    skip_ws();
    if (pos_ >= src_.size()) {
      throw std::runtime_error("DAG JSON: unexpected EOF");
    }
    const char c = src_[pos_];
    if (c == '"') {
      (void)parse_string();
    } else if (c == '{') {
      expect('{');
      if (!consume_if('}')) {
        do {
          (void)parse_string();
          expect(':');
          skip_value();
        } while (consume_if(','));
        expect('}');
      }
    } else if (c == '[') {
      expect('[');
      if (!consume_if(']')) {
        do {
          skip_value();
        } while (consume_if(','));
        expect(']');
      }
    } else if (c == 't' && src_.substr(pos_, 4) == "true") {
      pos_ += 4;
    } else if (c == 'f' && src_.substr(pos_, 5) == "false") {
      pos_ += 5;
    } else if (c == 'n' && src_.substr(pos_, 4) == "null") {
      pos_ += 4;
    } else {
      (void)parse_number();
    }
  }

  DagOp parse_op() {
    expect('{');
    std::string kind_str;
    float p0 = 0.0F;
    float p1 = 0.0F;
    std::vector<DagOp> sub_ops;
    if (!consume_if('}')) {
      do {
        const std::string key = parse_string();
        expect(':');
        if (key == "op") {
          kind_str = parse_string();
        } else if (key == "param0" || key == "factor" || key == "bias" ||
                   key == "mean" || key == "min" || key == "scale" || key == "eps") {
          p0 = static_cast<float>(parse_number());
        } else if (key == "param1" || key == "std" || key == "max" ||
                   key == "affine_bias") {
          p1 = static_cast<float>(parse_number());
        } else if (key == "sub_ops") {
          expect('[');
          if (!consume_if(']')) {
            do {
              sub_ops.push_back(parse_op());
            } while (consume_if(','));
            expect(']');
          }
        } else {
          skip_value();
        }
      } while (consume_if(','));
      expect('}');
    }
    if (kind_str.empty()) {
      throw std::runtime_error("DAG JSON op object missing 'op' field");
    }
    const OpKind kind = op_kind_from_name(kind_str);
    if (kind == OpKind::kNormalize) {
      return DagOp::normalize(p0, p1);
    }
    if (kind == OpKind::kClip) {
      return DagOp::clip(p0, p1);
    }
    if (kind == OpKind::kRowL2Norm) {
      return DagOp::row_l2_norm(p0 > 0.0F ? p0 : 1e-6F);
    }
    return DagOp{kind, p0, p1, std::move(sub_ops)};
  }

  DagGraph parse_graph() {
    DagGraph graph;
    expect('{');
    if (!consume_if('}')) {
      do {
        const std::string key = parse_string();
        expect(':');
        if (key == "name") {
          graph.name = parse_string();
        } else if (key == "version") {
          graph.version = static_cast<uint32_t>(parse_number());
        } else if (key == "ops") {
          expect('[');
          if (!consume_if(']')) {
            do {
              graph.ops.push_back(parse_op());
            } while (consume_if(','));
            expect(']');
          }
        } else {
          skip_value();
        }
      } while (consume_if(','));
      expect('}');
    }
    return graph;
  }

 private:
  std::string_view src_;
  size_t pos_{0};
};

void write_op_json(std::ostringstream& oss, const DagOp& op) {
  oss << "{\"op\":\"" << op_kind_name(op.kind)
      << "\",\"param0\":" << format_canonical_float(op.param0)
      << ",\"param1\":" << format_canonical_float(op.param1);
  if (op.kind == OpKind::kFusedChain) {
    oss << ",\"sub_ops\":[";
    for (size_t i = 0; i < op.fused_sub_ops.size(); ++i) {
      if (i > 0) oss << ",";
      write_op_json(oss, op.fused_sub_ops[i]);
    }
    oss << "]";
  }
  oss << "}";
}

void append_u32_le(std::vector<uint8_t>& buf, uint32_t v) {
  buf.push_back(static_cast<uint8_t>(v & 0xFFU));
  buf.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFU));
  buf.push_back(static_cast<uint8_t>((v >> 16U) & 0xFFU));
  buf.push_back(static_cast<uint8_t>((v >> 24U) & 0xFFU));
}

uint32_t read_u32_le(const uint8_t* data, size_t len, size_t& pos) {
  if (pos + 4 > len) {
    throw std::runtime_error("Truncated binary DAG IR");
  }
  const uint32_t v = static_cast<uint32_t>(data[pos]) |
                     (static_cast<uint32_t>(data[pos + 1]) << 8U) |
                     (static_cast<uint32_t>(data[pos + 2]) << 16U) |
                     (static_cast<uint32_t>(data[pos + 3]) << 24U);
  pos += 4;
  return v;
}

void serialize_op_bin(std::vector<uint8_t>& buf, const DagOp& op) {
  buf.push_back(static_cast<uint8_t>(op.kind));
  append_u32_le(buf, float_to_bits(op.param0));
  append_u32_le(buf, float_to_bits(op.param1));
  append_u32_le(buf, static_cast<uint32_t>(op.fused_sub_ops.size()));
  for (const auto& sub : op.fused_sub_ops) {
    serialize_op_bin(buf, sub);
  }
}

DagOp deserialize_op_bin(const uint8_t* data, size_t len, size_t& pos) {
  if (pos + 1 > len) {
    throw std::runtime_error("Truncated binary DAG op");
  }
  DagOp op;
  op.kind = static_cast<OpKind>(data[pos++]);
  op.param0 = bits_to_float(read_u32_le(data, len, pos));
  op.param1 = bits_to_float(read_u32_le(data, len, pos));
  const uint32_t n_sub = read_u32_le(data, len, pos);
  op.fused_sub_ops.reserve(n_sub);
  for (uint32_t i = 0; i < n_sub; ++i) {
    op.fused_sub_ops.push_back(deserialize_op_bin(data, len, pos));
  }
  return op;
}

inline float apply_scalar_op(const DagOp& op, float x) noexcept {
  switch (op.kind) {
    case OpKind::kScale:
      return x * op.param0;
    case OpKind::kOffset:
      return x + op.param0;
    case OpKind::kNormalize:
      return (x - op.param0) / op.param1;
    case OpKind::kClip:
      return std::clamp(x, op.param0, op.param1);
    case OpKind::kRelu:
      return x > 0.0F ? x : 0.0F;
    case OpKind::kLog1p:
      return std::log1pf(x > 0.0F ? x : 0.0F);
    case OpKind::kAffine:
      return std::fmaf(x, op.param0, op.param1);
    case OpKind::kRowL2Norm:
    case OpKind::kFusedChain:
      return x;
  }
  return x;
}

void execute_single_op_array(const DagOp& op,
                             const float* in,
                             float* out,
                             size_t num_rows,
                             uint32_t feature_dim) noexcept {
  const size_t n = num_rows * static_cast<size_t>(feature_dim);
  switch (op.kind) {
    case OpKind::kScale: {
      const float s = op.param0;
      for (size_t i = 0; i < n; ++i) out[i] = in[i] * s;
      return;
    }
    case OpKind::kOffset: {
      const float b = op.param0;
      for (size_t i = 0; i < n; ++i) out[i] = in[i] + b;
      return;
    }
    case OpKind::kNormalize: {
      const float mean = op.param0;
      const float inv_std = 1.0F / op.param1;
      for (size_t i = 0; i < n; ++i) out[i] = (in[i] - mean) * inv_std;
      return;
    }
    case OpKind::kClip: {
      const float lo = op.param0;
      const float hi = op.param1;
      for (size_t i = 0; i < n; ++i) {
        const float v = in[i];
        out[i] = v < lo ? lo : (v > hi ? hi : v);
      }
      return;
    }
    case OpKind::kRelu: {
      for (size_t i = 0; i < n; ++i) {
        const float v = in[i];
        out[i] = v > 0.0F ? v : 0.0F;
      }
      return;
    }
    case OpKind::kLog1p: {
      for (size_t i = 0; i < n; ++i) {
        const float v = in[i];
        out[i] = std::log1pf(v > 0.0F ? v : 0.0F);
      }
      return;
    }
    case OpKind::kAffine: {
      const float a = op.param0;
      const float b = op.param1;
      for (size_t i = 0; i < n; ++i) out[i] = std::fmaf(in[i], a, b);
      return;
    }
    case OpKind::kRowL2Norm: {
      const float eps = op.param0;
      for (size_t r = 0; r < num_rows; ++r) {
        const float* row_in = in + r * feature_dim;
        float* row_out = out + r * feature_dim;
        float sum_sq = 0.0F;
        for (uint32_t c = 0; c < feature_dim; ++c) {
          sum_sq = std::fmaf(row_in[c], row_in[c], sum_sq);
        }
        const float denom = std::max(std::sqrtf(sum_sq), eps);
        const float inv = 1.0F / denom;
        for (uint32_t c = 0; c < feature_dim; ++c) {
          row_out[c] = row_in[c] * inv;
        }
      }
      return;
    }
    case OpKind::kFusedChain: {
      const auto& subs = op.fused_sub_ops;
      // Fast SIMD-vectorizable specializations for the most common fused patterns:
      if (subs.size() == 1 && subs[0].kind == OpKind::kAffine) {
        const float a = subs[0].param0;
        const float b = subs[0].param1;
        for (size_t i = 0; i < n; ++i) out[i] = std::fmaf(in[i], a, b);
        return;
      }
      if (subs.size() == 2 && subs[0].kind == OpKind::kAffine &&
          subs[1].kind == OpKind::kClip) {
        const float a = subs[0].param0;
        const float b = subs[0].param1;
        const float lo = subs[1].param0;
        const float hi = subs[1].param1;
        for (size_t i = 0; i < n; ++i) {
          const float v = std::fmaf(in[i], a, b);
          out[i] = v < lo ? lo : (v > hi ? hi : v);
        }
        return;
      }
      if (subs.size() == 3 && subs[0].kind == OpKind::kAffine &&
          subs[1].kind == OpKind::kClip && subs[2].kind == OpKind::kRelu) {
        const float a = subs[0].param0;
        const float b = subs[0].param1;
        const float lo = std::max(subs[1].param0, 0.0F);
        const float hi = std::max(subs[1].param1, 0.0F);
        for (size_t i = 0; i < n; ++i) {
          const float v = std::fmaf(in[i], a, b);
          out[i] = v < lo ? lo : (v > hi ? hi : v);
        }
        return;
      }
      if (subs.size() == 2 && subs[0].kind == OpKind::kAffine &&
          subs[1].kind == OpKind::kRelu) {
        const float a = subs[0].param0;
        const float b = subs[0].param1;
        for (size_t i = 0; i < n; ++i) {
          const float v = std::fmaf(in[i], a, b);
          out[i] = v > 0.0F ? v : 0.0F;
        }
        return;
      }

      // Generic cache-tiled register-resident fused loop:
      // Single pass over DRAM (read once, apply all ops in registers, write once).
      for (size_t base = 0; base < n; base += kCacheTileElems) {
        const size_t end = std::min(base + kCacheTileElems, n);
        for (size_t i = base; i < end; ++i) {
          float x = in[i];
          for (const auto& sub : subs) {
            x = apply_scalar_op(sub, x);
          }
          out[i] = x;
        }
      }
      return;
    }
  }
}

bool is_linear_op(OpKind k) noexcept {
  return k == OpKind::kScale || k == OpKind::kOffset ||
         k == OpKind::kNormalize || k == OpKind::kAffine;
}

/// Folds a run of linear elementwise operators into a single Affine(a, b) op.
std::vector<DagOp> fold_linear_subops(const std::vector<DagOp>& run) {
  std::vector<DagOp> folded;
  folded.reserve(run.size());

  bool has_affine = false;
  double a = 1.0;
  double b = 0.0;

  auto flush_affine = [&]() {
    if (has_affine) {
      // Omit exact no-op identity Affine(1, 0) unless chain would become empty.
      if (!(a == 1.0 && b == 0.0)) {
        folded.push_back(
            DagOp::affine(static_cast<float>(a), static_cast<float>(b)));
      }
      has_affine = false;
      a = 1.0;
      b = 0.0;
    }
  };

  for (const auto& op : run) {
    if (is_linear_op(op.kind)) {
      has_affine = true;
      switch (op.kind) {
        case OpKind::kScale:
          a *= static_cast<double>(op.param0);
          b *= static_cast<double>(op.param0);
          break;
        case OpKind::kOffset:
          b += static_cast<double>(op.param0);
          break;
        case OpKind::kNormalize: {
          const double inv_std = 1.0 / static_cast<double>(op.param1);
          a *= inv_std;
          b = (b - static_cast<double>(op.param0)) * inv_std;
          break;
        }
        case OpKind::kAffine:
          a *= static_cast<double>(op.param0);
          b = b * static_cast<double>(op.param0) + static_cast<double>(op.param1);
          break;
        default:
          break;
      }
    } else {
      flush_affine();
      // Consecutive Clip folding: clamp(clamp(x, lo1, hi1), lo2, hi2)
      if (op.kind == OpKind::kClip && !folded.empty() &&
          folded.back().kind == OpKind::kClip) {
        folded.back().param0 = std::max(folded.back().param0, op.param0);
        folded.back().param1 = std::min(folded.back().param1, op.param1);
        if (folded.back().param0 > folded.back().param1) {
          folded.back().param0 = folded.back().param1;
        }
      } else if (op.kind == OpKind::kRelu && !folded.empty() &&
                 folded.back().kind == OpKind::kRelu) {
        // Idempotent ReLU elimination.
      } else {
        folded.push_back(op);
      }
    }
  }
  flush_affine();

  if (folded.empty() && !run.empty()) {
    folded.push_back(DagOp::affine(1.0F, 0.0F));
  }
  return folded;
}

}  // namespace

// ============================================================================
// OpKind & DagOp helpers
// ============================================================================

const char* op_kind_name(OpKind kind) noexcept {
  switch (kind) {
    case OpKind::kScale:
      return "scale";
    case OpKind::kOffset:
      return "offset";
    case OpKind::kNormalize:
      return "normalize";
    case OpKind::kClip:
      return "clip";
    case OpKind::kRelu:
      return "relu";
    case OpKind::kLog1p:
      return "log1p";
    case OpKind::kAffine:
      return "affine";
    case OpKind::kRowL2Norm:
      return "row_l2_norm";
    case OpKind::kFusedChain:
      return "fused_chain";
  }
  return "unknown";
}

OpKind op_kind_from_name(std::string_view name) {
  if (name == "scale") return OpKind::kScale;
  if (name == "offset") return OpKind::kOffset;
  if (name == "normalize") return OpKind::kNormalize;
  if (name == "clip") return OpKind::kClip;
  if (name == "relu") return OpKind::kRelu;
  if (name == "log1p") return OpKind::kLog1p;
  if (name == "affine") return OpKind::kAffine;
  if (name == "row_l2_norm") return OpKind::kRowL2Norm;
  if (name == "fused_chain") return OpKind::kFusedChain;
  throw std::invalid_argument("Unknown DAG operator: " + std::string(name));
}

DagOp DagOp::normalize(float mean, float std_dev) {
  if (std_dev <= 0.0F) {
    throw std::invalid_argument("Normalize std_dev must be > 0");
  }
  return DagOp{OpKind::kNormalize, mean, std_dev, {}};
}

DagOp DagOp::clip(float min_val, float max_val) {
  if (min_val > max_val) {
    throw std::invalid_argument("Clip min_val must be <= max_val");
  }
  return DagOp{OpKind::kClip, min_val, max_val, {}};
}

DagOp DagOp::row_l2_norm(float eps) {
  if (eps <= 0.0F) {
    throw std::invalid_argument("RowL2Norm eps must be > 0");
  }
  return DagOp{OpKind::kRowL2Norm, eps, 0.0F, {}};
}

// ============================================================================
// DagGraph serialization & SHA-256 hashing
// ============================================================================

std::string DagGraph::to_canonical_json() const {
  std::ostringstream oss;
  oss << "{\"name\":\"" << json_escape(name)
      << "\",\"ops\":[";
  for (size_t i = 0; i < ops.size(); ++i) {
    if (i > 0) oss << ",";
    write_op_json(oss, ops[i]);
  }
  oss << "],\"version\":" << version << "}";
  return oss.str();
}

DagGraph DagGraph::from_json(std::string_view json) {
  SimpleJsonParser parser(json);
  return parser.parse_graph();
}

std::vector<uint8_t> DagGraph::to_binary() const {
  std::vector<uint8_t> buf;
  buf.reserve(64 + ops.size() * 16);
  buf.insert(buf.end(), kDagBinaryMagic, kDagBinaryMagic + sizeof(kDagBinaryMagic));
  append_u32_le(buf, version);
  append_u32_le(buf, static_cast<uint32_t>(name.size()));
  buf.insert(buf.end(), name.begin(), name.end());
  append_u32_le(buf, static_cast<uint32_t>(ops.size()));
  for (const auto& op : ops) {
    serialize_op_bin(buf, op);
  }
  return buf;
}

DagGraph DagGraph::from_binary(const uint8_t* data, size_t len) {
  if (data == nullptr || len < sizeof(kDagBinaryMagic) + 12) {
    throw std::runtime_error("Invalid binary DAG buffer");
  }
  if (std::memcmp(data, kDagBinaryMagic, sizeof(kDagBinaryMagic)) != 0) {
    throw std::runtime_error("Invalid binary DAG magic");
  }
  size_t pos = sizeof(kDagBinaryMagic);
  DagGraph graph;
  graph.version = read_u32_le(data, len, pos);
  const uint32_t name_len = read_u32_le(data, len, pos);
  if (pos + name_len > len) {
    throw std::runtime_error("Truncated binary DAG name");
  }
  graph.name.assign(reinterpret_cast<const char*>(data + pos), name_len);
  pos += name_len;
  const uint32_t num_ops = read_u32_le(data, len, pos);
  graph.ops.reserve(num_ops);
  for (uint32_t i = 0; i < num_ops; ++i) {
    graph.ops.push_back(deserialize_op_bin(data, len, pos));
  }
  return graph;
}

std::string DagGraph::ir_hash_sha256() const {
  const auto bin = to_binary();
  return Sha256::hash_hex(bin.data(), bin.size());
}

std::string DagGraph::content_operator_hash(
    std::string_view dataset_content_hash) const {
  const std::string op_hash = ir_hash_sha256();
  Sha256 hasher;
  hasher.update(dataset_content_hash);
  hasher.update(":");
  hasher.update(op_hash);
  return Sha256::to_hex(hasher.finalize());
}

// ============================================================================
// DagCompiler (Map-Fusion + Algebraic Affine Folding)
// ============================================================================

CompiledDag DagCompiler::compile(const DagGraph& logical_graph,
                                 bool enable_fusion) {
  CompiledDag out;
  out.logical_graph = logical_graph;
  out.logical_ir_hash = logical_graph.ir_hash_sha256();
  out.fusion_enabled = enable_fusion;

  if (!enable_fusion) {
    out.physical_graph = logical_graph;
    out.physical_ir_hash = out.logical_ir_hash;
    return out;
  }

  DagGraph phys;
  phys.name = logical_graph.name;
  phys.version = logical_graph.version;

  std::vector<DagOp> run;
  auto flush_run = [&]() {
    if (run.empty()) {
      return;
    }
    auto folded = fold_linear_subops(run);
    if (folded.size() == 1 && run.size() == 1) {
      phys.ops.push_back(std::move(folded[0]));
    } else {
      DagOp fused;
      fused.kind = OpKind::kFusedChain;
      fused.fused_sub_ops = std::move(folded);
      phys.ops.push_back(std::move(fused));
    }
    run.clear();
  };

  for (const auto& op : logical_graph.ops) {
    if (is_elementwise_op(op.kind)) {
      run.push_back(op);
    } else if (op.kind == OpKind::kFusedChain) {
      for (const auto& sub : op.fused_sub_ops) {
        run.push_back(sub);
      }
    } else {
      // Reduction barrier (e.g., RowL2Norm) breaks elementwise fusion window.
      flush_run();
      phys.ops.push_back(op);
    }
  }
  flush_run();

  out.physical_graph = std::move(phys);
  out.physical_ir_hash = out.physical_graph.ir_hash_sha256();
  return out;
}

// ============================================================================
// DagExecutor
// ============================================================================

void DagExecutor::execute_unfused(const DagGraph& graph,
                                  const float* input,
                                  float* output,
                                  size_t num_rows,
                                  uint32_t feature_dim,
                                  DagExecMetrics* out_metrics) {
  const uint64_t t0 = now_steady_ns();
  const size_t n = num_rows * static_cast<size_t>(feature_dim);
  const size_t byte_size = n * sizeof(float);

  DagExecMetrics metrics;
  metrics.num_elements = n;

  if (graph.ops.empty()) {
    if (input != output && byte_size > 0) {
      std::memcpy(output, input, byte_size);
    }
    metrics.num_memory_passes = 1;
    metrics.bytes_touched = 2ULL * byte_size;
    metrics.elapsed_ns = now_steady_ns() - t0;
    if (out_metrics) *out_metrics = metrics;
    return;
  }

  if (graph.ops.size() == 1) {
    execute_single_op_array(graph.ops[0], input, output, num_rows, feature_dim);
    metrics.num_memory_passes = 1;
    metrics.bytes_touched = 2ULL * byte_size;
    metrics.elapsed_ns = now_steady_ns() - t0;
    if (out_metrics) *out_metrics = metrics;
    return;
  }

  // Unfused baseline materializes a fresh aligned intermediate buffer after each
  // stage (mirroring naive chained map() transforms without operator fusion).
  std::vector<std::shared_ptr<arrow::AlignedBuffer>> intermediates;
  intermediates.reserve(graph.ops.size() - 1);

  const float* cur_in = input;
  for (size_t stage = 0; stage < graph.ops.size(); ++stage) {
    float* cur_out = output;
    if (stage + 1 < graph.ops.size()) {
      auto tmp = arrow::AlignedBuffer::allocate(byte_size, 64);
      cur_out = static_cast<float*>(tmp->data());
      intermediates.push_back(std::move(tmp));
      metrics.total_allocated_bytes += byte_size;
    }
    execute_single_op_array(graph.ops[stage], cur_in, cur_out, num_rows, feature_dim);
    cur_in = cur_out;
  }

  metrics.peak_intermediate_bytes = intermediates.size() * byte_size;
  metrics.num_memory_passes = graph.ops.size();
  metrics.bytes_touched = 2ULL * graph.ops.size() * byte_size;
  metrics.elapsed_ns = now_steady_ns() - t0;
  if (out_metrics) {
    *out_metrics = metrics;
  }
}

void DagExecutor::execute_fused(const CompiledDag& compiled,
                                const float* input,
                                float* output,
                                size_t num_rows,
                                uint32_t feature_dim,
                                DagExecMetrics* out_metrics) {
  const uint64_t t0 = now_steady_ns();
  const size_t n = num_rows * static_cast<size_t>(feature_dim);
  const size_t byte_size = n * sizeof(float);

  DagExecMetrics metrics;
  metrics.num_elements = n;

  const auto& ops = compiled.physical_graph.ops;
  if (ops.empty()) {
    if (input != output && byte_size > 0) {
      std::memcpy(output, input, byte_size);
    }
    metrics.num_memory_passes = 1;
    metrics.bytes_touched = 2ULL * byte_size;
    metrics.elapsed_ns = now_steady_ns() - t0;
    if (out_metrics) *out_metrics = metrics;
    return;
  }

  // Execute stage 0 from `input` -> `output`, and any subsequent physical stages
  // (e.g. after a RowL2Norm barrier) IN-PLACE on `output` -> ZERO intermediate
  // heap allocations!
  execute_single_op_array(ops[0], input, output, num_rows, feature_dim);
  for (size_t stage = 1; stage < ops.size(); ++stage) {
    execute_single_op_array(ops[stage], output, output, num_rows, feature_dim);
  }

  metrics.peak_intermediate_bytes = 0;
  metrics.total_allocated_bytes = 0;
  metrics.num_memory_passes = ops.size();
  metrics.bytes_touched = 2ULL * ops.size() * byte_size;
  metrics.elapsed_ns = now_steady_ns() - t0;
  if (out_metrics) {
    *out_metrics = metrics;
  }
}

void DagExecutor::execute(const CompiledDag& compiled,
                          const float* input,
                          float* output,
                          size_t num_rows,
                          uint32_t feature_dim,
                          bool use_fused,
                          DagExecMetrics* out_metrics) {
  if (use_fused) {
    execute_fused(compiled, input, output, num_rows, feature_dim, out_metrics);
  } else {
    execute_unfused(compiled.logical_graph, input, output, num_rows, feature_dim,
                    out_metrics);
  }
}

void DagExecutor::execute_arrow_batch(const CompiledDag& compiled,
                                      const ArrowArray* in_batch,
                                      const ArrowSchema* in_schema,
                                      ArrowArray* out_batch,
                                      ArrowSchema* out_schema,
                                      bool use_fused,
                                      DagExecMetrics* out_metrics) {
  if (in_batch == nullptr || in_schema == nullptr || out_batch == nullptr ||
      out_schema == nullptr) {
    throw std::invalid_argument("Arrow batch pointers must not be null");
  }
  if (in_batch->n_children < 2 || in_schema->n_children < 2) {
    throw std::invalid_argument("Expected Struct RecordBatch with >= 2 columns");
  }

  const auto num_rows = static_cast<size_t>(in_batch->length);
  const ArrowArray* feat_list = in_batch->children[0];
  const ArrowArray* feat_flat = feat_list->children[0];
  const ArrowArray* lbl_arr = in_batch->children[1];

  const auto total_elems = static_cast<size_t>(feat_flat->length);
  const uint32_t feature_dim =
      num_rows > 0 ? static_cast<uint32_t>(total_elems / num_rows) : 0U;

  auto out_feat_buf = arrow::AlignedBuffer::allocate(total_elems * sizeof(float), 64);
  const auto* in_feat_ptr = static_cast<const float*>(feat_flat->buffers[1]);
  auto* out_feat_ptr = static_cast<float*>(out_feat_buf->data());

  execute(compiled, in_feat_ptr, out_feat_ptr, num_rows, feature_dim, use_fused,
          out_metrics);

  // Copy tiny labels column into self-contained aligned buffer so output Arrow
  // RecordBatch has completely independent ownership from input.
  auto out_lbl_buf = arrow::AlignedBuffer::allocate(num_rows * sizeof(int64_t), 64);
  if (num_rows > 0) {
    std::memcpy(out_lbl_buf->data(), lbl_arr->buffers[1], num_rows * sizeof(int64_t));
  }

  ArrowSchema item_schema{};
  arrow::make_primitive_schema("f", "item", 0, &item_schema);
  ArrowSchema feat_schema{};
  arrow::make_fixed_size_list_schema("features", static_cast<int32_t>(feature_dim),
                                     std::move(item_schema), &feat_schema);

  ArrowArray out_flat_arr{};
  arrow::make_primitive_array(static_cast<int64_t>(total_elems), out_feat_buf->data(),
                              out_feat_buf, &out_flat_arr);
  ArrowArray out_feat_arr{};
  arrow::make_fixed_size_list_array(static_cast<int64_t>(num_rows),
                                    std::move(out_flat_arr), &out_feat_arr);

  ArrowSchema lbl_schema{};
  arrow::make_primitive_schema("l", "labels", 0, &lbl_schema);
  ArrowArray out_lbl_arr{};
  arrow::make_primitive_array(static_cast<int64_t>(num_rows), out_lbl_buf->data(),
                              out_lbl_buf, &out_lbl_arr);

  std::vector<ArrowSchema> child_schemas{feat_schema, lbl_schema};
  arrow::make_struct_schema("", std::move(child_schemas), out_schema);

  std::vector<ArrowArray> child_arrays{out_feat_arr, out_lbl_arr};
  arrow::make_struct_array(static_cast<int64_t>(num_rows), std::move(child_arrays),
                           out_batch);
}

}  // namespace streamledger
