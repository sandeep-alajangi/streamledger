#include "streamledger/dag_ir.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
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

constexpr char kDagBinaryMagic[6] = {'S', 'L', 'D', 'A', 'G', '1'};
constexpr size_t kCacheTileElems = 4096;  // 16 KiB float32 tile -> L1d resident
constexpr size_t kMinBinaryOpBytes = 13;  // 1B kind + 4B p0 + 4B p1 + 4B n_sub

uint64_t now_steady_ns() noexcept {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

uint32_t float_to_bits(float v) noexcept {
  if (v == 0.0F) {
    v = 0.0F;
  }
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

float bits_to_float(uint32_t bits) noexcept {
  float v = 0.0F;
  std::memcpy(&v, &bits, sizeof(bits));
  return v;
}

std::string format_canonical_float(float v) {
  if (v == 0.0F) {
    v = 0.0F;
  }
  if (!std::isfinite(v)) {
    throw std::invalid_argument("DAG operator parameter must be finite (non-NaN/Inf)");
  }
  char buf[32];
  auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
  if (ec != std::errc()) {
    throw std::runtime_error("Failed formatting canonical float");
  }
  return std::string(buf, ptr);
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

void validate_op(const DagOp& op, int depth = 0) {
  if (depth > 4) {
    throw std::invalid_argument("DAG operator nesting depth exceeded");
  }
  if (!std::isfinite(op.param0) || !std::isfinite(op.param1)) {
    throw std::invalid_argument("DAG operator parameters must be finite");
  }
  switch (op.kind) {
    case OpKind::kScale:
    case OpKind::kOffset:
    case OpKind::kRelu:
    case OpKind::kLog1p:
    case OpKind::kAffine:
      return;
    case OpKind::kNormalize:
      if (op.param1 <= 0.0F) {
        throw std::invalid_argument("Normalize std_dev must be > 0");
      }
      return;
    case OpKind::kClip:
      if (op.param0 > op.param1) {
        throw std::invalid_argument("Clip min_val must be <= max_val");
      }
      return;
    case OpKind::kRowL2Norm:
      if (op.param0 <= 0.0F) {
        throw std::invalid_argument("RowL2Norm eps must be > 0");
      }
      return;
    case OpKind::kFusedChain:
      for (const auto& sub : op.fused_sub_ops) {
        if (!is_elementwise_op(sub.kind)) {
          throw std::invalid_argument("FusedChain may only contain elementwise sub-ops");
        }
        validate_op(sub, depth + 1);
      }
      return;
  }
  throw std::invalid_argument("Unknown DAG OpKind value");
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

  void expect_eof() {
    skip_ws();
    if (pos_ != src_.size()) {
      throw std::runtime_error("DAG JSON parse error: trailing characters at offset " +
                               std::to_string(pos_));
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
          case 'b':
            out.push_back('\b');
            break;
          case 'f':
            out.push_back('\f');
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
          case 'u': {
            if (pos_ + 4 > src_.size()) {
              throw std::runtime_error("DAG JSON: truncated \\uXXXX escape");
            }
            unsigned int code = 0;
            for (int k = 0; k < 4; ++k) {
              char h = src_[pos_++];
              code <<= 4U;
              if (h >= '0' && h <= '9') code |= static_cast<unsigned int>(h - '0');
              else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned int>(10 + h - 'a');
              else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned int>(10 + h - 'A');
              else throw std::runtime_error("DAG JSON: invalid hex in \\uXXXX");
            }
            out.push_back(static_cast<char>(code & 0xFFU));
            break;
          }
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
    double val = 0.0;
    const auto tok = src_.substr(start, pos_ - start);
    auto [end_ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), val);
    if (ec != std::errc() || end_ptr != tok.data() + tok.size() || !std::isfinite(val)) {
      throw std::runtime_error("DAG JSON: invalid numeric literal '" + std::string(tok) + "'");
    }
    return val;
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
    bool has_p0 = false;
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
          has_p0 = true;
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
    DagOp op{kind, p0, p1, std::move(sub_ops)};
    if (kind == OpKind::kRowL2Norm && !has_p0) {
      op.param0 = 1e-6F;
    }
    validate_op(op);
    return op;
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
          const double v = parse_number();
          if (v != 1.0) {
            throw std::runtime_error("Unsupported DAG JSON version");
          }
          graph.version = static_cast<uint32_t>(v);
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
    expect_eof();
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
  if (pos > len || len - pos < 4) {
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
  validate_op(op);
  buf.push_back(static_cast<uint8_t>(op.kind));
  append_u32_le(buf, float_to_bits(op.param0));
  append_u32_le(buf, float_to_bits(op.param1));
  append_u32_le(buf, static_cast<uint32_t>(op.fused_sub_ops.size()));
  for (const auto& sub : op.fused_sub_ops) {
    serialize_op_bin(buf, sub);
  }
}

DagOp deserialize_op_bin(const uint8_t* data, size_t len, size_t& pos, int depth = 0) {
  if (depth > 4) {
    throw std::runtime_error("Binary DAG nesting depth exceeded");
  }
  if (pos >= len) {
    throw std::runtime_error("Truncated binary DAG op");
  }
  const uint8_t raw_kind = data[pos++];
  if (raw_kind < static_cast<uint8_t>(OpKind::kScale) ||
      raw_kind > static_cast<uint8_t>(OpKind::kFusedChain)) {
    throw std::runtime_error("Invalid binary DAG OpKind value");
  }
  DagOp op;
  op.kind = static_cast<OpKind>(raw_kind);
  op.param0 = bits_to_float(read_u32_le(data, len, pos));
  op.param1 = bits_to_float(read_u32_le(data, len, pos));
  const uint32_t n_sub = read_u32_le(data, len, pos);
  if (n_sub > (len - pos) / kMinBinaryOpBytes) {
    throw std::runtime_error("Binary DAG sub_ops count exceeds remaining payload");
  }
  op.fused_sub_ops.reserve(n_sub);
  for (uint32_t i = 0; i < n_sub; ++i) {
    op.fused_sub_ops.push_back(deserialize_op_bin(data, len, pos, depth + 1));
  }
  validate_op(op, depth);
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
      return x < op.param0 ? op.param0 : (x > op.param1 ? op.param1 : x);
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
          // Match unfused kClip -> kRelu semantics on NaN (kRelu maps NaN -> 0.0F).
          out[i] = (v > lo) ? (v < hi ? v : hi) : (std::isnan(v) ? 0.0F : lo);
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
      // Exact composition of consecutive Clip(lo1, hi1) -> Clip(lo2, hi2):
      //   - If hi1 < lo2: every value in [lo1, hi1] is < lo2 -> constant lo2.
      //   - If lo1 > hi2: every value in [lo1, hi1] is > hi2 -> constant hi2.
      //   - Otherwise intervals intersect -> [max(lo1, lo2), min(hi1, hi2)].
      if (op.kind == OpKind::kClip && !folded.empty() &&
          folded.back().kind == OpKind::kClip) {
        const float lo1 = folded.back().param0;
        const float hi1 = folded.back().param1;
        const float lo2 = op.param0;
        const float hi2 = op.param1;
        if (hi1 < lo2) {
          folded.back().param0 = lo2;
          folded.back().param1 = lo2;
        } else if (lo1 > hi2) {
          folded.back().param0 = hi2;
          folded.back().param1 = hi2;
        } else {
          folded.back().param0 = std::max(lo1, lo2);
          folded.back().param1 = std::min(hi1, hi2);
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

uint32_t parse_fixed_size_list_dim(const char* format) {
  if (format == nullptr || std::strncmp(format, "+w:", 3) != 0) {
    throw std::invalid_argument("Expected FixedSizeList Arrow schema format '+w:<D>'");
  }
  const char* start = format + 3;
  const char* end = start + std::strlen(start);
  int64_t dim = 0;
  auto [ptr, ec] = std::from_chars(start, end, dim);
  if (ec != std::errc() || ptr != end || dim <= 0 || dim > INT32_MAX) {
    throw std::invalid_argument(std::string("Invalid FixedSizeList dimension in format: ") +
                                format);
  }
  return static_cast<uint32_t>(dim);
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
  if (!std::isfinite(mean) || !std::isfinite(std_dev) || std_dev <= 0.0F) {
    throw std::invalid_argument("Normalize requires finite mean and std_dev > 0");
  }
  return DagOp{OpKind::kNormalize, mean, std_dev, {}};
}

DagOp DagOp::clip(float min_val, float max_val) {
  if (!std::isfinite(min_val) || !std::isfinite(max_val) || min_val > max_val) {
    throw std::invalid_argument("Clip requires finite min_val <= max_val");
  }
  return DagOp{OpKind::kClip, min_val, max_val, {}};
}

DagOp DagOp::row_l2_norm(float eps) {
  if (!std::isfinite(eps) || eps <= 0.0F) {
    throw std::invalid_argument("RowL2Norm eps must be finite and > 0");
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
  if (graph.version != 1) {
    throw std::runtime_error("Unsupported binary DAG version");
  }
  const uint32_t name_len = read_u32_le(data, len, pos);
  if (name_len > len - pos) {
    throw std::runtime_error("Truncated binary DAG name");
  }
  graph.name.assign(reinterpret_cast<const char*>(data + pos), name_len);
  pos += name_len;
  const uint32_t num_ops = read_u32_le(data, len, pos);
  if (num_ops > (len - pos) / kMinBinaryOpBytes) {
    throw std::runtime_error("Binary DAG op count exceeds remaining payload");
  }
  graph.ops.reserve(num_ops);
  for (uint32_t i = 0; i < num_ops; ++i) {
    graph.ops.push_back(deserialize_op_bin(data, len, pos));
  }
  if (pos != len) {
    throw std::runtime_error("Binary DAG contains trailing unexpected bytes");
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
  for (const auto& op : logical_graph.ops) {
    validate_op(op);
  }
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

  // Realistic unfused ping-pong execution: each intermediate stage allocates an
  // output buffer and releases the previous stage's input buffer immediately
  // afterward. Thus peak live transient RAM is 2 * byte_size (for K >= 3, or
  // 1 * byte_size for K == 2), while total allocated churn is (K - 1) * byte_size
  // across K full DRAM passes.
  std::shared_ptr<arrow::AlignedBuffer> prev_buf;
  uint64_t peak_live = 0;

  const float* cur_in = input;
  for (size_t stage = 0; stage < graph.ops.size(); ++stage) {
    std::shared_ptr<arrow::AlignedBuffer> next_buf;
    float* cur_out = output;
    if (stage + 1 < graph.ops.size()) {
      next_buf = arrow::AlignedBuffer::allocate(byte_size, 64);
      cur_out = static_cast<float*>(next_buf->data());
      metrics.total_allocated_bytes += byte_size;
    }

    const uint64_t live_now =
        (prev_buf ? byte_size : 0ULL) + (next_buf ? byte_size : 0ULL);
    peak_live = std::max(peak_live, live_now);

    execute_single_op_array(graph.ops[stage], cur_in, cur_out, num_rows, feature_dim);

    // Release previous stage's buffer immediately once consumed.
    prev_buf = std::move(next_buf);
    cur_in = prev_buf ? static_cast<const float*>(prev_buf->data()) : output;
  }

  metrics.peak_intermediate_bytes = peak_live;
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
  if (in_schema->format == nullptr || std::strcmp(in_schema->format, "+s") != 0) {
    throw std::invalid_argument("Expected Struct ('+s') Arrow RecordBatch schema");
  }
  if (in_batch->n_children < 2 || in_schema->n_children < 2 ||
      in_batch->children == nullptr || in_schema->children == nullptr) {
    throw std::invalid_argument("Expected Struct RecordBatch with >= 2 columns");
  }
  if (in_batch->length < 0 || in_batch->offset < 0 || in_batch->null_count != 0) {
    throw std::invalid_argument("Unsupported negative length/offset or nulls on input Struct");
  }

  const ArrowSchema* feat_schema_in = in_schema->children[0];
  const ArrowSchema* lbl_schema_in = in_schema->children[1];
  if (feat_schema_in == nullptr || lbl_schema_in == nullptr ||
      feat_schema_in->n_children != 1 || feat_schema_in->children == nullptr ||
      feat_schema_in->children[0] == nullptr) {
    throw std::invalid_argument("Invalid features/labels Arrow child schemas");
  }

  const uint32_t feature_dim = parse_fixed_size_list_dim(feat_schema_in->format);
  const char* item_fmt = feat_schema_in->children[0]->format;
  if (item_fmt == nullptr || std::strcmp(item_fmt, "f") != 0) {
    throw std::invalid_argument("Features FixedSizeList child must have float32 ('f') format");
  }
  if (lbl_schema_in->format == nullptr || std::strcmp(lbl_schema_in->format, "l") != 0) {
    throw std::invalid_argument("Labels column must have int64 ('l') format");
  }

  const ArrowArray* feat_list = in_batch->children[0];
  const ArrowArray* lbl_arr = in_batch->children[1];
  if (feat_list == nullptr || lbl_arr == nullptr || feat_list->n_children != 1 ||
      feat_list->children == nullptr || feat_list->children[0] == nullptr) {
    throw std::invalid_argument("Invalid features/labels Arrow child arrays");
  }
  const ArrowArray* feat_flat = feat_list->children[0];

  if (feat_list->null_count != 0 || feat_flat->null_count != 0 || lbl_arr->null_count != 0) {
    throw std::invalid_argument("Null values are not supported in dense DAG execution");
  }
  if (feat_list->offset < 0 || feat_flat->offset < 0 || lbl_arr->offset < 0 ||
      feat_list->length < 0 || feat_flat->length < 0 || lbl_arr->length < 0) {
    throw std::invalid_argument("Negative offset or length in input Arrow child arrays");
  }

  const auto num_rows = static_cast<uint64_t>(in_batch->length);
  const auto batch_off = static_cast<uint64_t>(in_batch->offset);
  if (batch_off + num_rows > static_cast<uint64_t>(feat_list->length) ||
      batch_off + num_rows > static_cast<uint64_t>(lbl_arr->length)) {
    throw std::out_of_range("Input Arrow RecordBatch slice exceeds child array length");
  }

  const uint64_t eff_row_off = batch_off + static_cast<uint64_t>(feat_list->offset);
  const uint64_t eff_lbl_off = batch_off + static_cast<uint64_t>(lbl_arr->offset);

  uint64_t flat_row_elems = 0;
  uint64_t total_elems = 0;
  if (__builtin_mul_overflow(eff_row_off, static_cast<uint64_t>(feature_dim), &flat_row_elems) ||
      __builtin_mul_overflow(num_rows, static_cast<uint64_t>(feature_dim), &total_elems)) {
    throw std::overflow_error("Arrow features element offset overflow");
  }
  const uint64_t eff_flat_off = flat_row_elems + static_cast<uint64_t>(feat_flat->offset);

  // Verify the underlying flat buffer actually covers [eff_flat_off, eff_flat_off + total_elems).
  // Note: In Arrow C Data Interface, a parent FixedSizeList with offset O and length L
  // indexes into child values starting at (O * D + child.offset); child.length covers
  // at least (O + L) * D elements (relative to child.offset).
  const uint64_t child_avail =
      static_cast<uint64_t>(feat_flat->offset) + static_cast<uint64_t>(feat_flat->length);
  if (eff_flat_off > child_avail || total_elems > child_avail - eff_flat_off) {
    throw std::out_of_range("Input Arrow FixedSizeList values buffer too small for slice");
  }

  if (feat_flat->n_buffers < 2 || lbl_arr->n_buffers < 2 ||
      feat_flat->buffers == nullptr || lbl_arr->buffers == nullptr) {
    throw std::invalid_argument("Input Arrow primitive arrays missing data buffer");
  }
  if (num_rows > 0 && (feat_flat->buffers[1] == nullptr || lbl_arr->buffers[1] == nullptr)) {
    throw std::invalid_argument("Input Arrow data buffer pointer is null for non-empty batch");
  }

  auto out_feat_buf = arrow::AlignedBuffer::allocate(
      static_cast<size_t>(total_elems) * sizeof(float), 64);
  if (num_rows > 0) {
    const auto* in_feat_ptr =
        static_cast<const float*>(feat_flat->buffers[1]) + eff_flat_off;
    auto* out_feat_ptr = static_cast<float*>(out_feat_buf->data());
    execute(compiled, in_feat_ptr, out_feat_ptr, static_cast<size_t>(num_rows),
            feature_dim, use_fused, out_metrics);
  } else if (out_metrics != nullptr) {
    *out_metrics = DagExecMetrics{};
  }

  auto out_lbl_buf = arrow::AlignedBuffer::allocate(
      static_cast<size_t>(num_rows) * sizeof(int64_t), 64);
  if (num_rows > 0) {
    const auto* in_lbl_ptr =
        static_cast<const int64_t*>(lbl_arr->buffers[1]) + eff_lbl_off;
    std::memcpy(out_lbl_buf->data(), in_lbl_ptr,
                static_cast<size_t>(num_rows) * sizeof(int64_t));
  }

  arrow::ScopedArrowSchema item_schema;
  arrow::make_primitive_schema("f", "item", 0, item_schema.get());
  arrow::ScopedArrowSchema feat_schema;
  arrow::make_fixed_size_list_schema("features", static_cast<int32_t>(feature_dim),
                                     item_schema.release_to_caller(), feat_schema.get());

  arrow::ScopedArrowArray out_flat_arr;
  arrow::make_primitive_array(static_cast<int64_t>(total_elems), out_feat_buf->data(),
                              out_feat_buf, out_flat_arr.get());
  arrow::ScopedArrowArray out_feat_arr;
  arrow::make_fixed_size_list_array(static_cast<int64_t>(num_rows),
                                    out_flat_arr.release_to_caller(), out_feat_arr.get());

  arrow::ScopedArrowSchema lbl_schema;
  arrow::make_primitive_schema("l", "labels", 0, lbl_schema.get());
  arrow::ScopedArrowArray out_lbl_arr;
  arrow::make_primitive_array(static_cast<int64_t>(num_rows), out_lbl_buf->data(),
                              out_lbl_buf, out_lbl_arr.get());

  std::vector<ArrowSchema> child_schemas;
  child_schemas.reserve(2);
  child_schemas.push_back(feat_schema.release_to_caller());
  child_schemas.push_back(lbl_schema.release_to_caller());
  arrow::ScopedArrowSchema struct_schema;
  arrow::make_struct_schema("", std::move(child_schemas), struct_schema.get());

  std::vector<ArrowArray> child_arrays;
  child_arrays.reserve(2);
  child_arrays.push_back(out_feat_arr.release_to_caller());
  child_arrays.push_back(out_lbl_arr.release_to_caller());
  arrow::ScopedArrowArray struct_array;
  arrow::make_struct_array(static_cast<int64_t>(num_rows), std::move(child_arrays),
                           struct_array.get());

  *out_schema = struct_schema.release_to_caller();
  *out_batch = struct_array.release_to_caller();
}

}  // namespace streamledger
