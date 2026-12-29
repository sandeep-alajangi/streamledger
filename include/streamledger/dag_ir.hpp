#ifndef STREAMLEDGER_DAG_IR_HPP
#define STREAMLEDGER_DAG_IR_HPP

#include <cstddef>
#include <cstdint>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

#include "streamledger/arrow_c_abi.h"

namespace streamledger {

/// Supported preprocessing operator kinds in StreamLedger's canonical DAG IR.
///
/// Design principle (Zero Training-Serving Skew):
///   Both offline Python training pipelines and online C++ serving runtimes
///   serialize and execute the exact same verified DAG IR + SHA-256 fingerprint.
enum class OpKind : uint8_t {
  kScale = 1,          // y = x * param0
  kOffset = 2,         // y = x + param0
  kNormalize = 3,      // y = (x - param0) / param1  (param0=mean, param1=std)
  kClip = 4,           // y = clamp(x, param0, param1)
  kRelu = 5,           // y = max(x, 0.0f)
  kLog1p = 6,          // y = log1pf(max(x, 0.0f))
  kAffine = 7,         // y = fma(x, param0, param1)  (compiler-folded linear op)
  kRowL2Norm = 8,      // Rowwise reduction barrier: y_ij = x_ij / max(||x_i||_2, param0)
  kFusedChain = 9,     // Compiler-emitted fused elementwise operator chain
};

const char* op_kind_name(OpKind kind) noexcept;
OpKind op_kind_from_name(std::string_view name);

inline std::ostream& operator<<(std::ostream& os, OpKind kind) {
  return os << op_kind_name(kind);
}

inline bool is_elementwise_op(OpKind kind) noexcept {
  switch (kind) {
    case OpKind::kScale:
    case OpKind::kOffset:
    case OpKind::kNormalize:
    case OpKind::kClip:
    case OpKind::kRelu:
    case OpKind::kLog1p:
    case OpKind::kAffine:
      return true;
    case OpKind::kRowL2Norm:
    case OpKind::kFusedChain:
      return false;
  }
  return false;
}

/// A single node in the logical or physical preprocessing DAG IR.
struct DagOp {
  OpKind kind{OpKind::kScale};
  float param0{0.0F};
  float param1{0.0F};
  std::vector<DagOp> fused_sub_ops;  // Populated only when kind == kFusedChain

  static DagOp scale(float factor) noexcept { return DagOp{OpKind::kScale, factor, 0.0F, {}}; }
  static DagOp offset(float bias) noexcept { return DagOp{OpKind::kOffset, bias, 0.0F, {}}; }
  static DagOp normalize(float mean, float std_dev);
  static DagOp clip(float min_val, float max_val);
  static DagOp relu() noexcept { return DagOp{OpKind::kRelu, 0.0F, 0.0F, {}}; }
  static DagOp log1p() noexcept { return DagOp{OpKind::kLog1p, 0.0F, 0.0F, {}}; }
  static DagOp affine(float scale, float bias) noexcept {
    return DagOp{OpKind::kAffine, scale, bias, {}};
  }
  static DagOp row_l2_norm(float eps = 1e-6F);
};

/// Canonical preprocessing DAG IR with deterministic JSON & binary serialization
/// and cryptographic SHA-256 content+operator hashing.
struct DagGraph {
  std::string name{"unnamed_dag"};
  uint32_t version{1};
  std::vector<DagOp> ops;

  /// Canonical JSON representation (deterministic key ordering & exact parameters).
  std::string to_canonical_json() const;
  static DagGraph from_json(std::string_view json);

  /// Compact binary serialization ("SLDAG1" magic + IEEE-754 float32 bit patterns)
  /// for sub-microsecond reload in C++ serving runtimes.
  std::vector<uint8_t> to_binary() const;
  static DagGraph from_binary(const uint8_t* data, size_t len);

  /// SHA-256 fingerprint of the canonical IR (operator kinds + exact parameters).
  std::string ir_hash_sha256() const;

  /// Cryptographic content+operator lineage hash binding dataset content hash
  /// and transform DAG hash: SHA256(dataset_content_hash + ":" + ir_hash_sha256).
  std::string content_operator_hash(std::string_view dataset_content_hash) const;
};

/// Execution telemetry for roofline & host RAM comparison (unfused vs fused).
struct DagExecMetrics {
  uint64_t num_elements{0};
  uint64_t num_memory_passes{0};
  uint64_t bytes_touched{0};
  uint64_t peak_intermediate_bytes{0};
  uint64_t total_allocated_bytes{0};
  uint64_t elapsed_ns{0};
};

/// Compiled DAG holding both logical IR and Map-Fused physical execution plan.
struct CompiledDag {
  DagGraph logical_graph;
  DagGraph physical_graph;
  std::string logical_ir_hash;
  std::string physical_ir_hash;
  bool fusion_enabled{true};
};

/// Compiler performing Map-Fusion and algebraic affine folding passes.
///
/// Optimization passes:
///   1. Algebraic Affine Folding: composes adjacent linear operators
///      (Scale, Offset, Normalize, Affine) into a single FMA `Affine(a, b)`.
///   2. Map-Fusion: merges contiguous runs of stateless elementwise operators
///      into a single `kFusedChain` stage executed in one register-resident pass
///      over cache-sized tiles — eliminating (K - 1) intermediate heap buffers
///      and reducing DRAM traffic from 8*K*N bytes to 8*N bytes!
///   3. Barrier Preservation: respects rowwise reductions (`kRowL2Norm`) as
///      fusion boundaries while fusing stages before and after each barrier.
class DagCompiler {
 public:
  static CompiledDag compile(const DagGraph& logical_graph,
                             bool enable_fusion = true);
};

/// Native C++20 DAG executor (zero Python/GIL overhead).
class DagExecutor {
 public:
  /// Executes the logical graph WITHOUT fusion, materializing an aligned
  /// intermediate buffer between every operator (baseline for RAM & speedup).
  static void execute_unfused(const DagGraph& graph,
                              const float* input,
                              float* output,
                              size_t num_rows,
                              uint32_t feature_dim,
                              DagExecMetrics* out_metrics = nullptr);

  /// Executes the compiled physical graph using Map-Fused single-pass kernels
  /// with zero intermediate heap allocations for pure elementwise chains.
  static void execute_fused(const CompiledDag& compiled,
                            const float* input,
                            float* output,
                            size_t num_rows,
                            uint32_t feature_dim,
                            DagExecMetrics* out_metrics = nullptr);

  /// Dispatches to fused or unfused execution based on `use_fused`.
  static void execute(const CompiledDag& compiled,
                      const float* input,
                      float* output,
                      size_t num_rows,
                      uint32_t feature_dim,
                      bool use_fused = true,
                      DagExecMetrics* out_metrics = nullptr);

  /// Transforms an Arrow Struct RecordBatch ("features": FixedSizeList<f32, D>,
  /// "labels": Int64) into a freshly exported Arrow RecordBatch.
  static void execute_arrow_batch(const CompiledDag& compiled,
                                  const ArrowArray* in_batch,
                                  const ArrowSchema* in_schema,
                                  ArrowArray* out_batch,
                                  ArrowSchema* out_schema,
                                  bool use_fused = true,
                                  DagExecMetrics* out_metrics = nullptr);
};

}  // namespace streamledger

#endif  // STREAMLEDGER_DAG_IR_HPP
