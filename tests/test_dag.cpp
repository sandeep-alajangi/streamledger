#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include "streamledger/arrow_c_abi.h"
#include "streamledger/dag_ir.hpp"
#include "streamledger/prefetch_engine.hpp"
#include "streamledger/sha256.hpp"
#include "streamledger/shard_reader.hpp"
#include "test_harness.hpp"

namespace fs = std::filesystem;

SL_TEST(sha256_fips_180_4_test_vectors) {
  // Empty string
  SL_EXPECT_EQ(
      streamledger::Sha256::hash_hex(""),
      "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  // "abc"
  SL_EXPECT_EQ(
      streamledger::Sha256::hash_hex("abc"),
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  // Two-block message
  SL_EXPECT_EQ(
      streamledger::Sha256::hash_hex(
          "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
      "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  // 1,000,000 'a' characters
  std::string million_a(1000000, 'a');
  SL_EXPECT_EQ(
      streamledger::Sha256::hash_hex(million_a),
      "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

SL_TEST(dag_ir_serialization_and_sha256_sensitivity) {
  streamledger::DagGraph g;
  g.name = "vision_preprocess";
  g.version = 1;
  g.ops = {
      streamledger::DagOp::scale(1.0F / 255.0F),
      streamledger::DagOp::offset(-0.485F),
      streamledger::DagOp::normalize(0.1F, 0.229F),
      streamledger::DagOp::clip(-3.0F, 3.0F),
      streamledger::DagOp::relu(),
  };

  const std::string h1 = g.ir_hash_sha256();
  SL_EXPECT_EQ(h1.size(), 64U);

  // JSON roundtrip produces identical SHA-256 IR hash.
  const std::string json = g.to_canonical_json();
  const auto from_json = streamledger::DagGraph::from_json(json);
  SL_EXPECT_EQ(from_json.ir_hash_sha256(), h1);

  // Binary roundtrip produces identical SHA-256 IR hash.
  const auto bin = g.to_binary();
  const auto from_bin = streamledger::DagGraph::from_binary(bin.data(), bin.size());
  SL_EXPECT_EQ(from_bin.ir_hash_sha256(), h1);

  // Mutating a single hyperparameter changes both IR hash and content+op hash.
  auto g_mut = g;
  g_mut.ops[1].param0 = -0.486F;
  SL_EXPECT_TRUE(g_mut.ir_hash_sha256() != h1);

  const std::string ds_hash = streamledger::Sha256::hash_hex("dataset_v1_shards");
  SL_EXPECT_TRUE(g.content_operator_hash(ds_hash) != g_mut.content_operator_hash(ds_hash));
}

SL_TEST(map_fusion_equivalence_and_peak_ram_savings) {
  streamledger::DagGraph g;
  g.name = "fused_chain_test";
  g.ops = {
      streamledger::DagOp::scale(0.01F),
      streamledger::DagOp::offset(-0.25F),
      streamledger::DagOp::normalize(0.15F, 0.40F),
      streamledger::DagOp::clip(-2.5F, 2.5F),
      streamledger::DagOp::relu(),
  };

  const auto compiled = streamledger::DagCompiler::compile(g, /*enable_fusion=*/true);
  SL_EXPECT_EQ(compiled.logical_graph.ops.size(), 5U);
  // All 5 elementwise ops fuse into 1 FusedChain node (Scale+Offset+Normalize
  // fold algebraically into 1 Affine op + Clip + Relu)!
  SL_EXPECT_EQ(compiled.physical_graph.ops.size(), 1U);
  SL_EXPECT_EQ(compiled.physical_graph.ops[0].kind, streamledger::OpKind::kFusedChain);
  SL_EXPECT_EQ(compiled.physical_graph.ops[0].fused_sub_ops.size(), 3U);

  constexpr size_t kRows = 2048;
  constexpr uint32_t kDim = 64;
  std::vector<float> input(kRows * kDim);
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>((static_cast<int>(i % 500) - 200)) * 0.73F;
  }
  std::vector<float> out_unfused(input.size(), 0.0F);
  std::vector<float> out_fused(input.size(), 0.0F);

  streamledger::DagExecMetrics m_unfused{};
  streamledger::DagExecMetrics m_fused{};
  streamledger::DagExecutor::execute_unfused(
      g, input.data(), out_unfused.data(), kRows, kDim, &m_unfused);
  streamledger::DagExecutor::execute_fused(
      compiled, input.data(), out_fused.data(), kRows, kDim, &m_fused);

  // Verify exact numerical equivalence (within float32 rounding).
  float max_diff = 0.0F;
  for (size_t i = 0; i < input.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(out_unfused[i] - out_fused[i]));
  }
  SL_EXPECT_TRUE(max_diff < 1e-5F);

  // Verify realistic ping-pong intermediate host RAM & DRAM pass savings:
  // Unfused allocates 4 intermediate buffers sequentially (total churn = 4 * buf_bytes)
  // holding at most 2 live simultaneously (peak = 2 * buf_bytes) across 5 memory passes.
  // Fused allocates 0 intermediate buffers (peak = 0, total = 0) in 1 memory pass!
  const uint64_t buf_bytes = static_cast<uint64_t>(input.size() * sizeof(float));
  SL_EXPECT_EQ(m_unfused.peak_intermediate_bytes, 2ULL * buf_bytes);
  SL_EXPECT_EQ(m_unfused.total_allocated_bytes, 4ULL * buf_bytes);
  SL_EXPECT_EQ(m_unfused.num_memory_passes, 5ULL);
  SL_EXPECT_EQ(m_fused.peak_intermediate_bytes, 0ULL);
  SL_EXPECT_EQ(m_fused.total_allocated_bytes, 0ULL);
  SL_EXPECT_EQ(m_fused.num_memory_passes, 1ULL);
}

SL_TEST(disjoint_consecutive_clip_fusion_exact) {
  std::vector<float> input{-10.0F, 0.0F, 0.5F, 1.0F, 2.5F, 10.0F};
  std::vector<float> out_u(input.size()), out_f(input.size());

  // Case 1: clip(0, 1) -> clip(2, 3) MUST yield 2.0 everywhere!
  {
    streamledger::DagGraph g;
    g.ops = {streamledger::DagOp::clip(0.0F, 1.0F),
             streamledger::DagOp::clip(2.0F, 3.0F)};
    auto c = streamledger::DagCompiler::compile(g, true);
    streamledger::DagExecutor::execute_unfused(g, input.data(), out_u.data(), input.size(), 1);
    streamledger::DagExecutor::execute_fused(c, input.data(), out_f.data(), input.size(), 1);
    for (size_t i = 0; i < input.size(); ++i) {
      SL_EXPECT_NEAR(out_u[i], 2.0F, 1e-6);
      SL_EXPECT_NEAR(out_f[i], 2.0F, 1e-6);
    }
  }

  // Case 2: clip(5, 6) -> clip(2, 3) MUST yield 3.0 everywhere!
  {
    streamledger::DagGraph g;
    g.ops = {streamledger::DagOp::clip(5.0F, 6.0F),
             streamledger::DagOp::clip(2.0F, 3.0F)};
    auto c = streamledger::DagCompiler::compile(g, true);
    streamledger::DagExecutor::execute_unfused(g, input.data(), out_u.data(), input.size(), 1);
    streamledger::DagExecutor::execute_fused(c, input.data(), out_f.data(), input.size(), 1);
    for (size_t i = 0; i < input.size(); ++i) {
      SL_EXPECT_NEAR(out_u[i], 3.0F, 1e-6);
      SL_EXPECT_NEAR(out_f[i], 3.0F, 1e-6);
    }
  }
}

SL_TEST(affine_clip_relu_nan_equivalence) {
  streamledger::DagGraph g;
  g.ops = {
      streamledger::DagOp::scale(2.0F),
      streamledger::DagOp::offset(1.0F),
      streamledger::DagOp::clip(-2.0F, 5.0F),
      streamledger::DagOp::relu(),
  };
  auto c = streamledger::DagCompiler::compile(g, true);

  const float nan_v = std::numeric_limits<float>::quiet_NaN();
  const float inf_v = std::numeric_limits<float>::infinity();
  std::vector<float> input{nan_v, -inf_v, inf_v, -10.0F, -0.25F, 0.0F, 1.5F, 10.0F};
  std::vector<float> out_u(input.size()), out_f(input.size());
  streamledger::DagExecutor::execute_unfused(g, input.data(), out_u.data(), input.size(), 1);
  streamledger::DagExecutor::execute_fused(c, input.data(), out_f.data(), input.size(), 1);

  for (size_t i = 0; i < input.size(); ++i) {
    SL_EXPECT_TRUE(!std::isnan(out_u[i]));
    SL_EXPECT_TRUE(!std::isnan(out_f[i]));
    SL_EXPECT_NEAR(out_u[i], out_f[i], 1e-6);
  }
  // Specifically verify NaN maps to 0.0F in both paths.
  SL_EXPECT_NEAR(out_f[0], 0.0F, 1e-6);
}

SL_TEST(dag_untrusted_json_and_binary_hardening) {
  // Trailing garbage in JSON must be rejected.
  SL_EXPECT_THROWS(streamledger::DagGraph::from_json(
      "{\"name\":\"x\",\"ops\":[],\"version\":1} trailing"));
  // Invalid binary op count must be rejected without OOM.
  std::vector<uint8_t> bad_bin = {'S', 'L', 'D', 'A', 'G', '1',
                                  1, 0, 0, 0,  // version 1
                                  0, 0, 0, 0,  // name len 0
                                  0xFF, 0xFF, 0xFF, 0x7F};  // absurd op count
  SL_EXPECT_THROWS(streamledger::DagGraph::from_binary(bad_bin.data(), bad_bin.size()));
}

SL_TEST(map_fusion_respects_rowwise_reduction_barrier) {
  streamledger::DagGraph g;
  g.name = "barrier_split_test";
  g.ops = {
      streamledger::DagOp::scale(2.0F),
      streamledger::DagOp::offset(1.0F),
      streamledger::DagOp::row_l2_norm(1e-6F),
      streamledger::DagOp::clip(-0.5F, 0.5F),
      streamledger::DagOp::log1p(),
  };

  const auto compiled = streamledger::DagCompiler::compile(g, true);
  // Physical plan: [Fused(Scale+Offset), RowL2Norm, Fused(Clip+Log1p)] = 3 stages.
  SL_EXPECT_EQ(compiled.physical_graph.ops.size(), 3U);
  SL_EXPECT_EQ(compiled.physical_graph.ops[1].kind, streamledger::OpKind::kRowL2Norm);

  constexpr size_t kRows = 128;
  constexpr uint32_t kDim = 16;
  std::vector<float> input(kRows * kDim);
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>(i % 29) - 10.0F;
  }
  std::vector<float> out_unfused(input.size());
  std::vector<float> out_fused(input.size());
  streamledger::DagExecutor::execute_unfused(g, input.data(), out_unfused.data(), kRows, kDim);
  streamledger::DagExecutor::execute_fused(compiled, input.data(), out_fused.data(), kRows, kDim);

  float max_diff = 0.0F;
  for (size_t i = 0; i < input.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(out_unfused[i] - out_fused[i]));
  }
  SL_EXPECT_TRUE(max_diff < 1e-5F);
}

SL_TEST(dag_arrow_batch_and_prefetch_worker_integration) {
  auto dir = fs::temp_directory_path() / "streamledger_test_dag";
  fs::create_directories(dir);
  auto shard_path = dir / "dag_shard.slshard";

  constexpr uint64_t kRows = 256;
  constexpr uint32_t kDim = 8;
  std::vector<float> features(kRows * kDim);
  std::vector<int64_t> labels(kRows);
  for (uint64_t r = 0; r < kRows; ++r) {
    labels[r] = static_cast<int64_t>(r);
    for (uint32_t c = 0; c < kDim; ++c) {
      features[r * kDim + c] = static_cast<float>(r + c);
    }
  }
  streamledger::ShardWriter::write_float32_shard(
      shard_path.string(), kRows, kDim, features, labels);

  streamledger::DagGraph g;
  g.name = "worker_dag";
  g.ops = {
      streamledger::DagOp::scale(0.5F),
      streamledger::DagOp::offset(-10.0F),
      streamledger::DagOp::relu(),
  };
  auto compiled = std::make_shared<streamledger::CompiledDag>(
      streamledger::DagCompiler::compile(g, true));

  SL_EXPECT_EQ(streamledger::arrow::live_arrow_buffers(), 0);
  {
    streamledger::PrefetchConfig cfg;
    cfg.shard_paths = {shard_path.string()};
    cfg.batch_size = 64;
    cfg.num_workers = 4;
    cfg.prefetch_depth = 4;
    cfg.warm_start = true;
    cfg.transform_hook = [compiled](streamledger::PrefetchedBatch& batch) {
      streamledger::arrow::ScopedArrowArray out_arr;
      streamledger::arrow::ScopedArrowSchema out_schema;
      streamledger::DagExecutor::execute_arrow_batch(
          *compiled, batch.array.get(), batch.schema.get(),
          out_arr.get(), out_schema.get(), true);
      batch.array = std::move(out_arr);
      batch.schema = std::move(out_schema);
    };

    streamledger::PrefetchEngine engine(cfg);
    uint64_t seen_rows = 0;
    while (auto b = engine.next()) {
      const auto* f = static_cast<const float*>(
          b->array.get()->children[0]->children[0]->buffers[1]);
      const auto* l = static_cast<const int64_t*>(
          b->array.get()->children[1]->buffers[1]);
      for (uint64_t r = 0; r < b->num_rows; ++r) {
        const uint64_t orig_row = seen_rows + r;
        SL_EXPECT_EQ(l[r], static_cast<int64_t>(orig_row));
        for (uint32_t c = 0; c < kDim; ++c) {
          const float expected = std::max(0.0F, static_cast<float>(orig_row + c) * 0.5F - 10.0F);
          SL_EXPECT_NEAR(f[r * kDim + c], expected, 1e-5);
        }
      }
      seen_rows += b->num_rows;
    }
    SL_EXPECT_EQ(seen_rows, kRows);
  }

  SL_EXPECT_EQ(streamledger::arrow::live_arrow_buffers(), 0);
  SL_EXPECT_EQ(streamledger::arrow::live_arrow_schemas(), 0);
  fs::remove(shard_path);
}

int main() {
  return streamledger::test::run_all_tests();
}
