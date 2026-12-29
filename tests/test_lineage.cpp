#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "streamledger/dag_ir.hpp"
#include "streamledger/lineage_client.hpp"
#include "streamledger/sha256.hpp"
#include "test_harness.hpp"

namespace {

std::string unique_sock_path(const std::string& tag) {
  return "/tmp/sl_" + tag + "_" + std::to_string(static_cast<long>(::getpid())) + ".sock";
}

}  // namespace

SL_TEST(spsc_ring_buffer_concurrent_integrity) {
  constexpr uint64_t kCount = 50000;
  streamledger::SpscRingBuffer<uint64_t> ring(256);

  std::thread producer([&]() {
    for (uint64_t i = 1; i <= kCount; ++i) {
      uint64_t v = i;
      while (!ring.try_push(std::move(v))) {
        v = i;
        std::this_thread::yield();
      }
    }
  });

  uint64_t received = 0;
  uint64_t expected_next = 1;
  while (received < kCount) {
    uint64_t v = 0;
    if (ring.try_pop(v)) {
      SL_EXPECT_EQ(v, expected_next);
      ++expected_next;
      ++received;
    } else {
      std::this_thread::yield();
    }
  }
  producer.join();
  SL_EXPECT_EQ(received, kCount);
}

SL_TEST(uds_collector_1000x_iterator_init_dedup_and_merkle_graph) {
  const std::string sock = unique_sock_path("uds_dedup");
  streamledger::LineageCollectorServer collector(sock);
  collector.start();

  // Build a real compiled preprocessing DAG for end-to-end lineage binding.
  streamledger::DagGraph dag;
  dag.name = "prod_norm_dag";
  dag.ops = {
      streamledger::DagOp::scale(1.0F / 255.0F),
      streamledger::DagOp::normalize(0.45F, 0.22F),
      streamledger::DagOp::clip(-3.0F, 3.0F),
  };
  const auto compiled = streamledger::DagCompiler::compile(dag, true);

  constexpr size_t kNumShards = 16;
  constexpr size_t kReadsPerShard = 1000;  // 16,000 total worker batch reads
  std::vector<streamledger::ShardManifest> manifests;
  manifests.reserve(kNumShards);
  for (size_t s = 0; s < kNumShards; ++s) {
    manifests.push_back(streamledger::ShardManifest{
        "shard_" + std::to_string(1000 + s),
        65536ULL,
        static_cast<uint32_t>(0xA1B20000U + s),
    });
  }

  streamledger::LineageClient client(sock, "job_train_42", "disp_rank0");

  // 1. Iterator-init registration: emits 1 RPC event per shard (16 events total).
  const size_t reg_count = client.register_iterator_init(
      "imagenet_packed_v1", manifests,
      compiled.logical_ir_hash, compiled.physical_ir_hash);
  SL_EXPECT_EQ(reg_count, kNumShards);

  // Re-registering the exact same shards (e.g. second worker/epoch) emits 0 RPCs!
  const size_t dup_reg = client.register_iterator_init(
      "imagenet_packed_v1", manifests,
      compiled.logical_ir_hash, compiled.physical_ir_hash);
  SL_EXPECT_EQ(dup_reg, 0U);

  // 2. Simulate 4 parallel workers performing 1,000 batch reads per shard (16,000 reads).
  std::vector<std::thread> workers;
  for (size_t w = 0; w < 4; ++w) {
    workers.emplace_back([&, w]() {
      for (size_t s = w; s < kNumShards; s += 4) {
        for (size_t r = 0; r < kReadsPerShard; ++r) {
          client.record_worker_batch_read(manifests[s].shard_id,
                                          compiled.logical_ir_hash);
        }
      }
    });
  }
  for (auto& t : workers) t.join();

  const auto pre_ckpt_stats = client.stats();
  SL_EXPECT_EQ(pre_ckpt_stats.total_worker_reads, kNumShards * kReadsPerShard);
  SL_EXPECT_EQ(pre_ckpt_stats.emitted_rpc_events, kNumShards);
  SL_EXPECT_EQ(pre_ckpt_stats.deduplicated_reads, kNumShards * kReadsPerShard);
  // Exact 1,000x RPC deduplication ratio!
  SL_EXPECT_NEAR(pre_ckpt_stats.dedup_ratio, 1000.0, 1e-6);

  // 3. Emit checkpoint edge and flush deterministically to the UDS collector.
  const std::string ckpt_hash = streamledger::Sha256::hash_hex("ckpt_step_16000");
  SL_EXPECT_TRUE(client.record_checkpoint(
      "imagenet_packed_v1", compiled.logical_ir_hash, compiled.physical_ir_hash,
      "ckpt_step_16000", ckpt_hash, 16000ULL));

  client.flush();
  client.shutdown();

  SL_EXPECT_EQ(collector.unique_shard_registrations(), kNumShards);
  SL_EXPECT_EQ(collector.total_checkpoint_events(), 1U);

  // 4. Build & verify cryptographic Merkle-rooted LineageGraph.
  auto graph_opt = collector.build_job_lineage("job_train_42");
  SL_EXPECT_TRUE(graph_opt.has_value());
  auto graph = *graph_opt;

  std::string err;
  SL_EXPECT_TRUE(streamledger::MerkleLineage::verify_graph(graph, &err));
  SL_EXPECT_EQ(graph.shards.size(), kNumShards);
  SL_EXPECT_EQ(graph.dag_logical_hash, compiled.logical_ir_hash);
  SL_EXPECT_EQ(graph.checkpoint_id, "ckpt_step_16000");

  // 5. Verify O(log S) Merkle inclusion proof for every shard.
  for (size_t i = 0; i < graph.shard_leaf_hashes.size(); ++i) {
    auto proof = streamledger::MerkleLineage::generate_proof(
        graph.shard_leaf_hashes, i);
    SL_EXPECT_TRUE(streamledger::MerkleLineage::verify_proof(
        proof, graph.dataset_merkle_root));
  }

  // 6. Tamper detection tests: mutating shard CRC, DAG hash, or checkpoint ID
  //    MUST fail cryptographic verification!
  {
    auto tampered_shard = graph;
    tampered_shard.shards[3].content_crc32 ^= 0x1U;
    SL_EXPECT_TRUE(!streamledger::MerkleLineage::verify_graph(tampered_shard, &err));
  }
  {
    auto tampered_dag = graph;
    tampered_dag.dag_logical_hash[0] =
        (tampered_dag.dag_logical_hash[0] == '0') ? '1' : '0';
    SL_EXPECT_TRUE(!streamledger::MerkleLineage::verify_graph(tampered_dag, &err));
  }
  {
    auto tampered_ckpt = graph;
    tampered_ckpt.checkpoint_batches_consumed += 1;
    SL_EXPECT_TRUE(!streamledger::MerkleLineage::verify_graph(tampered_ckpt, &err));
  }
  {
    auto proof = streamledger::MerkleLineage::generate_proof(
        graph.shard_leaf_hashes, 5);
    proof.leaf_hash[0] = (proof.leaf_hash[0] == 'a') ? 'b' : 'a';
    SL_EXPECT_TRUE(!streamledger::MerkleLineage::verify_proof(
        proof, graph.dataset_merkle_root));
  }

  collector.stop();
}

SL_TEST(three_phase_combiner_exact_equivalence_and_dedup) {
  // 200,000 raw worker events collapsing to 500 unique (job, shard, dag) edges (400x dedup).
  // Fast enough to pass cleanly under ASan & TSan while stressing all 3 phases.
  constexpr size_t kEvents = 200000;
  const auto events = streamledger::LineageBatchCombiner::generate_synthetic_events(
      kEvents, /*num_jobs=*/5, /*shards_per_job=*/50, /*dags_per_job=*/2, /*seed=*/77);

  streamledger::CombinerProfile naive_prof{};
  streamledger::CombinerProfile fast_prof{};

  const auto naive_out =
      streamledger::LineageBatchCombiner::combine_naive(events, &naive_prof);
  const auto fast_out =
      streamledger::LineageBatchCombiner::combine_three_phase(
          events, /*num_threads=*/4, /*num_partitions=*/32, &fast_prof);

  // Bit-exact equivalence across every single edge & aggregate field!
  SL_EXPECT_EQ(fast_out.size(), naive_out.size());
  SL_EXPECT_EQ(fast_out.size(), 500U);
  for (size_t i = 0; i < naive_out.size(); ++i) {
    SL_EXPECT_TRUE(fast_out[i] == naive_out[i]);
  }

  uint64_t total_reads = 0;
  for (const auto& e : fast_out) {
    total_reads += e.read_count;
  }
  SL_EXPECT_EQ(total_reads, kEvents);

  // Verify Phase 1 pre-dedup dramatically reduced shuffled volume.
  SL_EXPECT_TRUE(fast_prof.post_phase1_entries < kEvents / 50);
  SL_EXPECT_NEAR(fast_prof.dedup_ratio, 400.0, 1e-6);
}

SL_TEST(uds_collector_stop_does_not_deadlock_on_idle_client) {
  const std::string sock = unique_sock_path("idle_cli");
  streamledger::LineageCollectorServer collector(sock);
  collector.start();

  auto connect_raw = [&]() -> int {
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    SL_EXPECT_TRUE(fd >= 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, sock.c_str(), sizeof(addr.sun_path) - 1);
    SL_EXPECT_EQ(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
    return fd;
  };

  // Client 1: completely idle connection (sends nothing).
  const int idle_fd = connect_raw();
  // Client 2: partial frame header (sends only 2 of 4 length bytes).
  const int partial_fd = connect_raw();
  const uint8_t two_bytes[2] = {0x10, 0x00};
  SL_EXPECT_EQ(::send(partial_fd, two_bytes, 2, 0), 2);

  // Client 3: legitimate LineageClient must STILL succeed concurrently!
  {
    streamledger::LineageClient client(sock, "job_concurrent", "disp_0");
    std::vector<streamledger::ShardManifest> manifests{{"shard_a", 100, 0x1234U}};
    const std::string dag_h = streamledger::Sha256::hash_hex("dag_concurrent");
    SL_EXPECT_EQ(client.register_iterator_init("ds_c", manifests, dag_h, dag_h), 1U);
    client.flush();
    const auto st = client.stats();
    SL_EXPECT_EQ(st.flushed_events, 1U);
    SL_EXPECT_EQ(st.failed_send_events, 0U);
    client.shutdown();
  }
  SL_EXPECT_EQ(collector.unique_shard_registrations(), 1U);

  // Stopping server while idle_fd and partial_fd are still open MUST NOT deadlock!
  const auto t0 = std::chrono::steady_clock::now();
  collector.stop();
  const auto stop_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
  SL_EXPECT_TRUE(stop_ms < 500.0);

  ::close(idle_fd);
  ::close(partial_fd);
}

SL_TEST(merkle_odd_leaf_promotion_and_offline_failed_send_accounting) {
  // Odd-leaf promotion: [A, B, C] MUST NOT equal [A, B, C, C] (prevents second-preimage).
  const std::string a = streamledger::Sha256::hash_hex("leaf_a");
  const std::string b = streamledger::Sha256::hash_hex("leaf_b");
  const std::string c = streamledger::Sha256::hash_hex("leaf_c");
  const std::string root3 = streamledger::MerkleLineage::compute_merkle_root({a, b, c});
  const std::string root4 = streamledger::MerkleLineage::compute_merkle_root({a, b, c, c});
  SL_EXPECT_TRUE(root3 != root4);

  // Every leaf in odd-sized tree (3 and 5 leaves) has a valid inclusion proof.
  for (size_t i = 0; i < 3; ++i) {
    auto proof = streamledger::MerkleLineage::generate_proof({a, b, c}, i);
    SL_EXPECT_TRUE(streamledger::MerkleLineage::verify_proof(proof, root3));
  }
  const std::string d = streamledger::Sha256::hash_hex("leaf_d");
  const std::string e = streamledger::Sha256::hash_hex("leaf_e");
  const std::vector<std::string> five{a, b, c, d, e};
  const std::string root5 = streamledger::MerkleLineage::compute_merkle_root(five);
  for (size_t i = 0; i < 5; ++i) {
    auto proof = streamledger::MerkleLineage::generate_proof(five, i);
    SL_EXPECT_TRUE(streamledger::MerkleLineage::verify_proof(proof, root5));
  }

  // Offline collector: client accurately reports failed_send_events (never fake flushed!).
  {
    streamledger::LineageClient offline_client("/tmp/sl_nonexistent_collector.sock",
                                               "job_off", "disp_0");
    std::vector<streamledger::ShardManifest> m{{"s0", 10, 1U}};
    offline_client.register_iterator_init("ds", m, "dag1", "dag1");
    offline_client.flush();
    const auto st = offline_client.stats();
    SL_EXPECT_EQ(st.flushed_events, 0U);
    SL_EXPECT_EQ(st.failed_send_events, 1U);
    offline_client.shutdown();
  }
}

int main() {
  return streamledger::test::run_all_tests();
}
