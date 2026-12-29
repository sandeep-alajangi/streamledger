#include <csignal>
#include <atomic>
#include <chrono>
#include <iostream>
#include <string>
#include <thread>

#include "streamledger/lineage_client.hpp"

namespace {
std::atomic<bool> g_shutdown{false};
void handle_signal(int) {
  g_shutdown.store(true, std::memory_order_release);
}
}  // namespace

int main(int argc, char** argv) {
  const std::string sock_path =
      (argc > 1) ? std::string(argv[1]) : "/tmp/streamledger_lineage.sock";
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);

  try {
    streamledger::LineageCollectorServer server(sock_path);
    server.start();
    std::cout << "[streamledger_lineage_daemon] listening on " << sock_path << std::endl;
    while (!g_shutdown.load(std::memory_order_acquire)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    server.stop();
    std::cout << "[streamledger_lineage_daemon] stopped cleanly (frames="
              << server.received_frames()
              << ", unique_shards=" << server.unique_shard_registrations()
              << ", checkpoints=" << server.total_checkpoint_events() << ")\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[streamledger_lineage_daemon] error: " << e.what() << "\n";
    return 1;
  }
}
