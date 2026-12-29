#ifndef STREAMLEDGER_SHA256_HPP
#define STREAMLEDGER_SHA256_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace streamledger {

/// Clean-room FIPS 180-4 SHA-256 cryptographic hash implementation.
/// Used for canonical preprocessing DAG IR hashing and Merkle lineage proofs.
class Sha256 {
 public:
  using Digest = std::array<uint8_t, 32>;

  Sha256() noexcept;

  void update(const void* data, size_t len) noexcept;
  void update(std::string_view sv) noexcept { update(sv.data(), sv.size()); }

  Digest finalize() noexcept;

  static Digest hash_bytes(const void* data, size_t len) noexcept;
  static Digest hash_bytes(std::string_view sv) noexcept {
    return hash_bytes(sv.data(), sv.size());
  }

  static std::string to_hex(const Digest& digest);
  static std::string hash_hex(const void* data, size_t len) {
    return to_hex(hash_bytes(data, len));
  }
  static std::string hash_hex(std::string_view sv) {
    return to_hex(hash_bytes(sv));
  }

 private:
  void compress_block(const uint8_t block[64]) noexcept;

  uint32_t state_[8];
  uint64_t total_bytes_{0};
  uint8_t buffer_[64];
  size_t buffer_len_{0};
};

}  // namespace streamledger

#endif  // STREAMLEDGER_SHA256_HPP
