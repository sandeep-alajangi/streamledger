#ifndef STREAMLEDGER_CRC32_HPP
#define STREAMLEDGER_CRC32_HPP

#include <array>
#include <cstddef>
#include <cstdint>

namespace streamledger {

/// Clean-room IEEE 802.3 CRC-32 (polynomial 0xEDB88320, reflected).
/// Verified against canonical check value: crc32("123456789") == 0xCBF43926.
class Crc32 {
 public:
  static constexpr std::array<uint32_t, 256> make_table() noexcept {
    std::array<uint32_t, 256> table{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t crc = i;
      for (int bit = 0; bit < 8; ++bit) {
        if ((crc & 1U) != 0U) {
          crc = (crc >> 1U) ^ 0xEDB88320U;
        } else {
          crc >>= 1U;
        }
      }
      table[i] = crc;
    }
    return table;
  }

  static uint32_t update(uint32_t crc, const void* data, size_t len) noexcept {
    static constexpr auto kTable = make_table();
    const auto* bytes = static_cast<const uint8_t*>(data);
    uint32_t c = crc ^ 0xFFFFFFFFU;
    for (size_t i = 0; i < len; ++i) {
      c = kTable[(c ^ bytes[i]) & 0xFFU] ^ (c >> 8U);
    }
    return c ^ 0xFFFFFFFFU;
  }

  static uint32_t compute(const void* data, size_t len) noexcept {
    return update(0U, data, len);
  }
};

}  // namespace streamledger

#endif  // STREAMLEDGER_CRC32_HPP
