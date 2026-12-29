#ifndef STREAMLEDGER_SHARD_READER_HPP
#define STREAMLEDGER_SHARD_READER_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "streamledger/arrow_c_abi.h"

namespace streamledger {

/// Supported element data types for packed binary columnar SLSHARD files.
enum class DType : uint32_t {
  kFloat32 = 1,
  kInt64 = 2,
  kUInt8 = 3,
};

inline size_t dtype_size_bytes(DType dtype) noexcept {
  switch (dtype) {
    case DType::kFloat32:
      return sizeof(float);
    case DType::kInt64:
      return sizeof(int64_t);
    case DType::kUInt8:
      return sizeof(uint8_t);
  }
  return 0;
}

inline const char* dtype_arrow_format(DType dtype) noexcept {
  switch (dtype) {
    case DType::kFloat32:
      return "f";
    case DType::kInt64:
      return "l";
    case DType::kUInt8:
      return "C";
  }
  return "C";
}

/// On-disk 64-byte aligned header for StreamLedger packed binary shards.
///
/// Binary layout (little-endian):
///   [0 .. 80)                      ShardHeader (CRC32 over bytes [0..72))
///   [features_offset .. +bytes)    64B-aligned contiguous features [N, D]
///   [labels_offset   .. +bytes)    64B-aligned contiguous int64 labels [N]
///
/// Storing features and labels as contiguous 64-byte-aligned columns allows
/// any row slice [start, start + count) to be exported as a zero-copy Apache
/// Arrow C Data Interface Array/RecordBatch backed directly by mmap virtual
/// memory pages (zero heap copies, zero serialization).
struct alignas(8) ShardHeader {
  char magic[8];            // "SLSHARD1"
  uint32_t version;         // 1
  uint32_t flags;           // Reserved (0)
  uint64_t num_records;     // Number of rows N
  uint32_t feature_dim;     // Columns per row D (>= 1)
  uint32_t dtype;           // DType enum
  uint64_t features_offset; // 64-byte aligned byte offset in file
  uint64_t features_bytes;  // num_records * feature_dim * elem_size
  uint64_t labels_offset;   // 64-byte aligned byte offset in file
  uint64_t labels_bytes;    // num_records * sizeof(int64_t)
  uint32_t features_crc32;  // IEEE 802.3 CRC32 over features payload
  uint32_t labels_crc32;    // IEEE 802.3 CRC32 over labels payload
  uint32_t header_crc32;    // IEEE 802.3 CRC32 over bytes [0..72)
  uint32_t reserved;        // 0
};
static_assert(sizeof(ShardHeader) == 80, "ShardHeader must be exactly 80 bytes");

/// RAII read-only mmap region shared across exported Arrow buffers.
class MmapRegion {
 public:
  static std::shared_ptr<const MmapRegion> open_readonly(
      const std::string& path, bool advise_sequential = true);

  ~MmapRegion() noexcept;

  MmapRegion(const MmapRegion&) = delete;
  MmapRegion& operator=(const MmapRegion&) = delete;

  const uint8_t* data() const noexcept { return data_; }
  size_t size() const noexcept { return size_; }
  const std::string& path() const noexcept { return path_; }

 private:
  MmapRegion(std::string path, int fd, const uint8_t* data, size_t size) noexcept
      : path_(std::move(path)), fd_(fd), data_(data), size_(size) {}

  std::string path_;
  int fd_{-1};
  const uint8_t* data_{nullptr};
  size_t size_{0};
};

/// Writes a 64-byte-aligned SLSHARD1 file with IEEE 802.3 CRC32 integrity checksums.
class ShardWriter {
 public:
  static void write_shard(const std::string& path,
                          uint64_t num_records,
                          uint32_t feature_dim,
                          DType dtype,
                          const void* features_data,
                          const int64_t* labels_data);

  static void write_float32_shard(const std::string& path,
                                  uint64_t num_records,
                                  uint32_t feature_dim,
                                  std::span<const float> features,
                                  std::span<const int64_t> labels);
};

/// Zero-copy mmap reader for SLSHARD1 files exporting directly via Arrow C ABI.
class MmapShardReader {
 public:
  /// Opens and validates header CRC32 and file bounds.
  /// If `verify_payload_crc` is true, validates full features & labels CRC32.
  static std::unique_ptr<MmapShardReader> open(const std::string& path,
                                               bool verify_payload_crc = true);

  uint64_t num_records() const noexcept { return header_.num_records; }
  uint32_t feature_dim() const noexcept { return header_.feature_dim; }
  DType dtype() const noexcept { return static_cast<DType>(header_.dtype); }
  const std::string& path() const noexcept { return region_->path(); }
  const ShardHeader& header() const noexcept { return header_; }
  std::shared_ptr<const MmapRegion> region() const noexcept { return region_; }

  /// Raw virtual memory pointer into mmap for [start_row, ...).
  /// Guaranteed identical to the data buffer exported via Arrow C Data Interface.
  const void* features_ptr(uint64_t start_row) const;
  const int64_t* labels_ptr(uint64_t start_row) const;

  /// Exports flat feature elements [start_row, start_row + count) * feature_dim
  /// as a zero-copy ArrowArray + ArrowSchema.
  void export_features_arrow(uint64_t start_row,
                             uint64_t count,
                             ArrowArray* out_array,
                             ArrowSchema* out_schema) const;

  /// Exports int64 labels [start_row, start_row + count) as a zero-copy
  /// ArrowArray + ArrowSchema.
  void export_labels_arrow(uint64_t start_row,
                           uint64_t count,
                           ArrowArray* out_array,
                           ArrowSchema* out_schema) const;

  /// Exports a Struct ("+s") RecordBatch with two zero-copy columns:
  ///   - "features": FixedSizeList<dtype, feature_dim>
  ///   - "labels":   Int64
  void export_batch_arrow(uint64_t start_row,
                          uint64_t count,
                          ArrowArray* out_array,
                          ArrowSchema* out_schema) const;

 private:
  MmapShardReader(std::shared_ptr<const MmapRegion> region, ShardHeader header) noexcept
      : region_(std::move(region)), header_(header) {}

  void validate_slice(uint64_t start_row, uint64_t count) const;

  std::shared_ptr<const MmapRegion> region_;
  ShardHeader header_{};
};

/// Sample descriptor indexed in-place from a POSIX ustar WebDataset .tar shard.
struct WebDatasetSampleView {
  std::string key;           // Sample stem (e.g., "000042")
  std::string payload_ext;   // Primary payload extension (e.g., "bin", "f32", "jpg")
  uint64_t payload_offset{0};
  uint64_t payload_size{0};
  int64_t label{-1};         // Parsed from `<key>.cls` if present, else -1
};

/// Minimal clean-room POSIX ustar writer for WebDataset .tar archives.
class WebDatasetTarWriter {
 public:
  struct SampleInput {
    std::string key;
    std::string payload_ext{"bin"};
    std::vector<uint8_t> payload;
    int64_t label{-1};
  };

  static void write_tar(const std::string& path,
                        const std::vector<SampleInput>& samples);
};

/// Zero-copy mmap POSIX ustar WebDataset shard reader.
///
/// Performs a single header-only O(N) pass over 512-byte ustar headers without
/// copying payloads. Supports:
///   - Zero-copy single-sample Arrow uint8 export directly from mmap pages.
///   - Batch Arrow Struct ("+s") RecordBatch export ("key": Utf8,
///     "payload": LargeBinary, "label": Int64) packing non-contiguous tar
///     members into contiguous Arrow buffers (skipping 512B tar headers).
class WebDatasetTarReader {
 public:
  static std::unique_ptr<WebDatasetTarReader> open(const std::string& path);

  uint64_t num_samples() const noexcept { return samples_.size(); }
  const std::string& path() const noexcept { return region_->path(); }
  const WebDatasetSampleView& sample_info(uint64_t index) const;

  /// Direct zero-copy span into mmap for a single tar sample payload.
  std::span<const uint8_t> sample_payload_view(uint64_t index) const;

  /// Direct virtual address of a sample payload inside mmap.
  const void* sample_payload_ptr(uint64_t index) const;

  /// Exports a single sample's raw payload bytes as a zero-copy Arrow uint8 array.
  void export_sample_arrow(uint64_t index,
                           ArrowArray* out_array,
                           ArrowSchema* out_schema) const;

  /// Exports a batch of samples [start, start + count) as an Arrow RecordBatch
  /// ("key": Utf8, "payload": LargeBinary, "label": Int64).
  void export_batch_arrow(uint64_t start,
                          uint64_t count,
                          ArrowArray* out_array,
                          ArrowSchema* out_schema) const;

 private:
  WebDatasetTarReader(std::shared_ptr<const MmapRegion> region,
                      std::vector<WebDatasetSampleView> samples) noexcept
      : region_(std::move(region)), samples_(std::move(samples)) {}

  std::shared_ptr<const MmapRegion> region_;
  std::vector<WebDatasetSampleView> samples_;
};

}  // namespace streamledger

#endif  // STREAMLEDGER_SHARD_READER_HPP
