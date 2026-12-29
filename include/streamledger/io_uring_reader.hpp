#ifndef STREAMLEDGER_IO_URING_READER_HPP
#define STREAMLEDGER_IO_URING_READER_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "streamledger/arrow_c_abi.h"
#include "streamledger/shard_reader.hpp"

namespace streamledger {

/// Direct-I/O alignment requirement (4 KiB filesystem/NVMe block boundary).
inline constexpr size_t kDirectIoAlign = 4096;

/// Runtime selection policy for async file reads.
enum class IoUringMode : uint32_t {
  kAuto = 0,        // Use native Linux io_uring if permitted, else POSIX pread fallback
  kIoUringOnly = 1, // Require native Linux io_uring (throw if unavailable)
  kPosixPread = 2,  // Force POSIX pread fallback (for A/B benchmarking & testing)
};

/// Result of probing runtime kernel support for Linux io_uring.
struct IoUringProbeResult {
  bool supported{false};
  int err_no{0};
  std::string reason;
};

/// Single asynchronous read request submitted in a batch.
struct AsyncReadRequest {
  uint64_t offset{0};
  size_t length{0};
  void* dst{nullptr};
};

/// Completion result for one `AsyncReadRequest`.
struct AsyncReadResult {
  size_t bytes_read{0};
  int err_no{0};
};

/// Runtime telemetry counters for `IoUringAsyncReader`.
struct IoUringStats {
  uint64_t batches_submitted{0};
  uint64_t ops_submitted{0};
  uint64_t ops_completed{0};
  uint64_t bytes_read{0};
  uint64_t enter_syscalls{0};
  uint64_t aligned_zero_bounce_ops{0};
  uint64_t bounce_buffered_ops{0};
  bool using_io_uring{false};
  bool direct_io_active{false};
};

/// 4 KiB-aligned RAII buffer suitable for zero-bounce Linux `O_DIRECT` I/O.
class AlignedDirectBuffer {
 public:
  explicit AlignedDirectBuffer(size_t num_bytes, size_t alignment = kDirectIoAlign);
  ~AlignedDirectBuffer() noexcept;

  AlignedDirectBuffer(const AlignedDirectBuffer&) = delete;
  AlignedDirectBuffer& operator=(const AlignedDirectBuffer&) = delete;
  AlignedDirectBuffer(AlignedDirectBuffer&& other) noexcept;
  AlignedDirectBuffer& operator=(AlignedDirectBuffer&& other) noexcept;

  void* data() noexcept { return data_; }
  const void* data() const noexcept { return data_; }
  size_t size() const noexcept { return size_; }
  size_t capacity() const noexcept { return capacity_; }

 private:
  void* data_{nullptr};
  size_t size_{0};
  size_t capacity_{0};
};

/// High-throughput Linux `io_uring` asynchronous direct-I/O file reader with
/// automatic graceful fallback to POSIX `pread`.
///
/// Key design properties:
///   - Zero external library dependencies: uses direct Linux kernel syscalls
///     (`__NR_io_uring_setup`, `__NR_io_uring_enter`) over `<linux/io_uring.h>`.
///   - Batched SQE submission (`IORING_OP_READ`) + CQE reaping in a single
///     `io_uring_enter` syscall per batch.
///   - Optional `O_DIRECT` bypass of the OS page cache with automatic 4 KiB
///     alignment handling (zero-bounce when `(offset, length, dst)` are 4 KiB
///     aligned; aligned bounce buffer otherwise) and graceful fallback if the
///     underlying filesystem rejects `O_DIRECT`.
///   - Automatic graceful fallback to POSIX `pread` on macOS or Linux sandboxes
///     where `io_uring_setup` is disabled by seccomp (`EPERM`/`EACCES`/`ENOSYS`).
///   - Thread-per-ring ownership model: each worker thread owns its own
///     `IoUringAsyncReader` instance with zero cross-thread lock contention.
class IoUringAsyncReader {
 public:
  /// Probes whether native Linux `io_uring` syscalls are permitted at runtime.
  static IoUringProbeResult probe_kernel_support() noexcept;

  /// Opens `path` for batched async reads using the requested mode and direct-I/O flag.
  static std::unique_ptr<IoUringAsyncReader> open(
      const std::string& path,
      uint32_t queue_depth = 32,
      bool use_direct_io = true,
      IoUringMode mode = IoUringMode::kAuto);

  ~IoUringAsyncReader() noexcept;

  IoUringAsyncReader(const IoUringAsyncReader&) = delete;
  IoUringAsyncReader& operator=(const IoUringAsyncReader&) = delete;

  /// Executes a batch of read requests, submitting up to `queue_depth` SQEs per
  /// `io_uring_enter` call (or using POSIX `pread` when in fallback mode).
  /// Returns one `AsyncReadResult` per request in matching index order.
  std::vector<AsyncReadResult> read_batch(std::span<const AsyncReadRequest> requests);

  /// Convenience single-range read returning exact bytes read (throws on I/O error).
  size_t read_exact(uint64_t offset, void* dst, size_t length);

  const std::string& path() const noexcept { return path_; }
  uint64_t file_size() const noexcept { return file_size_; }
  uint32_t queue_depth() const noexcept { return queue_depth_; }
  bool using_io_uring() const noexcept { return using_io_uring_; }
  bool direct_io_active() const noexcept { return direct_io_active_; }
  const std::string& fallback_reason() const noexcept { return fallback_reason_; }
  IoUringStats stats() const noexcept { return stats_; }

 private:
  struct Impl;
  explicit IoUringAsyncReader(std::unique_ptr<Impl> impl);

  size_t submit_raw_batch(std::span<const AsyncReadRequest> requests,
                          std::vector<AsyncReadResult>& results);
  size_t submit_io_uring_batch(std::span<const AsyncReadRequest> requests,
                               std::vector<AsyncReadResult>& results);
  size_t submit_pread_batch(std::span<const AsyncReadRequest> requests,
                            std::vector<AsyncReadResult>& results);

  std::unique_ptr<Impl> impl_;
  std::string path_;
  int fd_{-1};
  uint64_t file_size_{0};
  uint32_t queue_depth_{32};
  bool using_io_uring_{false};
  bool direct_io_active_{false};
  std::string fallback_reason_;
  IoUringStats stats_{};
};

/// `SLSHARD1` reader backed by `IoUringAsyncReader` (batched `IORING_OP_READ` +
/// optional `O_DIRECT`) exporting batches directly over the Apache Arrow C ABI.
///
/// For every batch slice `[start_row, start_row + count)`, submits BOTH the
/// features read and labels read as a single 2-SQE `io_uring` batch into
/// 64B/4096B-aligned `arrow::AlignedBuffer`s.
class IoUringShardReader {
 public:
  static std::unique_ptr<IoUringShardReader> open(
      const std::string& path,
      bool verify_payload_crc = false,
      bool use_direct_io = true,
      uint32_t queue_depth = 32,
      IoUringMode mode = IoUringMode::kAuto);

  uint64_t num_records() const noexcept { return header_.num_records; }
  uint32_t feature_dim() const noexcept { return header_.feature_dim; }
  DType dtype() const noexcept { return static_cast<DType>(header_.dtype); }
  const std::string& path() const noexcept { return reader_->path(); }
  const ShardHeader& header() const noexcept { return header_; }
  bool using_io_uring() const noexcept { return reader_->using_io_uring(); }
  bool direct_io_active() const noexcept { return reader_->direct_io_active(); }
  IoUringStats stats() const noexcept { return reader_->stats(); }

  /// Reads `[start_row, start_row + count)` via batched async I/O and exports an
  /// Arrow Struct RecordBatch ("features": FixedSizeList<dtype, D>, "labels": Int64).
  void export_batch_arrow(uint64_t start_row,
                          uint64_t count,
                          ArrowArray* out_array,
                          ArrowSchema* out_schema);

 private:
  IoUringShardReader(std::unique_ptr<IoUringAsyncReader> reader,
                     ShardHeader header) noexcept
      : reader_(std::move(reader)), header_(header) {}

  void validate_slice(uint64_t start_row, uint64_t count) const;

  std::unique_ptr<IoUringAsyncReader> reader_;
  ShardHeader header_{};
};

}  // namespace streamledger

#endif  // STREAMLEDGER_IO_URING_READER_HPP
