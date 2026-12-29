#include "streamledger/io_uring_reader.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__linux__)
#include <linux/io_uring.h>
#include <sys/syscall.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "streamledger/crc32.hpp"

namespace streamledger {

namespace {

constexpr char kShardMagic[8] = {'S', 'L', 'S', 'H', 'A', 'R', 'D', '1'};
constexpr uint32_t kShardVersion = 1;
constexpr uint64_t kSectionAlign = 64;

uint64_t align_down_u64(uint64_t value, uint64_t alignment) noexcept {
  return value & ~(alignment - 1);
}

uint64_t align_up_u64(uint64_t value, uint64_t alignment) noexcept {
  return (value + alignment - 1) & ~(alignment - 1);
}

size_t align_up_size(size_t value, size_t alignment) noexcept {
  return (value + alignment - 1) & ~(alignment - 1);
}

uint32_t next_pow2_u32(uint32_t v) noexcept {
  uint32_t p = 1;
  while (p < v && p < (1U << 15U)) {
    p <<= 1U;
  }
  return p;
}

#if defined(__linux__)
int sys_io_uring_setup(unsigned entries, struct io_uring_params* params) noexcept {
  return static_cast<int>(::syscall(__NR_io_uring_setup, entries, params));
}

int sys_io_uring_enter(int ring_fd,
                       unsigned to_submit,
                       unsigned min_complete,
                       unsigned flags) noexcept {
  return static_cast<int>(
      ::syscall(__NR_io_uring_enter, ring_fd, to_submit, min_complete, flags, nullptr, 0));
}
#endif

}  // namespace

// ============================================================================
// AlignedDirectBuffer
// ============================================================================

AlignedDirectBuffer::AlignedDirectBuffer(size_t num_bytes, size_t alignment)
    : size_(num_bytes) {
  const size_t eff_align = std::max<size_t>(alignment, sizeof(void*));
  const size_t alloc_bytes = std::max<size_t>(eff_align, align_up_size(num_bytes, eff_align));
  void* ptr = nullptr;
  const int rc = ::posix_memalign(&ptr, eff_align, alloc_bytes);
  if (rc != 0 || ptr == nullptr) {
    throw std::bad_alloc();
  }
  data_ = ptr;
  capacity_ = alloc_bytes;
}

AlignedDirectBuffer::~AlignedDirectBuffer() noexcept {
  if (data_ != nullptr) {
    std::free(data_);
    data_ = nullptr;
    size_ = 0;
    capacity_ = 0;
  }
}

AlignedDirectBuffer::AlignedDirectBuffer(AlignedDirectBuffer&& other) noexcept
    : data_(other.data_), size_(other.size_), capacity_(other.capacity_) {
  other.data_ = nullptr;
  other.size_ = 0;
  other.capacity_ = 0;
}

AlignedDirectBuffer& AlignedDirectBuffer::operator=(AlignedDirectBuffer&& other) noexcept {
  if (this != &other) {
    if (data_ != nullptr) {
      std::free(data_);
    }
    data_ = other.data_;
    size_ = other.size_;
    capacity_ = other.capacity_;
    other.data_ = nullptr;
    other.size_ = 0;
    other.capacity_ = 0;
  }
  return *this;
}

// ============================================================================
// IoUringAsyncReader::Impl
// ============================================================================

struct IoUringAsyncReader::Impl {
#if defined(__linux__)
  int ring_fd{-1};
  void* sq_ring_ptr{nullptr};
  size_t sq_ring_size{0};
  void* cq_ring_ptr{nullptr};
  size_t cq_ring_size{0};
  bool single_mmap{false};
  struct io_uring_sqe* sqes{nullptr};
  size_t sqes_size{0};

  uint32_t* sq_head{nullptr};
  uint32_t* sq_tail{nullptr};
  uint32_t* sq_ring_mask{nullptr};
  uint32_t* sq_ring_entries{nullptr};
  uint32_t* sq_array{nullptr};

  uint32_t* cq_head{nullptr};
  uint32_t* cq_tail{nullptr};
  uint32_t* cq_ring_mask{nullptr};
  uint32_t* cq_ring_entries{nullptr};
  struct io_uring_cqe* cqes{nullptr};

  uint32_t sq_entries{0};

  ~Impl() noexcept { teardown(); }

  void teardown() noexcept {
    if (sqes != nullptr && sqes_size > 0) {
      ::munmap(sqes, sqes_size);
      sqes = nullptr;
      sqes_size = 0;
    }
    if (!single_mmap && cq_ring_ptr != nullptr && cq_ring_size > 0) {
      ::munmap(cq_ring_ptr, cq_ring_size);
      cq_ring_ptr = nullptr;
      cq_ring_size = 0;
    }
    if (sq_ring_ptr != nullptr && sq_ring_size > 0) {
      ::munmap(sq_ring_ptr, sq_ring_size);
      sq_ring_ptr = nullptr;
      sq_ring_size = 0;
    }
    cq_ring_ptr = nullptr;
    if (ring_fd >= 0) {
      ::close(ring_fd);
      ring_fd = -1;
    }
  }

  bool init(uint32_t entries, int& out_errno, std::string& out_reason) noexcept {
    struct io_uring_params params {};
    const int fd = sys_io_uring_setup(entries, &params);
    if (fd < 0) {
      out_errno = errno;
      out_reason = std::string("io_uring_setup failed: ") + std::strerror(out_errno);
      return false;
    }
    ring_fd = fd;
    sq_entries = params.sq_entries;

    size_t sring_sz =
        params.sq_off.array + static_cast<size_t>(params.sq_entries) * sizeof(uint32_t);
    size_t cring_sz =
        params.cq_off.cqes + static_cast<size_t>(params.cq_entries) * sizeof(struct io_uring_cqe);

    single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
    if (single_mmap) {
      if (cring_sz > sring_sz) {
        sring_sz = cring_sz;
      }
      cring_sz = sring_sz;
    }

    void* sq_ptr = ::mmap(nullptr, sring_sz, PROT_READ | PROT_WRITE,
                          MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
    if (sq_ptr == MAP_FAILED) {
      out_errno = errno;
      out_reason = std::string("mmap(IORING_OFF_SQ_RING) failed: ") + std::strerror(out_errno);
      teardown();
      return false;
    }
    sq_ring_ptr = sq_ptr;
    sq_ring_size = sring_sz;

    if (single_mmap) {
      cq_ring_ptr = sq_ptr;
      cq_ring_size = sring_sz;
    } else {
      void* cq_ptr = ::mmap(nullptr, cring_sz, PROT_READ | PROT_WRITE,
                            MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
      if (cq_ptr == MAP_FAILED) {
        out_errno = errno;
        out_reason = std::string("mmap(IORING_OFF_CQ_RING) failed: ") + std::strerror(out_errno);
        teardown();
        return false;
      }
      cq_ring_ptr = cq_ptr;
      cq_ring_size = cring_sz;
    }

    sqes_size = static_cast<size_t>(params.sq_entries) * sizeof(struct io_uring_sqe);
    void* sqe_ptr = ::mmap(nullptr, sqes_size, PROT_READ | PROT_WRITE,
                           MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
    if (sqe_ptr == MAP_FAILED) {
      out_errno = errno;
      out_reason = std::string("mmap(IORING_OFF_SQES) failed: ") + std::strerror(out_errno);
      sqes = nullptr;
      sqes_size = 0;
      teardown();
      return false;
    }
    sqes = static_cast<struct io_uring_sqe*>(sqe_ptr);

    auto* sq_bytes = static_cast<uint8_t*>(sq_ring_ptr);
    auto* cq_bytes = static_cast<uint8_t*>(cq_ring_ptr);

    sq_head = reinterpret_cast<uint32_t*>(sq_bytes + params.sq_off.head);
    sq_tail = reinterpret_cast<uint32_t*>(sq_bytes + params.sq_off.tail);
    sq_ring_mask = reinterpret_cast<uint32_t*>(sq_bytes + params.sq_off.ring_mask);
    sq_ring_entries = reinterpret_cast<uint32_t*>(sq_bytes + params.sq_off.ring_entries);
    sq_array = reinterpret_cast<uint32_t*>(sq_bytes + params.sq_off.array);

    cq_head = reinterpret_cast<uint32_t*>(cq_bytes + params.cq_off.head);
    cq_tail = reinterpret_cast<uint32_t*>(cq_bytes + params.cq_off.tail);
    cq_ring_mask = reinterpret_cast<uint32_t*>(cq_bytes + params.cq_off.ring_mask);
    cq_ring_entries = reinterpret_cast<uint32_t*>(cq_bytes + params.cq_off.ring_entries);
    cqes = reinterpret_cast<struct io_uring_cqe*>(cq_bytes + params.cq_off.cqes);

    out_errno = 0;
    out_reason.clear();
    return true;
  }
#endif
};

// ============================================================================
// IoUringAsyncReader
// ============================================================================

IoUringProbeResult IoUringAsyncReader::probe_kernel_support() noexcept {
  IoUringProbeResult res{};
#if defined(__linux__)
  struct io_uring_params params {};
  const int fd = sys_io_uring_setup(8, &params);
  if (fd >= 0) {
    ::close(fd);
    res.supported = true;
    res.err_no = 0;
    res.reason = "Linux io_uring native kernel support verified";
    return res;
  }
  res.supported = false;
  res.err_no = errno;
  res.reason = std::string("io_uring_setup unavailable (") + std::strerror(res.err_no) +
               "); falling back to POSIX pread";
  return res;
#else
  res.supported = false;
  res.err_no = ENOSYS;
  res.reason = "io_uring is Linux-only; using POSIX pread fallback";
  return res;
#endif
}

IoUringAsyncReader::IoUringAsyncReader(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

IoUringAsyncReader::~IoUringAsyncReader() noexcept {
  impl_.reset();
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

std::unique_ptr<IoUringAsyncReader> IoUringAsyncReader::open(
    const std::string& path,
    uint32_t queue_depth,
    bool use_direct_io,
    IoUringMode mode) {
  const uint32_t qd = next_pow2_u32(std::max<uint32_t>(2, queue_depth));

  int fd = -1;
  bool direct_active = false;
#if defined(__linux__) && defined(O_DIRECT)
  if (use_direct_io) {
    fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd >= 0) {
      direct_active = true;
    } else if (errno == EINVAL || errno == EOPNOTSUPP) {
      // Filesystem (e.g. tmpfs) does not support O_DIRECT; fall back to buffered fd.
      fd = ::open(path.c_str(), O_RDONLY);
    }
  } else {
    fd = ::open(path.c_str(), O_RDONLY);
  }
#else
  fd = ::open(path.c_str(), O_RDONLY);
#if defined(F_NOCACHE)
  if (fd >= 0 && use_direct_io) {
    if (::fcntl(fd, F_NOCACHE, 1) == 0) {
      direct_active = true;
    }
  }
#else
  (void)use_direct_io;
#endif
#endif

  if (fd < 0) {
    throw std::runtime_error("IoUringAsyncReader failed to open '" + path +
                             "': " + std::strerror(errno));
  }

  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    const int err = errno;
    ::close(fd);
    throw std::runtime_error("fstat failed on '" + path + "': " + std::strerror(err));
  }
  if (st.st_size < 0) {
    ::close(fd);
    throw std::runtime_error("Invalid file size for '" + path + "'");
  }

  auto impl = std::make_unique<Impl>();
  bool using_uring = false;
  std::string fallback_reason;

  if (mode != IoUringMode::kPosixPread) {
#if defined(__linux__)
    int init_err = 0;
    if (impl->init(qd, init_err, fallback_reason)) {
      using_uring = true;
    } else if (mode == IoUringMode::kIoUringOnly) {
      ::close(fd);
      throw std::runtime_error("IoUringMode::kIoUringOnly requested but " + fallback_reason);
    }
#else
    fallback_reason = "io_uring is Linux-only; using POSIX pread fallback";
    if (mode == IoUringMode::kIoUringOnly) {
      ::close(fd);
      throw std::runtime_error(fallback_reason);
    }
#endif
  } else {
    fallback_reason = "POSIX pread explicitly requested via IoUringMode::kPosixPread";
  }

  std::unique_ptr<IoUringAsyncReader> reader(new IoUringAsyncReader(std::move(impl)));
  reader->path_ = path;
  reader->fd_ = fd;
  reader->file_size_ = static_cast<uint64_t>(st.st_size);
  reader->queue_depth_ = qd;
  reader->using_io_uring_ = using_uring;
  reader->direct_io_active_ = direct_active;
  reader->fallback_reason_ = std::move(fallback_reason);
  reader->stats_.using_io_uring = using_uring;
  reader->stats_.direct_io_active = direct_active;
  return reader;
}

size_t IoUringAsyncReader::submit_pread_batch(std::span<const AsyncReadRequest> requests,
                                              std::vector<AsyncReadResult>& results) {
  size_t ok_count = 0;
  for (size_t i = 0; i < requests.size(); ++i) {
    const auto& req = requests[i];
    if (req.length == 0) {
      results[i] = AsyncReadResult{0, 0};
      ++ok_count;
      continue;
    }
    size_t done = 0;
    int err = 0;
    while (done < req.length) {
      const ssize_t n = ::pread(
          fd_, static_cast<uint8_t*>(req.dst) + done, req.length - done,
          static_cast<off_t>(req.offset + done));
      if (n > 0) {
        done += static_cast<size_t>(n);
      } else if (n == 0) {
        break;  // EOF
      } else if (errno == EINTR) {
        continue;
      } else {
        err = errno;
        break;
      }
    }
    results[i] = AsyncReadResult{done, err};
    stats_.ops_submitted += 1;
    stats_.ops_completed += 1;
    stats_.enter_syscalls += 1;
    stats_.bytes_read += done;
    if (err == 0) {
      ++ok_count;
    }
  }
  return ok_count;
}

size_t IoUringAsyncReader::submit_io_uring_batch(std::span<const AsyncReadRequest> requests,
                                                 std::vector<AsyncReadResult>& results) {
#if defined(__linux__)
  size_t ok_count = 0;
  const uint32_t max_chunk = impl_->sq_entries;
  const uint32_t sq_mask = *impl_->sq_ring_mask;
  const uint32_t cq_mask = *impl_->cq_ring_mask;

  size_t pos = 0;
  while (pos < requests.size()) {
    const size_t chunk = std::min<size_t>(requests.size() - pos, max_chunk);
    uint32_t tail = __atomic_load_n(impl_->sq_tail, __ATOMIC_RELAXED);
    unsigned submitted_in_chunk = 0;

    for (size_t i = 0; i < chunk; ++i) {
      const auto& req = requests[pos + i];
      if (req.length == 0) {
        results[pos + i] = AsyncReadResult{0, 0};
        ++ok_count;
        continue;
      }
      if (req.length > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        results[pos + i] = AsyncReadResult{0, EOVERFLOW};
        continue;
      }

      const uint32_t sq_idx = tail & sq_mask;
      struct io_uring_sqe* sqe = &impl_->sqes[sq_idx];
      std::memset(sqe, 0, sizeof(*sqe));
      sqe->opcode = IORING_OP_READ;
      sqe->fd = fd_;
      sqe->off = req.offset;
      sqe->addr = reinterpret_cast<uintptr_t>(req.dst);
      sqe->len = static_cast<uint32_t>(req.length);
      sqe->user_data = static_cast<uint64_t>(pos + i);

      impl_->sq_array[sq_idx] = sq_idx;
      ++tail;
      ++submitted_in_chunk;
    }

    if (submitted_in_chunk == 0) {
      pos += chunk;
      continue;
    }

    __atomic_store_n(impl_->sq_tail, tail, __ATOMIC_RELEASE);
    stats_.ops_submitted += submitted_in_chunk;

    unsigned to_submit = submitted_in_chunk;
    unsigned reaped = 0;
    while (reaped < submitted_in_chunk) {
      const unsigned need = submitted_in_chunk - reaped;
      const int ret = sys_io_uring_enter(impl_->ring_fd, to_submit, need,
                                         IORING_ENTER_GETEVENTS);
      stats_.enter_syscalls += 1;
      if (ret < 0) {
        if (errno == EINTR || errno == EAGAIN) {
          to_submit = 0;  // Already visible in SQ ring; continue waiting for CQEs.
          continue;
        }
        const int err = errno;
        throw std::runtime_error(std::string("io_uring_enter failed: ") + std::strerror(err));
      }
      if (to_submit > static_cast<unsigned>(ret)) {
        to_submit -= static_cast<unsigned>(ret);
      } else {
        to_submit = 0;
      }

      uint32_t head = __atomic_load_n(impl_->cq_head, __ATOMIC_RELAXED);
      const uint32_t cq_tail = __atomic_load_n(impl_->cq_tail, __ATOMIC_ACQUIRE);
      while (head != cq_tail) {
        const struct io_uring_cqe* cqe = &impl_->cqes[head & cq_mask];
        const size_t req_idx = static_cast<size_t>(cqe->user_data);
        if (cqe->res < 0) {
          results[req_idx] = AsyncReadResult{0, -cqe->res};
        } else {
          const auto got = static_cast<size_t>(cqe->res);
          results[req_idx] = AsyncReadResult{got, 0};
          stats_.bytes_read += got;
          ++ok_count;
        }
        ++head;
        ++reaped;
        stats_.ops_completed += 1;
      }
      __atomic_store_n(impl_->cq_head, head, __ATOMIC_RELEASE);
    }

    // Complete any rare short reads cleanly via pread loop.
    for (size_t i = 0; i < chunk; ++i) {
      const size_t idx = pos + i;
      const auto& req = requests[idx];
      auto& res = results[idx];
      if (res.err_no == 0 && res.bytes_read < req.length &&
          req.offset + res.bytes_read < file_size_) {
        size_t done = res.bytes_read;
        while (done < req.length && req.offset + done < file_size_) {
          const ssize_t n = ::pread(
              fd_, static_cast<uint8_t*>(req.dst) + done, req.length - done,
              static_cast<off_t>(req.offset + done));
          if (n > 0) {
            done += static_cast<size_t>(n);
            stats_.bytes_read += static_cast<size_t>(n);
          } else if (n == 0) {
            break;
          } else if (errno == EINTR) {
            continue;
          } else {
            res.err_no = errno;
            break;
          }
        }
        res.bytes_read = done;
      }
    }

    pos += chunk;
  }
  return ok_count;
#else
  return submit_pread_batch(requests, results);
#endif
}

size_t IoUringAsyncReader::submit_raw_batch(std::span<const AsyncReadRequest> requests,
                                            std::vector<AsyncReadResult>& results) {
  if (using_io_uring_) {
    return submit_io_uring_batch(requests, results);
  }
  return submit_pread_batch(requests, results);
}

std::vector<AsyncReadResult> IoUringAsyncReader::read_batch(
    std::span<const AsyncReadRequest> requests) {
  std::vector<AsyncReadResult> results(requests.size());
  if (requests.empty()) {
    return results;
  }
  stats_.batches_submitted += 1;

  // Fast path: buffered I/O (not Linux O_DIRECT) or all requests already 4 KiB aligned.
  bool needs_bounce = false;
#if defined(__linux__)
  if (direct_io_active_) {
    for (const auto& req : requests) {
      if (req.length == 0) continue;
      const bool off_ok = (req.offset % kDirectIoAlign) == 0;
      const bool len_ok = (req.length % kDirectIoAlign) == 0;
      const bool ptr_ok = (reinterpret_cast<uintptr_t>(req.dst) % kDirectIoAlign) == 0;
      if (!off_ok || !len_ok || !ptr_ok) {
        needs_bounce = true;
        break;
      }
    }
  }
#endif

  if (!needs_bounce) {
    stats_.aligned_zero_bounce_ops += requests.size();
    submit_raw_batch(requests, results);
    return results;
  }

  // O_DIRECT alignment staging path: build aligned bounce buffers only for unaligned
  // requests while keeping already-aligned requests zero-bounce, then submit the entire
  // batch in a single io_uring_enter pass.
  struct BounceRecord {
    size_t req_index{0};
    size_t head_trim{0};
    size_t req_length{0};
    void* user_dst{nullptr};
    AlignedDirectBuffer buffer;
  };

  std::vector<AsyncReadRequest> aligned_reqs(requests.begin(), requests.end());
  std::vector<BounceRecord> bounces;
  bounces.reserve(requests.size());

  for (size_t i = 0; i < requests.size(); ++i) {
    const auto& req = requests[i];
    if (req.length == 0) {
      continue;
    }
    const bool off_ok = (req.offset % kDirectIoAlign) == 0;
    const bool len_ok = (req.length % kDirectIoAlign) == 0;
    const bool ptr_ok = (reinterpret_cast<uintptr_t>(req.dst) % kDirectIoAlign) == 0;
    if (off_ok && len_ok && ptr_ok) {
      stats_.aligned_zero_bounce_ops += 1;
      continue;
    }
    const uint64_t a_off = align_down_u64(req.offset, kDirectIoAlign);
    const uint64_t a_end = align_up_u64(req.offset + req.length, kDirectIoAlign);
    const size_t a_len = static_cast<size_t>(a_end - a_off);
    const size_t trim = static_cast<size_t>(req.offset - a_off);

    AlignedDirectBuffer buf(a_len, kDirectIoAlign);
    aligned_reqs[i] = AsyncReadRequest{a_off, a_len, buf.data()};
    bounces.push_back(BounceRecord{i, trim, req.length, req.dst, std::move(buf)});
    stats_.bounce_buffered_ops += 1;
  }

  submit_raw_batch(aligned_reqs, results);

  for (const auto& b : bounces) {
    auto& res = results[b.req_index];
    if (res.err_no != 0) {
      res.bytes_read = 0;
      continue;
    }
    if (res.bytes_read <= b.head_trim) {
      res.bytes_read = 0;
      continue;
    }
    const size_t avail = res.bytes_read - b.head_trim;
    const size_t copy_len = std::min(avail, b.req_length);
    std::memcpy(b.user_dst, static_cast<const uint8_t*>(b.buffer.data()) + b.head_trim, copy_len);
    res.bytes_read = copy_len;
  }

  return results;
}

size_t IoUringAsyncReader::read_exact(uint64_t offset, void* dst, size_t length) {
  AsyncReadRequest req{offset, length, dst};
  auto res = read_batch(std::span<const AsyncReadRequest>(&req, 1));
  if (res[0].err_no != 0) {
    throw std::runtime_error("IoUringAsyncReader read error on '" + path_ +
                             "': " + std::strerror(res[0].err_no));
  }
  return res[0].bytes_read;
}

// ============================================================================
// IoUringShardReader
// ============================================================================

std::unique_ptr<IoUringShardReader> IoUringShardReader::open(
    const std::string& path,
    bool verify_payload_crc,
    bool use_direct_io,
    uint32_t queue_depth,
    IoUringMode mode) {
  auto reader = IoUringAsyncReader::open(path, queue_depth, use_direct_io, mode);
  if (reader->file_size() < sizeof(ShardHeader)) {
    throw std::runtime_error("Shard file smaller than ShardHeader: '" + path + "'");
  }

  ShardHeader header{};
  const size_t got = reader->read_exact(0, &header, sizeof(ShardHeader));
  if (got != sizeof(ShardHeader)) {
    throw std::runtime_error("Truncated ShardHeader in '" + path + "'");
  }

  if (std::memcmp(header.magic, kShardMagic, sizeof(kShardMagic)) != 0) {
    throw std::runtime_error("Invalid SLSHARD magic header in '" + path + "'");
  }
  if (header.version != kShardVersion) {
    throw std::runtime_error("Unsupported SLSHARD version in '" + path + "'");
  }

  const uint32_t expected_hdr_crc =
      Crc32::compute(&header, offsetof(ShardHeader, header_crc32));
  if (header.header_crc32 != expected_hdr_crc) {
    throw std::runtime_error("SLSHARD header CRC32 mismatch in '" + path + "'");
  }

  if (header.feature_dim == 0) {
    throw std::runtime_error("Invalid feature_dim == 0 in '" + path + "'");
  }
  const auto dtype = static_cast<DType>(header.dtype);
  const size_t elem_size = dtype_size_bytes(dtype);
  if (elem_size == 0) {
    throw std::runtime_error("Unsupported dtype in '" + path + "'");
  }

  uint64_t expected_elems = 0;
  uint64_t expected_feat_bytes = 0;
  uint64_t expected_lbl_bytes = 0;
  if (__builtin_mul_overflow(header.num_records,
                             static_cast<uint64_t>(header.feature_dim),
                             &expected_elems) ||
      __builtin_mul_overflow(expected_elems, static_cast<uint64_t>(elem_size),
                             &expected_feat_bytes) ||
      __builtin_mul_overflow(header.num_records,
                             static_cast<uint64_t>(sizeof(int64_t)),
                             &expected_lbl_bytes)) {
    throw std::runtime_error("SLSHARD header size multiplication overflow in '" + path + "'");
  }
  if (header.features_bytes != expected_feat_bytes ||
      header.labels_bytes != expected_lbl_bytes) {
    throw std::runtime_error("SLSHARD payload byte count inconsistency in '" + path + "'");
  }

  const uint64_t file_sz = reader->file_size();
  if (header.features_offset < sizeof(ShardHeader) ||
      header.labels_offset < sizeof(ShardHeader) ||
      (header.features_offset % kSectionAlign) != 0 ||
      (header.labels_offset % kSectionAlign) != 0 ||
      header.features_offset > file_sz ||
      header.features_bytes > file_sz - header.features_offset ||
      header.labels_offset > file_sz ||
      header.labels_bytes > file_sz - header.labels_offset) {
    throw std::runtime_error("SLSHARD payload bounds or alignment invalid in '" + path + "'");
  }
  const uint64_t feat_end = header.features_offset + header.features_bytes;
  const uint64_t lbl_end = header.labels_offset + header.labels_bytes;
  if (header.features_bytes > 0 && header.labels_bytes > 0 &&
      !(feat_end <= header.labels_offset || lbl_end <= header.features_offset)) {
    throw std::runtime_error("SLSHARD features and labels sections overlap in '" + path + "'");
  }

  if (verify_payload_crc) {
    auto feat_buf = arrow::AlignedBuffer::allocate(static_cast<size_t>(header.features_bytes),
                                                   kDirectIoAlign);
    auto lbl_buf = arrow::AlignedBuffer::allocate(static_cast<size_t>(header.labels_bytes),
                                                  kDirectIoAlign);
    AsyncReadRequest reqs[2] = {
        AsyncReadRequest{header.features_offset, static_cast<size_t>(header.features_bytes),
                         feat_buf->data()},
        AsyncReadRequest{header.labels_offset, static_cast<size_t>(header.labels_bytes),
                         lbl_buf->data()},
    };
    auto res = reader->read_batch(reqs);
    if (res[0].err_no != 0 || res[0].bytes_read != header.features_bytes ||
        res[1].err_no != 0 || res[1].bytes_read != header.labels_bytes) {
      throw std::runtime_error("Failed reading payload for CRC32 verification in '" + path + "'");
    }
    if (Crc32::compute(feat_buf->data(), static_cast<size_t>(header.features_bytes)) !=
        header.features_crc32) {
      throw std::runtime_error("SLSHARD features CRC32 mismatch in '" + path + "'");
    }
    if (Crc32::compute(lbl_buf->data(), static_cast<size_t>(header.labels_bytes)) !=
        header.labels_crc32) {
      throw std::runtime_error("SLSHARD labels CRC32 mismatch in '" + path + "'");
    }
  }

  return std::unique_ptr<IoUringShardReader>(
      new IoUringShardReader(std::move(reader), header));
}

void IoUringShardReader::validate_slice(uint64_t start_row, uint64_t count) const {
  if (start_row > header_.num_records || count > header_.num_records - start_row) {
    throw std::out_of_range("Shard slice [" + std::to_string(start_row) + ", " +
                            std::to_string(start_row + count) + ") exceeds num_records=" +
                            std::to_string(header_.num_records));
  }
}

void IoUringShardReader::export_batch_arrow(uint64_t start_row,
                                            uint64_t count,
                                            ArrowArray* out_array,
                                            ArrowSchema* out_schema) {
  validate_slice(start_row, count);

  const size_t elem_size = dtype_size_bytes(static_cast<DType>(header_.dtype));
  const uint64_t num_elems = count * static_cast<uint64_t>(header_.feature_dim);
  const size_t feat_bytes = static_cast<size_t>(num_elems) * elem_size;
  const size_t lbl_bytes = static_cast<size_t>(count) * sizeof(int64_t);

  const uint64_t feat_off =
      header_.features_offset +
      start_row * static_cast<uint64_t>(header_.feature_dim) * elem_size;
  const uint64_t lbl_off = header_.labels_offset + start_row * sizeof(int64_t);

  auto feat_buf = arrow::AlignedBuffer::allocate(feat_bytes, kDirectIoAlign);
  auto lbl_buf = arrow::AlignedBuffer::allocate(lbl_bytes, kDirectIoAlign);

  if (count > 0) {
    AsyncReadRequest reqs[2] = {
        AsyncReadRequest{feat_off, feat_bytes, feat_buf->data()},
        AsyncReadRequest{lbl_off, lbl_bytes, lbl_buf->data()},
    };
    const auto res = reader_->read_batch(reqs);
    if (res[0].err_no != 0 || res[0].bytes_read != feat_bytes) {
      throw std::runtime_error("IoUringShardReader failed reading features slice");
    }
    if (res[1].err_no != 0 || res[1].bytes_read != lbl_bytes) {
      throw std::runtime_error("IoUringShardReader failed reading labels slice");
    }
  }

  arrow::ScopedArrowSchema item_schema;
  arrow::make_primitive_schema(dtype_arrow_format(dtype()), "item", 0, item_schema.get());
  arrow::ScopedArrowSchema features_schema;
  arrow::make_fixed_size_list_schema(
      "features", static_cast<int32_t>(header_.feature_dim),
      item_schema.release_to_caller(), features_schema.get());

  arrow::ScopedArrowArray flat_features;
  arrow::make_primitive_array(static_cast<int64_t>(num_elems), feat_buf->data(),
                              feat_buf, flat_features.get());
  arrow::ScopedArrowArray features_array;
  arrow::make_fixed_size_list_array(
      static_cast<int64_t>(count), flat_features.release_to_caller(), features_array.get());

  arrow::ScopedArrowSchema labels_schema;
  arrow::make_primitive_schema("l", "labels", 0, labels_schema.get());
  arrow::ScopedArrowArray labels_array;
  arrow::make_primitive_array(static_cast<int64_t>(count), lbl_buf->data(),
                              lbl_buf, labels_array.get());

  std::vector<ArrowSchema> child_schemas;
  child_schemas.reserve(2);
  child_schemas.push_back(features_schema.release_to_caller());
  child_schemas.push_back(labels_schema.release_to_caller());
  arrow::ScopedArrowSchema struct_schema;
  arrow::make_struct_schema("", std::move(child_schemas), struct_schema.get());

  std::vector<ArrowArray> child_arrays;
  child_arrays.reserve(2);
  child_arrays.push_back(features_array.release_to_caller());
  child_arrays.push_back(labels_array.release_to_caller());
  arrow::ScopedArrowArray struct_array;
  arrow::make_struct_array(static_cast<int64_t>(count), std::move(child_arrays),
                           struct_array.get());

  *out_schema = struct_schema.release_to_caller();
  *out_array = struct_array.release_to_caller();
}

}  // namespace streamledger
