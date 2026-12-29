#include "streamledger/shard_reader.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "streamledger/crc32.hpp"

namespace streamledger {

namespace {

constexpr char kShardMagic[8] = {'S', 'L', 'S', 'H', 'A', 'R', 'D', '1'};
constexpr uint32_t kShardVersion = 1;
constexpr uint64_t kSectionAlign = 64;

uint64_t align_up(uint64_t value, uint64_t alignment) noexcept {
  return (value + alignment - 1) & ~(alignment - 1);
}

void write_all(std::ofstream& out, const void* data, size_t len) {
  if (len == 0) {
    return;
  }
  out.write(static_cast<const char*>(data), static_cast<std::streamsize>(len));
  if (!out) {
    throw std::runtime_error("Failed writing to output file");
  }
}

void write_padding(std::ofstream& out, size_t pad_bytes) {
  if (pad_bytes == 0) {
    return;
  }
  std::array<char, 64> zeros{};
  while (pad_bytes > 0) {
    const size_t chunk = std::min(pad_bytes, zeros.size());
    write_all(out, zeros.data(), chunk);
    pad_bytes -= chunk;
  }
}

// POSIX ustar 512-byte tar header helpers
constexpr size_t kTarBlockSize = 512;

bool is_zero_block(const uint8_t* block) noexcept {
  for (size_t i = 0; i < kTarBlockSize; ++i) {
    if (block[i] != 0) {
      return false;
    }
  }
  return true;
}

uint64_t parse_octal_field(const uint8_t* field, size_t len) {
  uint64_t val = 0;
  size_t i = 0;
  while (i < len && (field[i] == ' ' || field[i] == '\0')) {
    ++i;
  }
  for (; i < len; ++i) {
    const uint8_t ch = field[i];
    if (ch == '\0' || ch == ' ') {
      break;
    }
    if (ch < '0' || ch > '7') {
      throw std::runtime_error("Invalid octal field in POSIX ustar header");
    }
    val = (val << 3U) | static_cast<uint64_t>(ch - '0');
  }
  return val;
}

uint32_t compute_tar_header_checksum(const uint8_t* block) noexcept {
  uint32_t sum = 0;
  for (size_t i = 0; i < kTarBlockSize; ++i) {
    if (i >= 148 && i < 156) {
      sum += static_cast<uint32_t>(' ');
    } else {
      sum += static_cast<uint32_t>(block[i]);
    }
  }
  return sum;
}

std::string read_tar_string(const uint8_t* field, size_t max_len) {
  size_t len = 0;
  while (len < max_len && field[len] != '\0') {
    ++len;
  }
  return std::string(reinterpret_cast<const char*>(field), len);
}

void write_ustar_entry(std::ofstream& out,
                       const std::string& member_name,
                       const uint8_t* data,
                       size_t size) {
  if (member_name.size() >= 100) {
    throw std::invalid_argument("WebDatasetTarWriter member name exceeds 99 bytes");
  }
  std::array<uint8_t, kTarBlockSize> hdr{};
  std::memcpy(hdr.data(), member_name.data(), member_name.size());
  std::snprintf(reinterpret_cast<char*>(hdr.data() + 100), 8, "%07o", 0644);
  std::snprintf(reinterpret_cast<char*>(hdr.data() + 108), 8, "%07o", 0);
  std::snprintf(reinterpret_cast<char*>(hdr.data() + 116), 8, "%07o", 0);
  std::snprintf(reinterpret_cast<char*>(hdr.data() + 124), 12, "%011llo",
                static_cast<unsigned long long>(size));
  std::snprintf(reinterpret_cast<char*>(hdr.data() + 136), 12, "%011o", 0);
  std::memset(hdr.data() + 148, ' ', 8);
  hdr[156] = '0';  // Regular file
  std::memcpy(hdr.data() + 257, "ustar", 6);
  std::memcpy(hdr.data() + 263, "00", 2);

  const uint32_t cksum = compute_tar_header_checksum(hdr.data());
  std::snprintf(reinterpret_cast<char*>(hdr.data() + 148), 7, "%06o", cksum);
  hdr[154] = '\0';
  hdr[155] = ' ';

  write_all(out, hdr.data(), kTarBlockSize);
  write_all(out, data, size);
  const size_t rem = size % kTarBlockSize;
  if (rem != 0) {
    const size_t pad = kTarBlockSize - rem;
    std::array<uint8_t, kTarBlockSize> zeros{};
    write_all(out, zeros.data(), pad);
  }
}

std::pair<std::string, std::string> split_webdataset_name(const std::string& full_name) {
  // Strip any directory prefix, then split at first '.' per WebDataset convention.
  const size_t slash = full_name.find_last_of('/');
  const std::string base = (slash == std::string::npos) ? full_name : full_name.substr(slash + 1);
  const size_t dot = base.find('.');
  if (dot == std::string::npos) {
    return {base, ""};
  }
  return {base.substr(0, dot), base.substr(dot + 1)};
}

}  // namespace

// ============================================================================
// MmapRegion
// ============================================================================

std::shared_ptr<const MmapRegion> MmapRegion::open_readonly(
    const std::string& path, bool advise_sequential) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    throw std::runtime_error("Failed to open '" + path + "': " + std::strerror(errno));
  }

  struct stat st{};
  if (::fstat(fd, &st) != 0) {
    const int err = errno;
    ::close(fd);
    throw std::runtime_error("fstat failed on '" + path + "': " + std::strerror(err));
  }
  if (st.st_size <= 0) {
    ::close(fd);
    throw std::runtime_error("File is empty: '" + path + "'");
  }

  const auto file_size = static_cast<size_t>(st.st_size);
  void* mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (mapped == MAP_FAILED) {
    const int err = errno;
    ::close(fd);
    throw std::runtime_error("mmap failed on '" + path + "': " + std::strerror(err));
  }

  if (advise_sequential) {
    ::madvise(mapped, file_size, MADV_SEQUENTIAL);
  }

  return std::shared_ptr<const MmapRegion>(
      new MmapRegion(path, fd, static_cast<const uint8_t*>(mapped), file_size));
}

MmapRegion::~MmapRegion() noexcept {
  if (data_ != nullptr && size_ > 0) {
    ::munmap(const_cast<uint8_t*>(data_), size_);
    data_ = nullptr;
    size_ = 0;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

// ============================================================================
// ShardWriter
// ============================================================================

void ShardWriter::write_shard(const std::string& path,
                              uint64_t num_records,
                              uint32_t feature_dim,
                              DType dtype,
                              const void* features_data,
                              const int64_t* labels_data) {
  if (feature_dim == 0) {
    throw std::invalid_argument("feature_dim must be >= 1");
  }
  const size_t elem_size = dtype_size_bytes(dtype);
  if (elem_size == 0) {
    throw std::invalid_argument("Unsupported DType");
  }
  uint64_t total_elems = 0;
  uint64_t features_bytes = 0;
  uint64_t labels_bytes = 0;
  if (__builtin_mul_overflow(num_records, static_cast<uint64_t>(feature_dim), &total_elems) ||
      __builtin_mul_overflow(total_elems, static_cast<uint64_t>(elem_size), &features_bytes) ||
      __builtin_mul_overflow(num_records, static_cast<uint64_t>(sizeof(int64_t)), &labels_bytes)) {
    throw std::overflow_error("SLSHARD payload size overflow");
  }

  if (num_records > 0 && (features_data == nullptr || labels_data == nullptr)) {
    throw std::invalid_argument("features_data and labels_data must be non-null");
  }

  ShardHeader header{};
  std::memcpy(header.magic, kShardMagic, sizeof(kShardMagic));
  header.version = kShardVersion;
  header.flags = 0;
  header.num_records = num_records;
  header.feature_dim = feature_dim;
  header.dtype = static_cast<uint32_t>(dtype);
  header.features_offset = align_up(sizeof(ShardHeader), kSectionAlign);
  header.features_bytes = features_bytes;
  header.labels_offset = align_up(header.features_offset + features_bytes, kSectionAlign);
  header.labels_bytes = labels_bytes;
  header.features_crc32 = Crc32::compute(features_data, static_cast<size_t>(features_bytes));
  header.labels_crc32 = Crc32::compute(labels_data, static_cast<size_t>(labels_bytes));
  header.reserved = 0;
  header.header_crc32 =
      Crc32::compute(&header, offsetof(ShardHeader, header_crc32));

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    throw std::runtime_error("Failed to create shard file: '" + path + "'");
  }

  write_all(out, &header, sizeof(ShardHeader));
  write_padding(out, static_cast<size_t>(header.features_offset - sizeof(ShardHeader)));
  write_all(out, features_data, static_cast<size_t>(features_bytes));
  write_padding(
      out,
      static_cast<size_t>(header.labels_offset - (header.features_offset + features_bytes)));
  write_all(out, labels_data, static_cast<size_t>(labels_bytes));
  out.flush();
  if (!out) {
    throw std::runtime_error("Failed flushing shard file: '" + path + "'");
  }
}

void ShardWriter::write_float32_shard(const std::string& path,
                                      uint64_t num_records,
                                      uint32_t feature_dim,
                                      std::span<const float> features,
                                      std::span<const int64_t> labels) {
  if (features.size() != num_records * feature_dim) {
    throw std::invalid_argument("features span size does not match num_records * feature_dim");
  }
  if (labels.size() != num_records) {
    throw std::invalid_argument("labels span size does not match num_records");
  }
  write_shard(path, num_records, feature_dim, DType::kFloat32,
              features.data(), labels.data());
}

// ============================================================================
// MmapShardReader
// ============================================================================

std::unique_ptr<MmapShardReader> MmapShardReader::open(const std::string& path,
                                                       bool verify_payload_crc) {
  auto region = MmapRegion::open_readonly(path, /*advise_sequential=*/true);
  if (region->size() < sizeof(ShardHeader)) {
    throw std::runtime_error("Shard file smaller than ShardHeader: '" + path + "'");
  }

  ShardHeader header{};
  std::memcpy(&header, region->data(), sizeof(ShardHeader));

  if (std::memcmp(header.magic, kShardMagic, sizeof(kShardMagic)) != 0) {
    throw std::runtime_error("Invalid SLSHARD magic header in '" + path + "'");
  }
  if (header.version != kShardVersion) {
    throw std::runtime_error("Unsupported SLSHARD version in '" + path + "'");
  }

  const uint32_t expected_hdr_crc =
      Crc32::compute(&header, offsetof(ShardHeader, header_crc32));
  if (header.header_crc32 != expected_hdr_crc) {
    throw std::runtime_error("SLSHARD header CRC32 mismatch (corrupted header) in '" + path + "'");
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

  // Enforce alignment, header separation, EOF bounds, and non-overlapping sections.
  if (header.features_offset < sizeof(ShardHeader) ||
      header.labels_offset < sizeof(ShardHeader)) {
    throw std::runtime_error("SLSHARD payload overlaps header in '" + path + "'");
  }
  if ((header.features_offset % kSectionAlign) != 0 ||
      (header.labels_offset % kSectionAlign) != 0) {
    throw std::runtime_error("SLSHARD payload section not 64-byte aligned in '" + path + "'");
  }
  if (header.features_offset > region->size() ||
      header.features_bytes > region->size() - header.features_offset ||
      header.labels_offset > region->size() ||
      header.labels_bytes > region->size() - header.labels_offset) {
    throw std::runtime_error("SLSHARD payload extends past EOF in '" + path + "'");
  }
  const uint64_t feat_end = header.features_offset + header.features_bytes;
  const uint64_t lbl_end = header.labels_offset + header.labels_bytes;
  if (header.features_bytes > 0 && header.labels_bytes > 0 &&
      !(feat_end <= header.labels_offset || lbl_end <= header.features_offset)) {
    throw std::runtime_error("SLSHARD features and labels sections overlap in '" + path + "'");
  }

  if (verify_payload_crc) {
    const uint32_t feat_crc = Crc32::compute(
        region->data() + header.features_offset,
        static_cast<size_t>(header.features_bytes));
    if (feat_crc != header.features_crc32) {
      throw std::runtime_error(
          "SLSHARD features CRC32 mismatch (data corruption detected) in '" + path + "'");
    }
    const uint32_t lbl_crc = Crc32::compute(
        region->data() + header.labels_offset,
        static_cast<size_t>(header.labels_bytes));
    if (lbl_crc != header.labels_crc32) {
      throw std::runtime_error(
          "SLSHARD labels CRC32 mismatch (data corruption detected) in '" + path + "'");
    }
  }

  return std::unique_ptr<MmapShardReader>(new MmapShardReader(std::move(region), header));
}

void MmapShardReader::validate_slice(uint64_t start_row, uint64_t count) const {
  if (start_row > header_.num_records || count > header_.num_records - start_row) {
    throw std::out_of_range("Shard slice [" + std::to_string(start_row) + ", " +
                            std::to_string(start_row + count) + ") exceeds num_records=" +
                            std::to_string(header_.num_records));
  }
}

const void* MmapShardReader::features_ptr(uint64_t start_row) const {
  validate_slice(start_row, 0);
  const size_t elem_size = dtype_size_bytes(static_cast<DType>(header_.dtype));
  const uint64_t byte_offset =
      header_.features_offset +
      start_row * static_cast<uint64_t>(header_.feature_dim) * elem_size;
  return region_->data() + byte_offset;
}

const int64_t* MmapShardReader::labels_ptr(uint64_t start_row) const {
  validate_slice(start_row, 0);
  const uint64_t byte_offset = header_.labels_offset + start_row * sizeof(int64_t);
  return reinterpret_cast<const int64_t*>(region_->data() + byte_offset);
}

void MmapShardReader::export_features_arrow(uint64_t start_row,
                                            uint64_t count,
                                            ArrowArray* out_array,
                                            ArrowSchema* out_schema) const {
  validate_slice(start_row, count);
  const int64_t num_elems =
      static_cast<int64_t>(count * static_cast<uint64_t>(header_.feature_dim));
  const void* ptr = features_ptr(start_row);
  arrow::ScopedArrowSchema s;
  arrow::ScopedArrowArray a;
  arrow::make_primitive_schema(dtype_arrow_format(dtype()), "features", 0, s.get());
  arrow::make_primitive_array(num_elems, ptr, region_, a.get());
  *out_schema = s.release_to_caller();
  *out_array = a.release_to_caller();
}

void MmapShardReader::export_labels_arrow(uint64_t start_row,
                                          uint64_t count,
                                          ArrowArray* out_array,
                                          ArrowSchema* out_schema) const {
  validate_slice(start_row, count);
  const void* ptr = labels_ptr(start_row);
  arrow::ScopedArrowSchema s;
  arrow::ScopedArrowArray a;
  arrow::make_primitive_schema("l", "labels", 0, s.get());
  arrow::make_primitive_array(static_cast<int64_t>(count), ptr, region_, a.get());
  *out_schema = s.release_to_caller();
  *out_array = a.release_to_caller();
}

void MmapShardReader::export_batch_arrow(uint64_t start_row,
                                         uint64_t count,
                                         ArrowArray* out_array,
                                         ArrowSchema* out_schema) const {
  validate_slice(start_row, count);

  // Use RAII guards across every intermediate schema/array for strong exception safety.
  arrow::ScopedArrowSchema item_schema;
  arrow::make_primitive_schema(dtype_arrow_format(dtype()), "item", 0, item_schema.get());
  arrow::ScopedArrowSchema features_schema;
  arrow::make_fixed_size_list_schema(
      "features", static_cast<int32_t>(header_.feature_dim),
      item_schema.release_to_caller(), features_schema.get());

  arrow::ScopedArrowArray flat_features;
  const int64_t num_elems =
      static_cast<int64_t>(count * static_cast<uint64_t>(header_.feature_dim));
  arrow::make_primitive_array(num_elems, features_ptr(start_row), region_, flat_features.get());
  arrow::ScopedArrowArray features_array;
  arrow::make_fixed_size_list_array(
      static_cast<int64_t>(count), flat_features.release_to_caller(), features_array.get());

  arrow::ScopedArrowSchema labels_schema;
  arrow::make_primitive_schema("l", "labels", 0, labels_schema.get());
  arrow::ScopedArrowArray labels_array;
  arrow::make_primitive_array(
      static_cast<int64_t>(count), labels_ptr(start_row), region_, labels_array.get());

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

// ============================================================================
// WebDatasetTarWriter & WebDatasetTarReader
// ============================================================================

void WebDatasetTarWriter::write_tar(const std::string& path,
                                    const std::vector<SampleInput>& samples) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    throw std::runtime_error("Failed to create tar file: '" + path + "'");
  }

  for (const auto& sample : samples) {
    const std::string ext = sample.payload_ext.empty() ? "bin" : sample.payload_ext;
    write_ustar_entry(out, sample.key + "." + ext,
                      sample.payload.data(), sample.payload.size());
    if (sample.label >= 0) {
      const std::string cls_text = std::to_string(sample.label);
      write_ustar_entry(out, sample.key + ".cls",
                        reinterpret_cast<const uint8_t*>(cls_text.data()),
                        cls_text.size());
    }
  }

  // Standard POSIX tar EOF marker: two 512-byte all-zero blocks.
  std::array<uint8_t, kTarBlockSize * 2> trailer{};
  write_all(out, trailer.data(), trailer.size());
  out.flush();
  if (!out) {
    throw std::runtime_error("Failed flushing tar file: '" + path + "'");
  }
}

std::unique_ptr<WebDatasetTarReader> WebDatasetTarReader::open(const std::string& path) {
  auto region = MmapRegion::open_readonly(path, /*advise_sequential=*/true);
  const uint8_t* base = region->data();
  const size_t total_size = region->size();

  std::vector<WebDatasetSampleView> samples;
  std::unordered_map<std::string, size_t> key_to_idx;

  size_t pos = 0;
  while (pos + kTarBlockSize <= total_size) {
    const uint8_t* hdr = base + pos;
    if (is_zero_block(hdr)) {
      break;
    }

    const uint64_t stored_cksum = parse_octal_field(hdr + 148, 8);
    const uint32_t computed_cksum = compute_tar_header_checksum(hdr);
    if (stored_cksum != computed_cksum) {
      throw std::runtime_error("Invalid POSIX tar header checksum in '" + path + "'");
    }
    if (std::memcmp(hdr + 257, "ustar", 5) != 0) {
      throw std::runtime_error("Unsupported non-ustar tar magic in '" + path + "'");
    }

    const std::string prefix = read_tar_string(hdr + 345, 155);
    const std::string name = read_tar_string(hdr + 0, 100);
    const std::string full_name = prefix.empty() ? name : (prefix + "/" + name);
    const uint64_t member_size = parse_octal_field(hdr + 124, 12);
    const uint8_t typeflag = hdr[156];

    const size_t data_offset = pos + kTarBlockSize;
    if (member_size > total_size - data_offset) {
      throw std::runtime_error("Truncated POSIX tar member in '" + path + "'");
    }

    // Regular file entry ('0' or '\0')
    if (typeflag == '0' || typeflag == '\0') {
      const auto [key, ext] = split_webdataset_name(full_name);
      auto it = key_to_idx.find(key);
      if (it == key_to_idx.end()) {
        const size_t idx = samples.size();
        WebDatasetSampleView view{};
        view.key = key;
        samples.push_back(std::move(view));
        it = key_to_idx.emplace(key, idx).first;
      }
      auto& sample = samples[it->second];
      if (ext == "cls") {
        const char* p = reinterpret_cast<const char*>(base + data_offset);
        const char* end = p + member_size;
        while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) {
          ++p;
        }
        int64_t parsed = -1;
        auto [ptr, ec] = std::from_chars(p, end, parsed);
        if (ec == std::errc()) {
          sample.label = parsed;
        }
      } else {
        sample.payload_ext = ext;
        sample.payload_offset = data_offset;
        sample.payload_size = member_size;
      }
    }

    const size_t padded_size =
        static_cast<size_t>(align_up(member_size, kTarBlockSize));
    pos = data_offset + padded_size;
  }

  return std::unique_ptr<WebDatasetTarReader>(
      new WebDatasetTarReader(std::move(region), std::move(samples)));
}

const WebDatasetSampleView& WebDatasetTarReader::sample_info(uint64_t index) const {
  if (index >= samples_.size()) {
    throw std::out_of_range("WebDataset sample index out of range");
  }
  return samples_[static_cast<size_t>(index)];
}

std::span<const uint8_t> WebDatasetTarReader::sample_payload_view(uint64_t index) const {
  const auto& s = sample_info(index);
  return std::span<const uint8_t>(region_->data() + s.payload_offset,
                                  static_cast<size_t>(s.payload_size));
}

const void* WebDatasetTarReader::sample_payload_ptr(uint64_t index) const {
  const auto& s = sample_info(index);
  return region_->data() + s.payload_offset;
}

void WebDatasetTarReader::export_sample_arrow(uint64_t index,
                                              ArrowArray* out_array,
                                              ArrowSchema* out_schema) const {
  const auto& s = sample_info(index);
  arrow::ScopedArrowSchema sc;
  arrow::ScopedArrowArray arr;
  arrow::make_primitive_schema("C", "payload", 0, sc.get());
  arrow::make_primitive_array(static_cast<int64_t>(s.payload_size),
                              region_->data() + s.payload_offset,
                              region_, arr.get());
  *out_schema = sc.release_to_caller();
  *out_array = arr.release_to_caller();
}

void WebDatasetTarReader::export_batch_arrow(uint64_t start,
                                             uint64_t count,
                                             ArrowArray* out_array,
                                             ArrowSchema* out_schema) const {
  if (start > samples_.size() || count > samples_.size() - start) {
    throw std::out_of_range("WebDataset batch slice out of range");
  }

  // Because POSIX tar interleaves 512-byte headers between adjacent samples,
  // exporting a multi-sample RecordBatch gathers keys, payloads, and labels
  // into 64-byte-aligned Arrow buffers (Utf8 + LargeBinary + Int64).
  size_t total_key_bytes = 0;
  size_t total_payload_bytes = 0;
  for (uint64_t i = 0; i < count; ++i) {
    const auto& s = samples_[static_cast<size_t>(start + i)];
    total_key_bytes += s.key.size();
    total_payload_bytes += static_cast<size_t>(s.payload_size);
  }

  auto key_offsets_buf = arrow::AlignedBuffer::allocate((count + 1) * sizeof(int32_t));
  auto key_data_buf = arrow::AlignedBuffer::allocate(total_key_bytes);
  auto payload_offsets_buf = arrow::AlignedBuffer::allocate((count + 1) * sizeof(int64_t));
  auto payload_data_buf = arrow::AlignedBuffer::allocate(total_payload_bytes);
  auto labels_buf = arrow::AlignedBuffer::allocate(count * sizeof(int64_t));

  auto* key_offsets = static_cast<int32_t*>(key_offsets_buf->data());
  auto* key_data = static_cast<uint8_t*>(key_data_buf->data());
  auto* payload_offsets = static_cast<int64_t*>(payload_offsets_buf->data());
  auto* payload_data = static_cast<uint8_t*>(payload_data_buf->data());
  auto* labels = static_cast<int64_t*>(labels_buf->data());

  int32_t k_off = 0;
  int64_t p_off = 0;
  key_offsets[0] = 0;
  payload_offsets[0] = 0;

  for (uint64_t i = 0; i < count; ++i) {
    const auto& s = samples_[static_cast<size_t>(start + i)];
    if (!s.key.empty()) {
      std::memcpy(key_data + k_off, s.key.data(), s.key.size());
      k_off += static_cast<int32_t>(s.key.size());
    }
    key_offsets[i + 1] = k_off;

    if (s.payload_size > 0) {
      std::memcpy(payload_data + p_off,
                  region_->data() + s.payload_offset,
                  static_cast<size_t>(s.payload_size));
      p_off += static_cast<int64_t>(s.payload_size);
    }
    payload_offsets[i + 1] = p_off;

    labels[i] = s.label;
  }

  arrow::ScopedArrowSchema key_schema;
  arrow::make_primitive_schema("u", "key", 0, key_schema.get());
  arrow::ScopedArrowArray key_array;
  arrow::make_varlen_array(
      static_cast<int64_t>(count), key_offsets_buf->data(), key_data_buf->data(),
      {key_offsets_buf, key_data_buf}, key_array.get());

  arrow::ScopedArrowSchema payload_schema;
  arrow::make_primitive_schema("Z", "payload", 0, payload_schema.get());
  arrow::ScopedArrowArray payload_array;
  arrow::make_varlen_array(
      static_cast<int64_t>(count), payload_offsets_buf->data(), payload_data_buf->data(),
      {payload_offsets_buf, payload_data_buf}, payload_array.get());

  arrow::ScopedArrowSchema label_schema;
  arrow::make_primitive_schema("l", "label", 0, label_schema.get());
  arrow::ScopedArrowArray label_array;
  arrow::make_primitive_array(
      static_cast<int64_t>(count), labels_buf->data(), labels_buf, label_array.get());

  std::vector<ArrowSchema> child_schemas;
  child_schemas.reserve(3);
  child_schemas.push_back(key_schema.release_to_caller());
  child_schemas.push_back(payload_schema.release_to_caller());
  child_schemas.push_back(label_schema.release_to_caller());
  arrow::ScopedArrowSchema struct_schema;
  arrow::make_struct_schema("", std::move(child_schemas), struct_schema.get());

  std::vector<ArrowArray> child_arrays;
  child_arrays.reserve(3);
  child_arrays.push_back(key_array.release_to_caller());
  child_arrays.push_back(payload_array.release_to_caller());
  child_arrays.push_back(label_array.release_to_caller());
  arrow::ScopedArrowArray struct_array;
  arrow::make_struct_array(static_cast<int64_t>(count), std::move(child_arrays),
                           struct_array.get());

  *out_schema = struct_schema.release_to_caller();
  *out_array = struct_array.release_to_caller();
}

}  // namespace streamledger
