#include "streamledger/c_api.h"

#include <cstdint>
#include <exception>
#include <memory>
#include <span>
#include <string>

#include "streamledger/arrow_c_abi.h"
#include "streamledger/shard_reader.hpp"

struct SLShardReader {
  std::unique_ptr<streamledger::MmapShardReader> impl;
};

struct SLWebDatasetReader {
  std::unique_ptr<streamledger::WebDatasetTarReader> impl;
};

namespace {

thread_local std::string g_last_error;

void set_error(const std::string& msg) noexcept {
  try {
    g_last_error = msg;
  } catch (...) {
  }
}

void clear_error() noexcept {
  g_last_error.clear();
}

}  // namespace

extern "C" {

const char* sl_last_error(void) {
  return g_last_error.c_str();
}

int64_t sl_live_arrow_buffers(void) {
  return streamledger::arrow::live_arrow_buffers();
}

int64_t sl_live_arrow_schemas(void) {
  return streamledger::arrow::live_arrow_schemas();
}

int sl_shard_write_f32(const char* path,
                       uint64_t num_records,
                       uint32_t feature_dim,
                       const float* features,
                       const int64_t* labels) {
  clear_error();
  try {
    if (path == nullptr) {
      set_error("path must not be null");
      return -1;
    }
    streamledger::ShardWriter::write_shard(
        path, num_records, feature_dim, streamledger::DType::kFloat32,
        features, labels);
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

SLShardReader* sl_shard_open(const char* path, int verify_payload_crc) {
  clear_error();
  try {
    if (path == nullptr) {
      set_error("path must not be null");
      return nullptr;
    }
    auto reader = streamledger::MmapShardReader::open(path, verify_payload_crc != 0);
    return new SLShardReader{std::move(reader)};
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  }
}

void sl_shard_close(SLShardReader* reader) {
  delete reader;
}

uint64_t sl_shard_num_records(const SLShardReader* reader) {
  return reader ? reader->impl->num_records() : 0;
}

uint32_t sl_shard_feature_dim(const SLShardReader* reader) {
  return reader ? reader->impl->feature_dim() : 0;
}

uint32_t sl_shard_dtype(const SLShardReader* reader) {
  return reader ? static_cast<uint32_t>(reader->impl->dtype()) : 0;
}

uintptr_t sl_shard_features_data_ptr(const SLShardReader* reader,
                                     uint64_t start_row) {
  clear_error();
  try {
    if (reader == nullptr) {
      set_error("reader must not be null");
      return 0;
    }
    return reinterpret_cast<uintptr_t>(reader->impl->features_ptr(start_row));
  } catch (const std::exception& e) {
    set_error(e.what());
    return 0;
  }
}

uintptr_t sl_shard_labels_data_ptr(const SLShardReader* reader,
                                   uint64_t start_row) {
  clear_error();
  try {
    if (reader == nullptr) {
      set_error("reader must not be null");
      return 0;
    }
    return reinterpret_cast<uintptr_t>(reader->impl->labels_ptr(start_row));
  } catch (const std::exception& e) {
    set_error(e.what());
    return 0;
  }
}

int sl_shard_export_features_arrow(const SLShardReader* reader,
                                   uint64_t start_row,
                                   uint64_t count,
                                   struct ArrowArray* out_array,
                                   struct ArrowSchema* out_schema) {
  clear_error();
  try {
    if (reader == nullptr) {
      set_error("reader must not be null");
      return -1;
    }
    reader->impl->export_features_arrow(start_row, count, out_array, out_schema);
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

int sl_shard_export_labels_arrow(const SLShardReader* reader,
                                 uint64_t start_row,
                                 uint64_t count,
                                 struct ArrowArray* out_array,
                                 struct ArrowSchema* out_schema) {
  clear_error();
  try {
    if (reader == nullptr) {
      set_error("reader must not be null");
      return -1;
    }
    reader->impl->export_labels_arrow(start_row, count, out_array, out_schema);
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

int sl_shard_export_batch_arrow(const SLShardReader* reader,
                                uint64_t start_row,
                                uint64_t count,
                                struct ArrowArray* out_array,
                                struct ArrowSchema* out_schema) {
  clear_error();
  try {
    if (reader == nullptr) {
      set_error("reader must not be null");
      return -1;
    }
    reader->impl->export_batch_arrow(start_row, count, out_array, out_schema);
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

SLWebDatasetReader* sl_wds_open(const char* path) {
  clear_error();
  try {
    if (path == nullptr) {
      set_error("path must not be null");
      return nullptr;
    }
    auto reader = streamledger::WebDatasetTarReader::open(path);
    return new SLWebDatasetReader{std::move(reader)};
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  }
}

void sl_wds_close(SLWebDatasetReader* reader) {
  delete reader;
}

uint64_t sl_wds_num_samples(const SLWebDatasetReader* reader) {
  return reader ? reader->impl->num_samples() : 0;
}

uintptr_t sl_wds_sample_data_ptr(const SLWebDatasetReader* reader,
                                 uint64_t index) {
  clear_error();
  try {
    if (reader == nullptr) {
      set_error("reader must not be null");
      return 0;
    }
    return reinterpret_cast<uintptr_t>(reader->impl->sample_payload_ptr(index));
  } catch (const std::exception& e) {
    set_error(e.what());
    return 0;
  }
}

int sl_wds_export_sample_arrow(const SLWebDatasetReader* reader,
                               uint64_t index,
                               struct ArrowArray* out_array,
                               struct ArrowSchema* out_schema) {
  clear_error();
  try {
    if (reader == nullptr) {
      set_error("reader must not be null");
      return -1;
    }
    reader->impl->export_sample_arrow(index, out_array, out_schema);
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

int sl_wds_export_batch_arrow(const SLWebDatasetReader* reader,
                              uint64_t start,
                              uint64_t count,
                              struct ArrowArray* out_array,
                              struct ArrowSchema* out_schema) {
  clear_error();
  try {
    if (reader == nullptr) {
      set_error("reader must not be null");
      return -1;
    }
    reader->impl->export_batch_arrow(start, count, out_array, out_schema);
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

}  // extern "C"
