#ifndef STREAMLEDGER_C_API_H
#define STREAMLEDGER_C_API_H

#include <stdint.h>

#include "streamledger/arrow_c_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SL_API __attribute__((visibility("default")))
#else
#define SL_API
#endif

typedef struct SLShardReader SLShardReader;
typedef struct SLWebDatasetReader SLWebDatasetReader;

/// Returns thread-local human-readable error message from the last failed call.
SL_API const char* sl_last_error(void);

/// Diagnostic refcount counters for verifying zero-leak Arrow C ABI lifecycle.
SL_API int64_t sl_live_arrow_buffers(void);
SL_API int64_t sl_live_arrow_schemas(void);

/// Writes a float32 SLSHARD1 file (utility for tests and Python data generation).
/// Returns 0 on success, non-zero on error.
SL_API int sl_shard_write_f32(const char* path,
                              uint64_t num_records,
                              uint32_t feature_dim,
                              const float* features,
                              const int64_t* labels);

/// Opens an mmap SLSHARD1 reader. Returns NULL on error (inspect sl_last_error).
SL_API SLShardReader* sl_shard_open(const char* path, int verify_payload_crc);
SL_API void sl_shard_close(SLShardReader* reader);

SL_API uint64_t sl_shard_num_records(const SLShardReader* reader);
SL_API uint32_t sl_shard_feature_dim(const SLShardReader* reader);
SL_API uint32_t sl_shard_dtype(const SLShardReader* reader);

/// Exact mmap virtual addresses for zero-copy pointer equality assertions.
SL_API uintptr_t sl_shard_features_data_ptr(const SLShardReader* reader,
                                            uint64_t start_row);
SL_API uintptr_t sl_shard_labels_data_ptr(const SLShardReader* reader,
                                          uint64_t start_row);

/// Exports flat features [start_row, start_row + count) * feature_dim via Arrow C ABI.
SL_API int sl_shard_export_features_arrow(const SLShardReader* reader,
                                          uint64_t start_row,
                                          uint64_t count,
                                          struct ArrowArray* out_array,
                                          struct ArrowSchema* out_schema);

/// Exports int64 labels [start_row, start_row + count) via Arrow C ABI.
SL_API int sl_shard_export_labels_arrow(const SLShardReader* reader,
                                        uint64_t start_row,
                                        uint64_t count,
                                        struct ArrowArray* out_array,
                                        struct ArrowSchema* out_schema);

/// Exports a Struct RecordBatch ("features": FixedSizeList, "labels": Int64).
SL_API int sl_shard_export_batch_arrow(const SLShardReader* reader,
                                       uint64_t start_row,
                                       uint64_t count,
                                       struct ArrowArray* out_array,
                                       struct ArrowSchema* out_schema);

/// Opens a POSIX ustar WebDataset .tar shard reader.
SL_API SLWebDatasetReader* sl_wds_open(const char* path);
SL_API void sl_wds_close(SLWebDatasetReader* reader);
SL_API uint64_t sl_wds_num_samples(const SLWebDatasetReader* reader);
SL_API uintptr_t sl_wds_sample_data_ptr(const SLWebDatasetReader* reader,
                                        uint64_t index);

/// Exports a single tar sample payload as zero-copy uint8 ArrowArray.
SL_API int sl_wds_export_sample_arrow(const SLWebDatasetReader* reader,
                                      uint64_t index,
                                      struct ArrowArray* out_array,
                                      struct ArrowSchema* out_schema);

/// Exports a batch of tar samples as a RecordBatch ("key", "payload", "label").
SL_API int sl_wds_export_batch_arrow(const SLWebDatasetReader* reader,
                                     uint64_t start,
                                     uint64_t count,
                                     struct ArrowArray* out_array,
                                     struct ArrowSchema* out_schema);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // STREAMLEDGER_C_API_H
