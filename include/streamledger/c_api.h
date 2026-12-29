#ifndef STREAMLEDGER_C_API_H
#define STREAMLEDGER_C_API_H

#include <stddef.h>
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
typedef struct SLPrefetchEngine SLPrefetchEngine;
typedef struct SLCompiledDag SLCompiledDag;
typedef struct SLStallProfiler SLStallProfiler;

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

/// Creates a warm-start / lazy async C++20 PrefetchEngine over SLSHARD1 files.
/// Pass `resume_checkpoint_json = NULL` for a fresh epoch, or a checkpoint JSON
/// string returned by `sl_prefetch_checkpoint_json` for bit-exact resume.
SL_API SLPrefetchEngine* sl_prefetch_create(const char* const* shard_paths,
                                            size_t num_shards,
                                            uint64_t batch_size,
                                            size_t num_workers,
                                            size_t prefetch_depth,
                                            int warm_start,
                                            int shuffle_shards,
                                            uint64_t epoch,
                                            uint64_t seed,
                                            uint32_t rank,
                                            uint32_t world_size,
                                            uint64_t simulated_io_delay_us,
                                            const char* resume_checkpoint_json);

SL_API void sl_prefetch_destroy(SLPrefetchEngine* engine);

/// Pulls the next deterministic zero-copy Arrow RecordBatch.
/// Returns 1 on batch, 0 on EOF, -1 on error (check sl_last_error).
SL_API int sl_prefetch_next(SLPrefetchEngine* engine,
                            struct ArrowArray* out_array,
                            struct ArrowSchema* out_schema,
                            uint64_t* out_batch_id,
                            uint64_t* out_io_ns,
                            uint64_t* out_produce_ns);

/// Serializes the exact deterministic checkpoint JSON into `out_buf`.
/// Returns required byte length (excluding NUL), or -1 on error.
SL_API int64_t sl_prefetch_checkpoint_json(const SLPrefetchEngine* engine,
                                           char* out_buf,
                                           size_t buf_size);

SL_API uint64_t sl_prefetch_total_batches(const SLPrefetchEngine* engine);
SL_API uint64_t sl_prefetch_first_batch_wait_ns(const SLPrefetchEngine* engine);

/// Creates a warm-start PrefetchEngine that executes a compiled C++20 DAG
/// directly inside background worker threads (zero Python/GIL overhead).
SL_API SLPrefetchEngine* sl_prefetch_create_with_dag(
    const char* const* shard_paths,
    size_t num_shards,
    uint64_t batch_size,
    size_t num_workers,
    size_t prefetch_depth,
    int warm_start,
    int shuffle_shards,
    uint64_t epoch,
    uint64_t seed,
    uint32_t rank,
    uint32_t world_size,
    uint64_t simulated_io_delay_us,
    const char* resume_checkpoint_json,
    const char* dag_json,
    int enable_fusion);

/// Compiles a canonical DAG JSON specification with optional Map-Fusion pass.
SL_API SLCompiledDag* sl_dag_compile_json(const char* dag_json, int enable_fusion);
SL_API void sl_dag_destroy(SLCompiledDag* dag);

SL_API const char* sl_dag_logical_hash(const SLCompiledDag* dag);
SL_API const char* sl_dag_physical_hash(const SLCompiledDag* dag);
SL_API size_t sl_dag_num_logical_ops(const SLCompiledDag* dag);
SL_API size_t sl_dag_num_physical_ops(const SLCompiledDag* dag);

/// Executes a compiled DAG over contiguous float32 [num_rows, feature_dim].
SL_API int sl_dag_execute_f32(const SLCompiledDag* dag,
                              const float* input,
                              float* output,
                              size_t num_rows,
                              uint32_t feature_dim,
                              int use_fused,
                              uint64_t* out_peak_intermediate_bytes,
                              uint64_t* out_total_allocated_bytes,
                              uint64_t* out_num_passes,
                              uint64_t* out_elapsed_ns);

/// Executes a compiled DAG over an Apache Arrow RecordBatch ("features", "labels").
SL_API int sl_dag_execute_arrow_batch(const SLCompiledDag* dag,
                                      const struct ArrowArray* in_batch,
                                      const struct ArrowSchema* in_schema,
                                      struct ArrowArray* out_batch,
                                      struct ArrowSchema* out_schema,
                                      int use_fused);

/// Automated GPU/MPS input-stall profiler with Chrome/Perfetto JSON export.
SL_API SLStallProfiler* sl_profiler_create(const char* run_name);
SL_API void sl_profiler_destroy(SLStallProfiler* profiler);
SL_API void sl_profiler_record_step(SLStallProfiler* profiler,
                                    uint64_t step_id,
                                    uint64_t batch_rows,
                                    uint64_t step_start_ns,
                                    uint64_t worker_io_ns,
                                    uint64_t worker_preproc_ns,
                                    uint64_t queue_wait_ns,
                                    uint64_t h2d_copy_ns,
                                    uint64_t device_compute_ns);
SL_API int64_t sl_profiler_report_json(const SLStallProfiler* profiler,
                                       char* out_buf,
                                       size_t buf_size);
SL_API int sl_profiler_write_trace(const SLStallProfiler* profiler,
                                   const char* path,
                                   size_t max_steps);

/// Returns 1 if native Linux io_uring syscalls are permitted on this kernel, 0 otherwise.
SL_API int sl_io_uring_available(void);

/// Creates a warm-start PrefetchEngine with explicit I/O backend selection:
///   io_backend: 0 = mmap (default), 1 = Linux io_uring direct-I/O (auto-fallback), 2 = POSIX pread.
SL_API SLPrefetchEngine* sl_prefetch_create_with_backend(
    const char* const* shard_paths,
    size_t num_shards,
    uint64_t batch_size,
    size_t num_workers,
    size_t prefetch_depth,
    int warm_start,
    int shuffle_shards,
    uint64_t epoch,
    uint64_t seed,
    uint32_t rank,
    uint32_t world_size,
    uint64_t simulated_io_delay_us,
    const char* resume_checkpoint_json,
    const char* dag_json,
    int enable_fusion,
    uint32_t io_backend,
    int use_direct_io,
    uint32_t io_uring_queue_depth);

/// Inspects an incoming Arrow C Data Interface RecordBatch ("features": FixedSizeList<f32, D>,
/// "labels": Int64) and returns the exact effective virtual addresses C++ reads (accounting
/// for slice offsets). Used to prove zero-copy provenance from Parquet column chunks into C++.
SL_API int sl_arrow_inspect_batch_ptrs(const struct ArrowArray* in_batch,
                                       const struct ArrowSchema* in_schema,
                                       uintptr_t* out_feat_ptr,
                                       uintptr_t* out_lbl_ptr,
                                       uint64_t* out_num_rows,
                                       uint32_t* out_feature_dim);

/// Builds a cryptographic Merkle LineageGraph in C++ and writes its detailed JSON
/// (including sorted shards, leaf hashes, and O(log S) Merkle proofs) into `out_buf`.
/// Returns required byte length (excluding NUL), or -1 on error.
SL_API int64_t sl_lineage_build_graph_json(const char* job_id,
                                           const char* dispatcher_id,
                                           const char* dataset_id,
                                           const char* const* shard_ids,
                                           const uint64_t* shard_num_records,
                                           const uint32_t* shard_crc32s,
                                           size_t num_shards,
                                           const char* dag_logical_hash,
                                           const char* dag_physical_hash,
                                           const char* checkpoint_id,
                                           const char* checkpoint_payload_hash,
                                           uint64_t checkpoint_batches_consumed,
                                           int include_proofs,
                                           char* out_buf,
                                           size_t buf_size);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // STREAMLEDGER_C_API_H
