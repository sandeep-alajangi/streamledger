#include "streamledger/c_api.h"

#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "streamledger/arrow_c_abi.h"
#include "streamledger/dag_ir.hpp"
#include "streamledger/io_uring_reader.hpp"
#include "streamledger/lineage_client.hpp"
#include "streamledger/prefetch_engine.hpp"
#include "streamledger/shard_reader.hpp"
#include "streamledger/stall_profiler.hpp"

struct SLShardReader {
  std::unique_ptr<streamledger::MmapShardReader> impl;
};

struct SLWebDatasetReader {
  std::unique_ptr<streamledger::WebDatasetTarReader> impl;
};

struct SLPrefetchEngine {
  std::unique_ptr<streamledger::PrefetchEngine> impl;
};

struct SLCompiledDag {
  streamledger::CompiledDag impl;
};

struct SLStallProfiler {
  streamledger::StallProfiler impl;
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

SLPrefetchEngine* sl_prefetch_create(const char* const* shard_paths,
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
                                     const char* resume_checkpoint_json) {
  clear_error();
  try {
    if (shard_paths == nullptr || num_shards == 0) {
      set_error("shard_paths must be non-empty");
      return nullptr;
    }
    streamledger::PrefetchConfig cfg;
    cfg.shard_paths.reserve(num_shards);
    for (size_t i = 0; i < num_shards; ++i) {
      if (shard_paths[i] == nullptr) {
        set_error("shard_paths contains null entry");
        return nullptr;
      }
      cfg.shard_paths.emplace_back(shard_paths[i]);
    }
    cfg.batch_size = batch_size;
    cfg.num_workers = num_workers;
    cfg.prefetch_depth = prefetch_depth;
    cfg.warm_start = (warm_start != 0);
    cfg.shuffle_shards = (shuffle_shards != 0);
    cfg.epoch = epoch;
    cfg.seed = seed;
    cfg.rank = rank;
    cfg.world_size = world_size;
    cfg.simulated_io_delay_us = simulated_io_delay_us;

    std::unique_ptr<streamledger::PrefetchEngine> engine;
    if (resume_checkpoint_json != nullptr && resume_checkpoint_json[0] != '\0') {
      auto ckpt = streamledger::PrefetchCheckpoint::from_json(resume_checkpoint_json);
      engine = std::make_unique<streamledger::PrefetchEngine>(std::move(cfg), ckpt);
    } else {
      engine = std::make_unique<streamledger::PrefetchEngine>(std::move(cfg));
    }
    return new SLPrefetchEngine{std::move(engine)};
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  }
}

void sl_prefetch_destroy(SLPrefetchEngine* engine) {
  delete engine;
}

int sl_prefetch_next(SLPrefetchEngine* engine,
                     struct ArrowArray* out_array,
                     struct ArrowSchema* out_schema,
                     uint64_t* out_batch_id,
                     uint64_t* out_io_ns,
                     uint64_t* out_produce_ns) {
  clear_error();
  try {
    if (engine == nullptr || out_array == nullptr || out_schema == nullptr) {
      set_error("engine, out_array, and out_schema must not be null");
      return -1;
    }
    auto batch = engine->impl->next();
    if (!batch.has_value()) {
      return 0;
    }
    *out_array = batch->array.release_to_caller();
    *out_schema = batch->schema.release_to_caller();
    if (out_batch_id != nullptr) {
      *out_batch_id = batch->global_batch_id;
    }
    if (out_io_ns != nullptr) {
      *out_io_ns = batch->io_ready_ns >= batch->produce_start_ns
                       ? (batch->io_ready_ns - batch->produce_start_ns)
                       : 0;
    }
    if (out_produce_ns != nullptr) {
      *out_produce_ns = batch->produce_end_ns >= batch->produce_start_ns
                            ? (batch->produce_end_ns - batch->produce_start_ns)
                            : 0;
    }
    return 1;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

int64_t sl_prefetch_checkpoint_json(const SLPrefetchEngine* engine,
                                    char* out_buf,
                                    size_t buf_size) {
  clear_error();
  try {
    if (engine == nullptr) {
      set_error("engine must not be null");
      return -1;
    }
    const std::string json = engine->impl->checkpoint().to_json();
    if (out_buf != nullptr && buf_size > 0) {
      const size_t to_copy = std::min(json.size(), buf_size - 1);
      std::memcpy(out_buf, json.data(), to_copy);
      out_buf[to_copy] = '\0';
    }
    return static_cast<int64_t>(json.size());
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

uint64_t sl_prefetch_total_batches(const SLPrefetchEngine* engine) {
  return engine ? engine->impl->total_batches() : 0;
}

uint64_t sl_prefetch_first_batch_wait_ns(const SLPrefetchEngine* engine) {
  return engine ? engine->impl->first_batch_wait_ns() : 0;
}

SLPrefetchEngine* sl_prefetch_create_with_dag(const char* const* shard_paths,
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
                                              int enable_fusion) {
  clear_error();
  try {
    if (shard_paths == nullptr || num_shards == 0) {
      set_error("shard_paths must be non-empty");
      return nullptr;
    }
    streamledger::PrefetchConfig cfg;
    cfg.shard_paths.reserve(num_shards);
    for (size_t i = 0; i < num_shards; ++i) {
      if (shard_paths[i] == nullptr) {
        set_error("shard_paths contains null entry");
        return nullptr;
      }
      cfg.shard_paths.emplace_back(shard_paths[i]);
    }
    cfg.batch_size = batch_size;
    cfg.num_workers = num_workers;
    cfg.prefetch_depth = prefetch_depth;
    cfg.warm_start = (warm_start != 0);
    cfg.shuffle_shards = (shuffle_shards != 0);
    cfg.epoch = epoch;
    cfg.seed = seed;
    cfg.rank = rank;
    cfg.world_size = world_size;
    cfg.simulated_io_delay_us = simulated_io_delay_us;

    if (dag_json != nullptr && dag_json[0] != '\0') {
      auto graph = streamledger::DagGraph::from_json(dag_json);
      auto compiled = std::make_shared<streamledger::CompiledDag>(
          streamledger::DagCompiler::compile(graph, enable_fusion != 0));
      const bool use_fused = (enable_fusion != 0);
      cfg.transform_hook = [compiled, use_fused](streamledger::PrefetchedBatch& batch) {
        streamledger::arrow::ScopedArrowArray out_arr;
        streamledger::arrow::ScopedArrowSchema out_schema;
        streamledger::DagExecutor::execute_arrow_batch(
            *compiled, batch.array.get(), batch.schema.get(),
            out_arr.get(), out_schema.get(), use_fused);
        batch.array = std::move(out_arr);
        batch.schema = std::move(out_schema);
      };
    }

    std::unique_ptr<streamledger::PrefetchEngine> engine;
    if (resume_checkpoint_json != nullptr && resume_checkpoint_json[0] != '\0') {
      auto ckpt = streamledger::PrefetchCheckpoint::from_json(resume_checkpoint_json);
      engine = std::make_unique<streamledger::PrefetchEngine>(std::move(cfg), ckpt);
    } else {
      engine = std::make_unique<streamledger::PrefetchEngine>(std::move(cfg));
    }
    return new SLPrefetchEngine{std::move(engine)};
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  }
}

SLCompiledDag* sl_dag_compile_json(const char* dag_json, int enable_fusion) {
  clear_error();
  try {
    if (dag_json == nullptr) {
      set_error("dag_json must not be null");
      return nullptr;
    }
    auto graph = streamledger::DagGraph::from_json(dag_json);
    auto compiled = streamledger::DagCompiler::compile(graph, enable_fusion != 0);
    return new SLCompiledDag{std::move(compiled)};
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  }
}

void sl_dag_destroy(SLCompiledDag* dag) {
  delete dag;
}

const char* sl_dag_logical_hash(const SLCompiledDag* dag) {
  return dag ? dag->impl.logical_ir_hash.c_str() : "";
}

const char* sl_dag_physical_hash(const SLCompiledDag* dag) {
  return dag ? dag->impl.physical_ir_hash.c_str() : "";
}

size_t sl_dag_num_logical_ops(const SLCompiledDag* dag) {
  return dag ? dag->impl.logical_graph.ops.size() : 0;
}

size_t sl_dag_num_physical_ops(const SLCompiledDag* dag) {
  return dag ? dag->impl.physical_graph.ops.size() : 0;
}

int sl_dag_execute_f32(const SLCompiledDag* dag,
                       const float* input,
                       float* output,
                       size_t num_rows,
                       uint32_t feature_dim,
                       int use_fused,
                       uint64_t* out_peak_intermediate_bytes,
                       uint64_t* out_total_allocated_bytes,
                       uint64_t* out_num_passes,
                       uint64_t* out_elapsed_ns) {
  clear_error();
  try {
    if (dag == nullptr || input == nullptr || output == nullptr) {
      set_error("dag, input, and output must not be null");
      return -1;
    }
    streamledger::DagExecMetrics metrics;
    streamledger::DagExecutor::execute(
        dag->impl, input, output, num_rows, feature_dim, use_fused != 0, &metrics);
    if (out_peak_intermediate_bytes) *out_peak_intermediate_bytes = metrics.peak_intermediate_bytes;
    if (out_total_allocated_bytes) *out_total_allocated_bytes = metrics.total_allocated_bytes;
    if (out_num_passes) *out_num_passes = metrics.num_memory_passes;
    if (out_elapsed_ns) *out_elapsed_ns = metrics.elapsed_ns;
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

int sl_dag_execute_arrow_batch(const SLCompiledDag* dag,
                               const struct ArrowArray* in_batch,
                               const struct ArrowSchema* in_schema,
                               struct ArrowArray* out_batch,
                               struct ArrowSchema* out_schema,
                               int use_fused) {
  clear_error();
  try {
    if (dag == nullptr) {
      set_error("dag must not be null");
      return -1;
    }
    streamledger::DagExecutor::execute_arrow_batch(
        dag->impl, in_batch, in_schema, out_batch, out_schema, use_fused != 0);
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

SLStallProfiler* sl_profiler_create(const char* run_name) {
  clear_error();
  try {
    const std::string name = run_name ? std::string(run_name) : "streamledger_run";
    return new SLStallProfiler{streamledger::StallProfiler(name)};
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  }
}

void sl_profiler_destroy(SLStallProfiler* profiler) {
  delete profiler;
}

void sl_profiler_record_step(SLStallProfiler* profiler,
                             uint64_t step_id,
                             uint64_t batch_rows,
                             uint64_t step_start_ns,
                             uint64_t worker_io_ns,
                             uint64_t worker_preproc_ns,
                             uint64_t queue_wait_ns,
                             uint64_t h2d_copy_ns,
                             uint64_t device_compute_ns) {
  if (profiler == nullptr) return;
  streamledger::StepTimingRecord rec;
  rec.step_id = step_id;
  rec.batch_rows = batch_rows;
  rec.step_start_ns = step_start_ns;
  rec.worker_io_ns = worker_io_ns;
  rec.worker_preproc_ns = worker_preproc_ns;
  rec.queue_wait_ns = queue_wait_ns;
  rec.h2d_copy_ns = h2d_copy_ns;
  rec.device_compute_ns = device_compute_ns;
  profiler->impl.record_step(rec);
}

int64_t sl_profiler_report_json(const SLStallProfiler* profiler,
                                char* out_buf,
                                size_t buf_size) {
  clear_error();
  try {
    if (profiler == nullptr) {
      set_error("profiler must not be null");
      return -1;
    }
    const std::string json = profiler->impl.analyze().to_json();
    if (out_buf != nullptr && buf_size > 0) {
      const size_t to_copy = std::min(json.size(), buf_size - 1);
      std::memcpy(out_buf, json.data(), to_copy);
      out_buf[to_copy] = '\0';
    }
    return static_cast<int64_t>(json.size());
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

int sl_profiler_write_trace(const SLStallProfiler* profiler,
                            const char* path,
                            size_t max_steps) {
  clear_error();
  try {
    if (profiler == nullptr || path == nullptr) {
      set_error("profiler and path must not be null");
      return -1;
    }
    profiler->impl.write_chrome_trace_json(path, max_steps);
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

int sl_io_uring_available(void) {
  return streamledger::IoUringAsyncReader::probe_kernel_support().supported ? 1 : 0;
}

SLPrefetchEngine* sl_prefetch_create_with_backend(const char* const* shard_paths,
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
                                                  uint32_t io_uring_queue_depth) {
  clear_error();
  try {
    if (shard_paths == nullptr || num_shards == 0) {
      set_error("shard_paths must be non-empty");
      return nullptr;
    }
    streamledger::PrefetchConfig cfg;
    cfg.shard_paths.reserve(num_shards);
    for (size_t i = 0; i < num_shards; ++i) {
      if (shard_paths[i] == nullptr) {
        set_error("shard_paths contains null entry");
        return nullptr;
      }
      cfg.shard_paths.emplace_back(shard_paths[i]);
    }
    cfg.batch_size = batch_size;
    cfg.num_workers = num_workers;
    cfg.prefetch_depth = prefetch_depth;
    cfg.warm_start = (warm_start != 0);
    cfg.shuffle_shards = (shuffle_shards != 0);
    cfg.epoch = epoch;
    cfg.seed = seed;
    cfg.rank = rank;
    cfg.world_size = world_size;
    cfg.simulated_io_delay_us = simulated_io_delay_us;
    if (io_backend == 1) {
      cfg.io_backend = streamledger::IoBackend::kIoUringDirect;
    } else if (io_backend == 2) {
      cfg.io_backend = streamledger::IoBackend::kPosixPread;
    } else {
      cfg.io_backend = streamledger::IoBackend::kMmap;
    }
    cfg.use_direct_io = (use_direct_io != 0);
    cfg.io_uring_queue_depth = io_uring_queue_depth > 0 ? io_uring_queue_depth : 32;

    if (dag_json != nullptr && dag_json[0] != '\0') {
      auto graph = streamledger::DagGraph::from_json(dag_json);
      auto compiled = std::make_shared<streamledger::CompiledDag>(
          streamledger::DagCompiler::compile(graph, enable_fusion != 0));
      const bool use_fused = (enable_fusion != 0);
      cfg.transform_hook = [compiled, use_fused](streamledger::PrefetchedBatch& batch) {
        streamledger::arrow::ScopedArrowArray out_arr;
        streamledger::arrow::ScopedArrowSchema out_schema;
        streamledger::DagExecutor::execute_arrow_batch(
            *compiled, batch.array.get(), batch.schema.get(),
            out_arr.get(), out_schema.get(), use_fused);
        batch.array = std::move(out_arr);
        batch.schema = std::move(out_schema);
      };
    }

    std::unique_ptr<streamledger::PrefetchEngine> engine;
    if (resume_checkpoint_json != nullptr && resume_checkpoint_json[0] != '\0') {
      auto ckpt = streamledger::PrefetchCheckpoint::from_json(resume_checkpoint_json);
      engine = std::make_unique<streamledger::PrefetchEngine>(std::move(cfg), ckpt);
    } else {
      engine = std::make_unique<streamledger::PrefetchEngine>(std::move(cfg));
    }
    return new SLPrefetchEngine{std::move(engine)};
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  }
}

int sl_arrow_inspect_batch_ptrs(const struct ArrowArray* in_batch,
                                const struct ArrowSchema* in_schema,
                                uintptr_t* out_feat_ptr,
                                uintptr_t* out_lbl_ptr,
                                uint64_t* out_num_rows,
                                uint32_t* out_feature_dim) {
  clear_error();
  try {
    if (in_batch == nullptr || in_schema == nullptr) {
      set_error("in_batch and in_schema must not be null");
      return -1;
    }
    if (in_schema->format == nullptr || std::strcmp(in_schema->format, "+s") != 0 ||
        in_batch->n_children < 2 || in_schema->n_children < 2 ||
        in_batch->children == nullptr || in_schema->children == nullptr) {
      set_error("Expected Struct ('+s') RecordBatch with at least 2 columns");
      return -1;
    }
    const ArrowSchema* feat_sc = in_schema->children[0];
    const ArrowSchema* lbl_sc = in_schema->children[1];
    if (feat_sc == nullptr || lbl_sc == nullptr || feat_sc->format == nullptr ||
        std::strncmp(feat_sc->format, "+w:", 3) != 0 ||
        feat_sc->n_children != 1 || feat_sc->children == nullptr ||
        feat_sc->children[0] == nullptr || feat_sc->children[0]->format == nullptr ||
        std::strcmp(feat_sc->children[0]->format, "f") != 0 ||
        lbl_sc->format == nullptr || std::strcmp(lbl_sc->format, "l") != 0) {
      set_error("Expected features FixedSizeList<float32> and labels Int64");
      return -1;
    }
    const uint32_t dim = static_cast<uint32_t>(std::stoul(feat_sc->format + 3));
    const ArrowArray* feat_list = in_batch->children[0];
    const ArrowArray* lbl_arr = in_batch->children[1];
    if (feat_list == nullptr || lbl_arr == nullptr || feat_list->n_children != 1 ||
        feat_list->children == nullptr || feat_list->children[0] == nullptr) {
      set_error("Malformed Arrow child arrays");
      return -1;
    }
    const ArrowArray* feat_flat = feat_list->children[0];
    if (feat_flat->n_buffers < 2 || lbl_arr->n_buffers < 2 ||
        feat_flat->buffers == nullptr || lbl_arr->buffers == nullptr) {
      set_error("Arrow primitive arrays missing data buffers");
      return -1;
    }
    const uint64_t num_rows = static_cast<uint64_t>(in_batch->length);
    const uint64_t batch_off = static_cast<uint64_t>(in_batch->offset);
    const uint64_t eff_row_off = batch_off + static_cast<uint64_t>(feat_list->offset);
    const uint64_t eff_flat_off =
        eff_row_off * static_cast<uint64_t>(dim) + static_cast<uint64_t>(feat_flat->offset);
    const uint64_t eff_lbl_off = batch_off + static_cast<uint64_t>(lbl_arr->offset);

    const float* feat_p =
        feat_flat->buffers[1] ? (static_cast<const float*>(feat_flat->buffers[1]) + eff_flat_off)
                              : nullptr;
    const int64_t* lbl_p =
        lbl_arr->buffers[1] ? (static_cast<const int64_t*>(lbl_arr->buffers[1]) + eff_lbl_off)
                            : nullptr;

    if (out_feat_ptr) *out_feat_ptr = reinterpret_cast<uintptr_t>(feat_p);
    if (out_lbl_ptr) *out_lbl_ptr = reinterpret_cast<uintptr_t>(lbl_p);
    if (out_num_rows) *out_num_rows = num_rows;
    if (out_feature_dim) *out_feature_dim = dim;
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

int64_t sl_lineage_build_graph_json(const char* job_id,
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
                                    size_t buf_size) {
  clear_error();
  try {
    if (!job_id || !dispatcher_id || !dataset_id || !dag_logical_hash ||
        !dag_physical_hash || !checkpoint_id || !checkpoint_payload_hash) {
      set_error("Required string arguments must not be null");
      return -1;
    }
    std::vector<streamledger::ShardManifest> manifests;
    manifests.reserve(num_shards);
    for (size_t i = 0; i < num_shards; ++i) {
      if (!shard_ids || !shard_ids[i] || !shard_num_records || !shard_crc32s) {
        set_error("Shard manifest arrays must not be null when num_shards > 0");
        return -1;
      }
      manifests.push_back(streamledger::ShardManifest{
          shard_ids[i], shard_num_records[i], shard_crc32s[i]});
    }
    const auto graph = streamledger::MerkleLineage::build_graph(
        job_id, dispatcher_id, dataset_id, std::move(manifests),
        dag_logical_hash, dag_physical_hash, checkpoint_id,
        checkpoint_payload_hash, checkpoint_batches_consumed);
    const std::string json = graph.to_detailed_json(include_proofs != 0);
    if (out_buf != nullptr && buf_size > 0) {
      const size_t to_copy = std::min(json.size(), buf_size - 1);
      std::memcpy(out_buf, json.data(), to_copy);
      out_buf[to_copy] = '\0';
    }
    return static_cast<int64_t>(json.size());
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  }
}

}  // extern "C"
