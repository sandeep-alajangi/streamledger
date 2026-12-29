# StreamLedger: Systems Architecture & Design Specification

## 1. Design Goals & Non-Goals

### Goals
1. **Zero-Copy Data Plane**: Deliver sharded feature and label tensors from OS page cache to PyArrow, NumPy, and PyTorch without redundant host copies, serialization, or Python GIL contention.
2. **Deterministic, Resumable, Distributed Execution**: Guarantee bit-exact batch ordering across multi-threaded workers, zero-coordinator rank/world-size partitioning, and exact mid-epoch checkpoint/resume.
3. **Zero Training–Serving Skew**: Compile declarative Python preprocessing pipelines into a single canonical, SHA-256-fingerprinted C++20 IR executed identically during training and online C++ serving.
4. **Non-Blocking Cryptographic Lineage**: Capture end-to-end `Dataset -> Shard -> TransformDAG -> Checkpoint` provenance off the critical path with ~1,000× RPC deduplication and Merkle tamper detection.
5. **Automated Bottleneck Pinpointing**: Correlate nanosecond host input stages with accelerator step boundaries to classify stalls automatically and export Chrome/Perfetto traces.

### Non-Goals
- Distributed cluster job scheduling or object-store replication (StreamLedger consumes local NVMe, mounted network filesystems, or pre-staged shard caches via POSIX `mmap`).
- Dynamic stateful Python UDFs inside the C++ DAG executor (stateful transforms belong in an offline preprocessing pass; StreamLedger's DAG IR intentionally restricts to deterministic, verifiable, fusible operators).

---

## 2. Binary & Wire Format Specifications

### 2.1 `SLSHARD1` Packed Binary Columnar Shard (`include/streamledger/shard_reader.hpp`)

```text
Offset  Size   Field              Invariant
──────  ─────  ─────────────────  ────────────────────────────────────────────
0x00    8B     magic              "SLSHARD1"
0x08    4B     version            1 (little-endian)
0x0C    4B     flags              0 (reserved)
0x10    8B     num_records        N
0x18    4B     feature_dim        D >= 1
0x1C    4B     dtype              1=float32, 2=int64, 3=uint8
0x20    8B     features_offset    >= 80, aligned to 64 bytes
0x28    8B     features_bytes     N * D * sizeof(dtype) (overflow-checked)
0x30    8B     labels_offset      >= 80, aligned to 64 bytes, non-overlapping
0x38    8B     labels_bytes       N * 8 (overflow-checked)
0x40    4B     features_crc32     IEEE 802.3 CRC32 over features payload
0x44    4B     labels_crc32       IEEE 802.3 CRC32 over labels payload
0x48    4B     header_crc32       IEEE 802.3 CRC32 over header bytes [0..72)
0x4C    4B     reserved           0
──────────────────────────────────────────────────────────────────────────────
[features_offset .. +features_bytes)   64B-aligned contiguous features [N, D]
[labels_offset   .. +labels_bytes)     64B-aligned contiguous int64 labels [N]
```

**Security & Integrity Validation (`MmapShardReader::open`)**:
- Validates magic, version, and `header_crc32` before trusting any offset or length.
- Performs checked multiplication (`__builtin_mul_overflow`) on `num_records * feature_dim * elem_size` and `num_records * 8`.
- Enforces `offset >= sizeof(ShardHeader)`, `offset % 64 == 0`, strict EOF containment, and non-overlapping `[features]` / `[labels]` sections.
- Optional full payload verification (`verify_payload_crc=true`) catches single-bit storage corruption immediately on open.

### 2.2 WebDataset POSIX `ustar` Reader (`WebDatasetTarReader`)
- `mmap`s `.tar` shards read-only and performs a single header-only $O(N)$ pass verifying POSIX `ustar` magic (`"ustar"` at offset 257) and header checksums.
- Groups sample members by stem (`<key>.<ext>` + `<key>.cls`).
- Exports single samples zero-copy directly into `mmap`, and multi-sample batches as Arrow `Struct("key": Utf8, "payload": LargeBinary, "label": Int64)` RecordBatches.

### 2.3 Canonical Preprocessing DAG IR (`SLDAG1` Binary & Canonical JSON)
- **JSON**: Deterministic sorted-key JSON with locale-independent `std::to_chars` float formatting and full `< 0x20` control-character escaping. Parser rejects trailing tokens, non-finite floats (`NaN`/`Inf`), and invalid operator invariants (`std <= 0`, `min > max`, `eps <= 0`).
- **Binary (`SLDAG1`)**: Exact IEEE-754 float32 bit patterns for sub-microsecond reload in C++ serving runtimes; parser bounds `reserve()` against remaining payload bytes to prevent OOM DoS on untrusted inputs and rejects trailing bytes.
- **Dual Cryptographic Hashes**: `CompiledDag` preserves both `logical_ir_hash` (pre-optimization specification) and `physical_ir_hash` (post-Map-Fusion plan), plus `content_operator_hash = SHA256(dataset_hash || ":" || logical_ir_hash)`.

### 2.4 Out-of-Process Lineage Collector Wire Protocol (`AF_UNIX`)
- Framing: `[uint32_le payload_bytes][uint32_le event_count][event_0 ... event_{k-1}]` capped at `64 MiB`.
- Server reply: `1 byte ACK (0xAC)` after full ingestion so `LineageClient::flush()` synchronizes deterministically while failed/offline sends are counted accurately in `failed_send_events`.

---

## 3. Concurrency, Lifetime, & Failure-Mode Architecture

| Component | Synchronization Primitive | Key Safety Invariant |
| :--- | :--- | :--- |
| **Arrow C ABI Buffers** | `std::shared_ptr<const void>` inside `ArrowArray::private_data` + RAII `ScopedArrowArray`/`ScopedArrowSchema` | Refcount keeps `MmapRegion` or `AlignedBuffer` alive until final consumer calls `release()`; strong exception safety under `bad_alloc`. |
| **Prefetch Reorder Ring** | Cache-line-padded `std::atomic<uint64_t> state` per slot + Dekker `seq_cst` waiter counters | Lock-free steady state; exact FIFO determinism across arbitrary worker counts; strict bounded RAM (`<= ring_capacity` batches in flight); clean mid-epoch cancellation without leaks or deadlocks. |
| **Lineage Client Hot Path** | `thread_local` MRU hit cache + `std::shared_mutex` transparent lookup + lock-free SPSC ring | Zero heap allocations and zero mutex contention on deduplicated worker reads; failed `try_push` does not poison `registered_shards_`; `SO_NOSIGPIPE` / `MSG_NOSIGNAL` prevents broken-pipe crashes. |
| **Lineage UDS Collector** | Single-thread non-blocking `O_NONBLOCK` `poll()` event loop over `listen_fd` + all `ClientConn`s | Idle or slow-loris clients never starve active clients and never deadlock `stop()` (shuts down cleanly in `<= 20 ms`). |
| **3-Phase Batch Combiner** | Disjoint input slicing (Phase 1) + per-thread partition matrix (Phase 2) + disjoint partition ownership (Phase 3) | Zero locks during all 3 phases; 100% bit-exact deterministic output via final `(job_id, shard_id, dag_hash_id)` sort. |

---

## 4. C ABI Boundary (`libstreamledger_c`)

All cross-language calls pass through `include/streamledger/c_api.h`:
- Opaque handles (`SLShardReader*`, `SLWebDatasetReader*`, `SLPrefetchEngine*`, `SLCompiledDag*`, `SLStallProfiler*`) hide C++ STL/ABI details completely.
- Every C entry point catches all C++ exceptions and records diagnostics in a `thread_local` buffer (`sl_last_error()`).
- Python classes initialize `_handle = None` before any fallible call so `__del__` teardown is always safe.
- `DagExecutor::execute_arrow_batch` strictly validates Arrow Struct `"+s"`, FixedSizeList `"+w:<D>"`, child `"f"` / `"l"` formats, zero `null_count`, non-zero slice `offset`s, empty 0-row slices, and checked buffer bounds.

---

## 5. Cross-Model Adversarial Review & Hardening Summary

Prior to final benchmarking, StreamLedger underwent an independent cross-model adversarial review (covering ASan/UBSan, TSan, fuzz/edge-case repros, and benchmark integrity). Every P0 and P1 finding was resolved with dedicated regression tests (commit `5f742b7`):

- **Disjoint `Clip` composition**: Fixed `clip(0, 1).clip(2, 3)` folding to exact constant `2.0` (`[lo2, lo2]`) and `clip(5, 6).clip(2, 3)` to `3.0` (`[hi2, hi2]`).
- **Arrow slice/dtype/null validation**: Added full `offset`, `null_count`, schema format, and empty-slice handling to `DagExecutor::execute_arrow_batch`.
- **NaN semantics in fused fast paths**: Matched `Affine -> Clip -> Relu` `NaN -> 0.0F` behavior identically to unfused execution.
- **Non-blocking UDS server**: Replaced blocking per-connection `recv()` with a multi-client `O_NONBLOCK` `poll()` state machine so idle clients cannot deadlock `stop()`.
- **Honest ping-pong RAM accounting**: Updated unfused DAG baseline to realistic 2-buffer ping-pong (`peak = 2 * N`, `churn = (K-1) * N`) instead of retaining all `K-1` buffers simultaneously.
- **Merkle second-preimage hardening**: Switched from trailing-leaf duplication to odd-leaf promotion + length-prefixed SHA-256 fields + strict ascending unique `shard_id` verification.
- **Input & socket hardening**: Checked overflow/alignment/non-overlap in `SLSHARD1`, `ustar` magic validation, `SO_NOSIGPIPE`/`MSG_NOSIGNAL`, bounded `reserve()`, trailing-byte rejection, `sig_atomic_t` daemon signal handler, and `allow_nan=False` in Python DSL.

---

## 6. Roadmap Extensions Architecture (Parquet, Linux `io_uring`, DuckDB Lineage SQL)

### 6.1 Apache Parquet Zero-Copy Column-Chunk Adapter (`python/streamledger/parquet_adapter.py`)
- Uses memory-mapped `pyarrow.parquet.ParquetFile` with projection pushdown (`columns=["features", "labels"]`) reading contiguous row-group column chunks (`FixedSizeList<float32, D>`, `Int64`).
- Batch slicing via `RecordBatch.slice(offset, count)` preserves exact zero-copy virtual buffer pointers across the Apache Arrow C Data Interface ABI (`sl_arrow_inspect_batch_ptrs` verifies `PyArrow buffer ptr == C++ ABI ptr == NumPy data_ptr == PyTorch data_ptr`).
- `ParquetPrefetchIterator` shares decoded row-group `RecordBatch`es across worker threads using a bounded single-flight cache (`_rg_cache` + per-key `threading.Event`), avoiding redundant row-group decodes while executing C++20 Map-Fused DAGs outside the Python GIL and preserving bit-exact `(file_index, row_group_index, record_offset)` JSON checkpoints.

### 6.2 Linux `io_uring` Async Direct-I/O Backend (`include/streamledger/io_uring_reader.hpp`, `src/readers/io_uring_reader.cpp`)
- Zero external library dependency: invokes `__NR_io_uring_setup` and `__NR_io_uring_enter` directly over `<linux/io_uring.h>`, mapping SQ/CQ rings (`IORING_FEAT_SINGLE_MMAP` aware) and SQEs with acquire/release atomic head/tail barriers (TSan-clean).
- `IoUringAsyncReader::probe_kernel_support()` detects runtime kernel/seccomp availability and automatically falls back to POSIX `pread` on macOS or kernels where `io_uring_setup` returns `ENOSYS`/`EPERM`/`EACCES`.
- Supports `O_DIRECT` 4 KiB-aligned zero-bounce reads (`AlignedDirectBuffer`) with transparent 4 KiB bounce staging for unaligned ranges (e.g., 64B-aligned `SLSHARD1` batch slices) and automatic fallback to buffered I/O on filesystems that reject `O_DIRECT` (e.g., `tmpfs`).
- Wired into `PrefetchEngine` (`IoBackend::kMmap`, `IoBackend::kIoUringDirect`, `IoBackend::kPosixPread`) using a lock-free thread-per-ring ownership model where each worker thread owns its own `IoUringShardReader` and submits `(features, labels)` reads together.

### 6.3 DuckDB SQL Bindings over Exported Merkle Lineage Graphs (`python/streamledger/lineage_sql.py`)
- Implements exact bit-compatible SHA-256 Merkle primitives matching `src/lineage/lineage_collector.cpp` (verified against C++ `sl_lineage_build_graph_json` / `LineageGraph::to_detailed_json()`).
- Ingests exported lineage graphs via zero-copy PyArrow Table bulk loads into four normalized DuckDB tables (`lineage_runs`, `shard_manifests`, `lineage_edges`, `merkle_proofs`) and registers four in-SQL cryptographic UDFs (`sl_shard_leaf_hash`, `sl_verify_merkle_proof`, `sl_dag_node_hash`, `sl_graph_root_hash`).
- Exposes first-class SQL helpers for `dataset_to_runs_provenance()`, `shard_blast_radius()` (corrupted-shard impact analysis with live Merkle proof verification), `dag_skew_audit()`, full end-to-end cryptographic tamper detection (`verify_all_runs_sql()`), zero-copy Arrow result export (`query_arrow()`), and Parquet catalog export (`export_parquet()`).
