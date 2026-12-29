# StreamLedger: Measured Benchmarks & Reproducibility Report

> **Strict Integrity Guarantee**: Every number in this document was measured directly on the hardware below and persisted verbatim in [`benchmarks/results/summary.json`](../benchmarks/results/summary.json) and [`benchmarks/results/benchmark_summary.csv`](../benchmarks/results/benchmark_summary.csv). Zero numbers are extrapolated or synthetic.

---

## 1. Hardware & Software Testbed

| Parameter | Value |
| :--- | :--- |
| **Machine / SoC** | Apple M5 Pro (`arm64`) — 18 CPU cores, 48.0 GiB unified memory |
| **OS** | macOS 26.5.1 (`Darwin arm64`) |
| **Compiler** | Apple Clang 21.0.0 (`-std=c++20 -O3 -mcpu=native`) |
| **Build / Test Presets** | `release-native`, `debug-asan` (`-fsanitize=address,undefined`), `debug-tsan` (`-fsanitize=thread`) |
| **Python / ML Stack** | Python 3.12.16 · PyTorch 2.16.0 (MPS enabled) · PyArrow 27.0.0 · NumPy 2.6.0 |

**Sanitizer & Test Verification Status**:
- `ctest --preset debug-asan`: **5/5 suites passed** (`test_readers`, `test_prefetch`, `test_dag`, `test_lineage`, `test_profiler`), 0 leaks, 0 UB.
- `ctest --preset debug-tsan`: **5/5 suites passed**, 0 data races across lock-free rings, prefetch pool, UDS server, and 3-phase combiner.
- `ctest --preset release-native`: **5/5 suites passed**.
- `pytest -v tests/`: **8/8 Python integration & regression tests passed**.

---

## 2. Benchmark 1 — Zero-Copy Apache Arrow C ABI Ingest

### 2.1 Native C++20 Ingest (`1.0 GiB` total: 8 shards × 32,768 × 256 float32 × 4 passes, batch 512)
Touches every 64-byte cache line of every exported batch to simulate full downstream consumption.

| Reader Implementation | Throughput (GB/s) | Speedup | Zero-Copy Pointer Equality |
| :--- | ---: | ---: | :---: |
| Buffered `std::ifstream` copy-per-batch | `6.86 GB/s` | `1.00×` | No |
| **StreamLedger `MmapShardReader` + Arrow C ABI** | **`15.07 GB/s`** | **`2.20×`** | **Verified (`true`)** |

### 2.2 Python End-to-End Ingest (`64 MiB`: 4 shards × 16,384 × 256 float32, batch 512 → PyTorch Tensor)

| Reader Implementation | Throughput (GB/s) | Speedup | Exact `torch.data_ptr() == mmap_ptr` |
| :--- | ---: | ---: | :---: |
| Naive Python `open` + `read` + `frombuffer().copy()` + `torch.tensor` | `7.56 GB/s` | `1.00×` | No |
| **StreamLedger `ShardReader` → Arrow C ABI → NumPy → PyTorch** | **`29.75 GB/s`** | **`3.94×`** | **Verified (`true`)** |

---

## 3. Benchmark 2 — Warm-Start Prefetching & Deterministic Crash-Resume

Evaluated over 8 shards (128 batches of 64 rows, 4 workers, `prefetch_depth=8`) with a realistic 12 ms cold storage fetch latency and 30 ms model-init window (5-trial mean):

| Mode | Step-0 First-Batch Wait | Reduction vs Cold | Crash-Resume Equivalence |
| :--- | ---: | ---: | :---: |
| Lazy Cold-Start (`warm_start=false`) | `14.640 ms` | `1.0×` | — |
| **Warm-Start (`warm_start=true`)** | **`0.0074 ms` (`7.4 µs`)** | **`1,967× faster`** | **100% bit-exact (128 / 128 batches)** |

![Ingest, Warm-Start, and End-to-End PyTorch MPS Throughput](assets/throughput_and_warmstart.png)

---

## 4. Benchmark 3 — Map-Fusion DAG Compiler & Native C++20 Executor

5-stage canonical ML preprocessing pipeline: `Scale(1/255) → Offset(-0.45) → Normalize(0.10, 0.25) → Clip(-3, 3) → Relu`.
`DagCompiler` compiles **5 logical ops → 1 physical `FusedChain(Affine, Clip, Relu)`**.

### 4.1 Native C++20 Execution (`32 MiB` tensor: `32,768 × 256` float32, 20 repeats)

| Executor | Memory Passes | Peak Live Temp RAM | Total Temp Alloc Churn | Effective Bandwidth | Speedup | Max Abs Diff |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| C++20 Unfused (realistic 2-buf ping-pong) | `5` | `64.0 MiB` | `128.0 MiB` | `21.19 GB/s` | `1.00×` | baseline |
| **C++20 Map-Fused Single-Pass** | **`1`** | **`0 B`** | **`0 B`** | **`73.69 GB/s`** | **`3.48×`** | **`2.38 × 10⁻⁷`** |

### 4.2 Python `map()` vs Native C++20 DAG (`1 MiB` tensor: `4,096 × 64` float32)

| Executor | Wall Time (ms) | Speedup vs Python `map()` | Peak Temp RAM |
| :--- | ---: | ---: | ---: |
| Pure Python row-wise `map()` | `48.685 ms` | `1.0×` | Python objects |
| C++20 Unfused DAG (ping-pong) | `0.084 ms` | `580×` | `2.0 MiB` (`4.0 MiB` churn) |
| **C++20 Map-Fused DAG** | **`0.029 ms`** | **`1,672×`** (`2.88×` vs unfused) | **`0 B`** |

---

## 5. Benchmark 4 — Cryptographic Lineage Collector & 3-Phase Combiner

### 5.1 Live Out-of-Process UDS Collector (32 Shards × 1,000 Worker Batch Reads = 32,000 Reads)

| Metric | Measured Result |
| :--- | :--- |
| Iterator-init RPC dedup ratio | **`1,000.0×` exact** (`32,000` reads → `32` shard registrations) |
| Merkle graph verification (`Dataset → Shards → DAG → Checkpoint`) | **Verified (`true`)** |
| Single-bit shard CRC32 tamper detection | **Detected & rejected (`true`)** |

### 5.2 Offline Batch Combiner on `10,000,000` Raw Worker Events (`320 MB` → `10,000` Unique Edges)

| Combiner Implementation | Wall Time (ms) | Breakdown | Speedup | Bit-Exact Equivalence |
| :--- | ---: | :--- | ---: | :---: |
| Naive unpartitioned global `std::sort` + scan | `418.01 ms` | Single-threaded global sort over 320 MB | `1.00×` | baseline |
| **3-Phase Hash-Partitioned Pre-Dedup (8T / 64 parts)** | **`16.71 ms`** | **Phase 1: `15.12 ms`** (10M → 80K partials) · **Phase 2: `0.97 ms`** · **Phase 3: `0.63 ms`** | **`25.02×`** | **100% exact (`10,000 / 10,000` edges)** |

![Map-Fusion Roofline Gains and 10M-Event 3-Phase Lineage Combiner](assets/dag_fusion_and_combiner.png)

---

## 6. Benchmark 5 — End-to-End PyTorch MPS Training & Automated Stall Attribution

Workload: 4-layer MLP (`256 → 1024 → 1024 → 1024 → 10`), `CrossEntropyLoss` + `AdamW`, batch size `256`, 80 training steps on Apple M5 Pro **MPS** with explicit `torch.mps.synchronize()` boundaries. The PyTorch baseline caches open file handles per worker (`__getstate__` spawn-safe) and applies the identical 5-stage preprocessing math.

### 6.1 End-to-End Training Throughput

| Input Pipeline | Throughput (steps/s) | Speedup (StreamLedger vs Baseline) | Notes |
| :--- | ---: | ---: | :--- |
| PyTorch `DataLoader(num_workers=4)` — cold epoch | `104.55 steps/s` | **`3.85×`** | Includes **`525.10 ms`** macOS `spawn` worker startup on step 0 |
| PyTorch `DataLoader(num_workers=0)` — cached handles | `235.07 steps/s` | **`1.71×`** | Single-process Python per-sample read + NumPy transform |
| PyTorch `DataLoader(num_workers=4)` — steady state | `337.22 steps/s` | **`1.19×`** | Timed strictly after step-0 worker spawn completes |
| **`StreamLedgerLoader` (`warm_start=True`, 4 C++20 workers, Map-Fused DAG)** | **`402.56 steps/s`** | **Baseline winner** | Mean exposed `queue_wait = 0.038 ms` (`37.6 µs`), zero Python GIL |

### 6.2 Automated StallProfiler Validation (110 / 110 Steps = 100% Pinpoint Accuracy)

| Experiment Scenario | Steps | Mean `worker_io` | Mean `worker_preproc` | Mean `queue_wait` | Mean `h2d_copy` | Mean `device_compute` | Accel Util % | Attributed Cause (Steps) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Healthy StreamLedger (MPS)** | 80 | `0.014 ms` | `0.040 ms` | `0.038 ms` | `0.392 ms` | `2.048 ms` | **`82.66%`** | **`DEVICE_COMPUTE` (80/80)** |
| **Injected Storage I/O Stall** (`12 ms`, 1 worker) | 15 | `15.032 ms` | `0.066 ms` | `11.853 ms` | `1.035 ms` | `2.676 ms` | `17.19%` | **`STORAGE_IO` (15/15)** |
| **Injected CPU Preproc Stall** (Python `map()`) | 15 | `0.013 ms` | `12.184 ms` | `12.260 ms` | `1.045 ms` | `3.506 ms` | `20.85%` | **`CPU_PREPROC` (15/15)** |

![Automated GPU/MPS Input-Stall Profiler Attribution](assets/stall_profiler_attribution.png)

### 6.3 Perfetto Trace Inspection

The healthy MPS training trace is persisted at [`benchmarks/results/streamledger_trace.json`](../benchmarks/results/streamledger_trace.json) (**43,457 bytes** — compact enough for instant GitHub viewing and Perfetto loading):
1. Open [ui.perfetto.dev](https://ui.perfetto.dev).
2. Drag and drop `benchmarks/results/streamledger_trace.json`.
3. Inspect the five correlated swimlanes (`Storage I/O`, `CPU Preproc`, `Prefetch Queue Wait`, `H2D Transfer`, `Device Compute`).

---

## 7. High-Scale Stress Suite (100M-Event Lineage & 8.0 GiB Out-of-Core Corpus)

Executed on Apple M5 Pro (18 cores, 48.0 GiB unified memory, APFS NVMe) using `build/release-native/streamledger_scale_bench` with Part 1 and Part 2 run in **isolated processes** so physical memory footprints are completely uncontaminated. All raw data is persisted in [`benchmarks/results/scale_stress_100m.json`](../benchmarks/results/scale_stress_100m.json); all temporary 8 GiB shards in `/tmp/streamledger_stress` were deleted immediately after benchmarking.

![100M-Event Lineage Scaling and 8.0 GiB Out-of-Core Corpus Streaming](assets/scale_stress_100m.png)

### 7.1 Lineage 3-Phase Combiner Scaling (`1M → 10M → 50M → 100M` Raw Events, Exact 1,000× Dedup)

| Raw Events | Stream Size | Unique Edges | Naive Global Sort | 3-Phase Combiner (16T / 64 Parts) | Speedup | Throughput | Bit-Exact |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `1,000,000` | `32 MB` | `1,000` | `51.87 ms` | **`1.90 ms`** (`P1: 1.07 / P2: 0.63 / P3: 0.20`) | **`27.33×`** | `526.9 M ev/s` (`15.70 GiB/s`) | **Yes** |
| `10,000,000` | `320 MB` | `10,000` | `416.48 ms` | **`11.75 ms`** (`P1: 9.58 / P2: 1.52 / P3: 0.65`) | **`35.45×`** | **`851.1 M ev/s`** (`25.36 GiB/s`) | **Yes** |
| `50,000,000` | `1.60 GB` | `50,000` | `2,366.18 ms` | **`74.97 ms`** (`P1: 69.19 / P2: 2.59 / P3: 3.19`) | **`31.56×`** | `666.9 M ev/s` (`19.88 GiB/s`) | **Yes** |
| **`100,000,000`** | **`3.20 GB`** | **`100,000`** | **`5,144.14 ms`** | **`190.12 ms`** (`P1: 180.10 / P2: 3.55 / P3: 6.46`) | **`27.06×`** | **`526.0 M ev/s`** (`15.68 GiB/s`) | **Yes** |

**100M-Event (3.2 GB) Thread Scaling (`1T → 16T`, 64 Partitions)**:

| Threads | Wall Time | Phase 1 (Pre-Dedup) | Phase 2 (Partition) | Phase 3 (Reduce) | Throughput | Scaling vs 1T |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1T` | `703.86 ms` | `695.14 ms` | `1.10 ms` | `7.62 ms` | `142.1 M ev/s` (`4.23 GiB/s`) | `1.00×` |
| `4T` | `326.32 ms` | `318.49 ms` | `1.46 ms` | `6.38 ms` | `306.4 M ev/s` (`9.13 GiB/s`) | `2.16×` |
| `8T` | `235.13 ms` | `226.75 ms` | `2.01 ms` | `6.37 ms` | `425.3 M ev/s` (`12.68 GiB/s`) | `2.99×` |
| **`16T`** | **`183.38 ms`** | **`173.18 ms`** | **`3.84 ms`** | **`6.36 ms`** | **`545.3 M ev/s`** (**`16.25 GiB/s`**) | **`3.84×`** |

- **Microarchitectural Observation**: Peak throughput reaches **`851.1 M events/s`** at 10M events (`10,000` unique keys $\approx 1.3\text{ MiB}$ hash table, strictly L2-resident per core), tapering to **`545.3 M events/s`** at 100M events where `100,000` unique keys ($\sim 16\text{ MiB}$ per thread-local table $\times 16$ threads) spill past per-core L2 into shared SLC/DRAM random-access bandwidth.
- **Cryptographic Verification at 100M Scale**: Building, verifying, and single-bit tamper-testing the Merkle-rooted `LineageGraph` over **2,500 unique shards** from job `1000` completed in **`4.31 ms`** (`merkle_100m_verified: true`, `merkle_100m_tamper_detected: true`). Peak combiner process RSS (including 3.2 GB input + 3.2 GB naive-sort copy): `10.22 GiB`.

### 7.2 8.0 GiB Multi-Shard Out-of-Core Corpus Streaming (`64 × 128 MiB SLSHARD1`, 4 MiB Batches, `prefetch_depth=16`)

Corpus generation (including full IEEE 802.3 CRC32 checksums over 8.0 GiB): `10.88 s` (`0.735 GiB/s`).
Single-thread buffered `std::ifstream` copy baseline across 8.0 GiB: **`6.58 GiB/s`**.
*(Note on macOS `fcntl(F_NOCACHE)` reads immediately following write: APFS returns recently written UBC-resident pages without disk eviction, measuring `22.17 GiB/s` (1T) and `54.84 GiB/s` (8T); true cold NAND throughput requires reboot or root `purge`.)*

| Worker Threads | Zero-Copy Arrow `mmap` (8.0 GiB) | Warm Prefetch + 5-Stage Map-Fused DAG (8.0 GiB) | Wall Time (8.0 GiB) | Peak Private `phys_footprint` | Streaming Delta vs Baseline (`162.5 MiB`) |
| :---: | ---: | ---: | ---: | ---: | ---: |
| `1T` | `13.96 GiB/s` (`2.12×` vs buf) | `11.60 GiB/s` | `0.690 s` | `167.0 MiB` | **`+4.5 MiB`** |
| `4T` | `45.07 GiB/s` (`6.85×` vs buf) | `28.00 GiB/s` | `0.286 s` | `179.4 MiB` | **`+16.9 MiB`** |
| `8T` | `66.25 GiB/s` (`10.07×` vs buf) | `33.37 GiB/s` | `0.240 s` | `226.2 MiB` | **`+63.7 MiB`** (`≈ 16 × 4 MiB` ring cap!) |
| **`16T`** | **`86.62 GiB/s`** (**`13.16×`** vs buf) | **`39.94 GiB/s`** | **`0.200 s`** | **`241.6 MiB`** | **`+79.1 MiB`** (**103.6× smaller** than 8,192 MiB corpus!) |

Notice how accurately `task_vm_info.phys_footprint` confirms Little's Law bounded backpressure: streaming an entire **8,192 MiB** dataset with 5-stage Map-Fused preprocessing and deterministic FIFO ordering adds only **`+63.7 MiB` (8T)** to **`+79.1 MiB` (16T)** of private memory — matching the theoretical `prefetch_depth × batch_size = 16 × 4 MiB = 64 MiB` cap almost to the megabyte!

---

## 8. Portable Cloud NVIDIA GPU Validation (`cloud/run_gpu_bench.py`)

To validate StreamLedger on any 1x–4x NVIDIA CUDA machine (A100, H100, L4, RTX 4090) with pinned-memory non-blocking H2D stream overlap, exact `torch.cuda.Event` kernel timing, and deterministic DDP rank/world-size sharding:

```bash
# Build native C++20 release library on Linux x86_64/arm64
cmake --preset release-native && cmake --build --preset release-native -j

# 1x GPU
PYTHONPATH=python python cloud/run_gpu_bench.py --steps 200 --batch-size 512

# 4x GPU DistributedDataParallel (zero-coordinator deterministic sharding)
PYTHONPATH=python torchrun --nproc_per_node=4 cloud/run_gpu_bench.py --steps 200 --batch-size 512
```

*(Script audited and verified for syntax, clean no-CUDA exit, context-managed `StallProfiler`, and multi-stream `record_stream()` safety; live CUDA execution requires an NVIDIA GPU host.)*

---

## 9. Roadmap Extensions Benchmark Suite (Linux 6.18 x86_64 · 4-core Intel Xeon)

> **Hardware Profile Separation**: Sections 1–7 above were measured on **Apple M5 Pro (`arm64`, 18 cores, 48 GiB)**. All numbers in this section were measured natively on **Linux 6.18.65 x86_64 · 4-core Intel Xeon @ 2.30 GHz (AVX2/FMA) · 15 GiB RAM** (GCC 13.3.0 `-O3 -march=native`, Python 3.12.16, PyArrow 27.0.0, DuckDB 2.0.1, PyTorch 2.16.0 CPU) and persisted verbatim in [`benchmarks/results/extensions_x86_64.json`](../benchmarks/results/extensions_x86_64.json).

**Linux x86_64 Verification Matrix**: `debug-asan` (**6/6**), `debug-tsan` (**6/6**), `release-native` (**6/6**), `pytest` (**15/15**), 0 compiler warnings, 0 pytest warnings.

### 9.1 Extension #2a — Apache Parquet Zero-Copy Column-Chunk Adapter (`64 MiB`: 4 Shards × 16,384 × 256 `float32`, `row_group_size=4096`, `batch_size=512`)

| Pipeline Mode | Throughput (GB/s) | Wall Time (ms) | Speedup vs Naive | Pointer Provenance / Notes |
| :--- | ---: | ---: | ---: | :--- |
| Naive Parquet `read_table` + copy + `torch.tensor` | `0.0172 GB/s` | `3,895.0 ms` | `1.00×` | Copies every batch into Python/NumPy/Torch |
| **StreamLedger `ParquetColumnChunkReader` (Arrow C ABI → Torch)** | **`0.1818 GB/s`** | **`369.2 ms`** | **`10.55×`** | **Verified exact `PyArrow ptr == C++ ptr == NumPy ptr == Torch ptr`** |
| **StreamLedger `ParquetPrefetchIterator` (4W, warm-start, 5-stage C++20 Fused DAG)** | **`0.1103 GB/s`** | **`608.2 ms`** | **`6.41×`** | Single-flight RG cache, `15.1 ms` step-0 wait, resumable JSON checkpoints |

### 9.2 Extension #2b — Linux `io_uring` Async Direct-I/O Backend (Native Linux 6.18 + `O_DIRECT` Active)

`IoUringAsyncReader::probe_kernel_support()` verified native Linux 6.18 `io_uring` kernel support (`direct_io_active: true`, no seccomp fallback; all checksums bit-exact):

| Benchmark Workload (`O_DIRECT`, 4 KiB-aligned zero-bounce) | POSIX `pread` (`O_DIRECT`) | **Native Linux `io_uring` (QD=32)** | Speedup | Syscall Reduction |
| :--- | ---: | ---: | ---: | ---: |
| **4 KiB Strided Random Read (`32 MiB`, 8,192 ops)** | `1,370 IOPS` (`0.0056 GB/s`, `5,979 ms`, `8,192` syscalls) | **`7,737 IOPS`** (`0.0317 GB/s`, `1,059 ms`, **`256` syscalls**) | **`5.65×`** | **`32.0×`** |
| **64 KiB Chunked Read (`128 MiB`, 2,048 ops)** | `67.8 MB/s` (`1,980 ms`, `2,048` syscalls) | **`308.7 MB/s`** (`434.8 ms`, **`64` syscalls**) | **`4.55×`** | **`32.0×`** |

**4-Worker `PrefetchEngine` + 5-Stage Map-Fused DAG (`128 MiB`, 4 × 32 MiB `SLSHARD1`, 256 batches)**:
- Zero-copy `mmap` (warm page cache): **`5.869 GB/s`** (`22.9 ms`)
- POSIX `pread` (`O_DIRECT`, 4 workers): **`0.751 GB/s`** (`178.7 ms`)
- Native `io_uring` (`O_DIRECT`, 4 workers, 2 SQEs/batch): **`0.209 GB/s`** (`641.8 ms`)
- *Honest systems takeaway*: Batched `io_uring` delivers **4.55×–5.65×** throughput gains and **32×** syscall reduction at high queue depths (`QD=32`, ideal for cold NVMe random/chunked scans), whereas small `QD=2` unaligned `O_DIRECT` slices over warm datasets remain faster via zero-copy `mmap`.

### 9.3 Extension #2c — DuckDB SQL Query Bindings over Exported Merkle Lineage Graphs

Catalog scale: **100 training runs × 64 shards = 6,400 shard manifests + 6,400 O(log S) Merkle inclusion proofs** built via C++20 `sl_lineage_build_graph_json` and loaded into DuckDB 2.0.1 via zero-copy PyArrow Table bulk ingestion:

| Operation / SQL Query | Measured Latency (ms) | Verification / Result |
| :--- | ---: | :--- |
| C++20 Merkle Graph Construction (100 runs, 6,400 proofs) | `1,610.2 ms` | Bit-exact parity between C++ `MerkleLineage` & Python UDFs |
| DuckDB Bulk Arrow Table Ingestion (6,400 manifests + 6,400 proofs) | **`421.6 ms`** | Zero-copy Arrow `INSERT SELECT` across 4 normalized tables |
| `dataset_to_runs_provenance("corpus_v0")` | **`15.1 ms`** | 20 runs traced with aggregated shard counts & Merkle roots |
| `shard_blast_radius("shard_00_0007")` (incl. live `sl_verify_merkle_proof` UDF) | **`13.3 ms`** | 20 affected downstream runs & checkpoints identified |
| `dag_skew_audit()` | **`7.85 ms`** | Automatically flags dataset groups with >1 distinct DAG hash |
| `verify_all_runs_sql()` (Full Cryptographic Audit: 6,400 leaves + 6,400 proofs + 100 roots) | **`481.6 ms`** | `100/100` clean verified; single-bit CRC32 tamper caught on exact job (`train_job_0042`) |
