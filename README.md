# StreamLedger

**A clean-room, C++20 high-throughput ML input pipeline with zero-copy Apache Arrow C Data Interface ingestion, warm-start deterministic prefetching, Map-Fused preprocessing DAGs, cryptographic Merkle data lineage, and automated GPU/MPS input-stall profiling.**

Built from first principles in C++20 and Python using strictly open-source standards (**Apache Arrow C Data Interface ABI**, **POSIX ustar WebDataset `.tar`**, **PyTorch**, **FIPS 180-4 SHA-256**, **Unix Domain Sockets**, and **Chrome/Perfetto JSON**).

---

## Headline Measured Benchmarks (Apple M5 Pro · 18 Cores · 48 GiB · PyTorch 2.16 MPS)

All numbers below are **real, reproducible measurements** captured in [`benchmarks/results/summary.json`](benchmarks/results/summary.json) (see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for methodology and raw tables):

| Subsystem / Benchmark | Baseline | **StreamLedger** | Measured Gain / Proof |
| :--- | :--- | :--- | :--- |
| **Zero-Copy Arrow Ingest (Python → Torch)** | `7.56 GB/s` (naive Python reader) | **`29.75 GB/s`** (Arrow C ABI → `torch`) | **3.94× faster**, exact `data_ptr == mmap_ptr` |
| **Zero-Copy Arrow Ingest (C++20, 1 GiB)** | `6.86 GB/s` (buffered `ifstream` copy) | **`15.07 GB/s`** (`mmap` + Arrow C ABI) | **2.20× faster**, 0 heap copies |
| **Step-0 First-Batch Latency** | `14.64 ms` (cold) / `525.10 ms` (PyTorch `nw=4` spawn) | **`7.4 µs`** (`warm_start=true`) | **1,967× lower** cold step-0 wait |
| **Deterministic Crash-Resume** | Re-run epoch from start | **JSON `(shard_idx, record_offset)` cursor** | **100% bit-exact** across 128/128 batches |
| **5-Stage Map-Fused DAG (32 MiB Tensor)** | `21.19 GB/s`, `64 MiB` peak / `128 MiB` churn | **`73.69 GB/s`**, **`0 B` peak / `0 B` churn** | **3.48× vs unfused C++**, **1,672× vs Python `map()`** |
| **10M-Event Lineage Batch Combiner** | `418.01 ms` (naive global sort) | **`16.71 ms`** (3-phase 8T / 64 parts) | **25.02× faster**, **1,000×** UDS RPC dedup, tamper-evident Merkle root |
| **100M-Event Stress Combiner (3.2 GB)** | `5,144.1 ms` (naive global sort) | **`183.4 ms`** (3-phase 16T / 64 parts) | **27.1×–28.1× faster**, **`545.3 M events/s`** (**`16.25 GiB/s`**), 100% bit-exact |
| **8.0 GiB Out-of-Core Corpus (`64 × 128 MiB`)** | `6.58 GiB/s` (buffered copy 1T) | **`86.62 GiB/s`** (Arrow `mmap` 16T) · **`39.94 GiB/s`** (Warm Prefetch + Fused DAG 16T) | **13.2×** ingest · **8.0 GiB** streamed in **`0.200 s`** using **`241.6 MiB`** phys footprint (`+79.1 MiB` delta) |
| **PyTorch MPS Training (4-Layer 1024-MLP)** | `235.1` (`nw=0`) / `337.2` (`nw=4` steady) / `104.6` (`nw=4` cold) steps/s | **`402.6 steps/s`** (`warm_start` + C++ fused DAG) | **1.71× vs `nw=0`**, **1.19× vs steady `nw=4`**, **3.85× vs cold `nw=4`** |
| **Automated MPS/GPU Stall Profiler** | Manual trace inspection | **110 / 110 steps auto-attributed (100%)** | Pinpoints `DEVICE_COMPUTE` (82.7% util), `STORAGE_IO`, & `CPU_PREPROC` |

---

## Measured Performance Overview

![Ingest, Warm-Start, and End-to-End PyTorch MPS Throughput](docs/assets/throughput_and_warmstart.png)

![Map-Fusion Roofline Gains and 10M-Event 3-Phase Lineage Combiner](docs/assets/dag_fusion_and_combiner.png)

![100M-Event Lineage Scaling and 8.0 GiB Out-of-Core Corpus Streaming](docs/assets/scale_stress_100m.png)

![Automated GPU/MPS Input-Stall Profiler Attribution](docs/assets/stall_profiler_attribution.png)

---

## Architecture

```mermaid
flowchart LR
    subgraph Storage["1. Zero-Copy Storage Layer (C++20)"]
        SHARD["SLSHARD1 Packed Columnar\n(64B-aligned mmap + CRC32)"]
        WDS["WebDataset POSIX ustar .tar\n(Header-Indexed mmap)"]
    end

    subgraph Pipeline["2. Warm-Start Async Engine & Fused DAG (GIL-Free)"]
        PLAN["Deterministic Rank/World Plan\n(SplitMix64 + JSON Checkpoints)"]
        WORKERS["C++20 Worker Pool\n(warm_start=true)"]
        DAG["DAG Compiler + Map-Fusion\n(Affine Fold + Single-Pass SIMD\nSHA-256 Content+Op Hash)"]
        RING["Sequence-Indexed Lock-Free\nReorder Ring (Bounded Backpressure)"]
    end

    subgraph Bridge["3. Apache Arrow C Data Interface ABI"]
        ABI["ArrowArray / ArrowSchema\n(Refcounted MmapRegion / AlignedBuffer)"]
        TORCH["PyArrow -> NumPy -> PyTorch\n(Verified Zero-Copy data_ptr)"]
    end

    subgraph Control["4. Out-of-Process Lineage & Stall Observability"]
        SPSC["Lock-Free SPSC Ring\n(1,000x Iterator-Init Dedup)"]
        UDS["AF_UNIX Non-Blocking Daemon\n+ 3-Phase Batch Combiner\n+ Merkle Lineage Graph"]
        PROF["Nanosecond StallProfiler\n(STORAGE_IO / CPU_PREPROC /\nH2D_COPY / DEVICE_COMPUTE\n-> Perfetto JSON)"]
    end

    SHARD --> WORKERS
    WDS --> ABI
    PLAN --> WORKERS
    WORKERS --> DAG --> RING --> ABI --> TORCH
    PLAN -. "1 RPC / shard" .-> SPSC --> UDS
    RING -. "worker_io_ns / preproc_ns" .-> PROF
    TORCH -. "queue_wait / h2d / compute" .-> PROF
```

---

## 60-Second Quickstart

### 1. Build & Run All Unit + Sanitizer Tests (ASan/UBSan, TSan, Release)

```bash
# Release native build (recommended for Python bindings & benchmarks)
cmake --preset release-native
cmake --build --preset release-native -j
ctest --preset release-native --output-on-failure

# Memory & undefined-behavior sanitizer verification
cmake --preset debug-asan && cmake --build --preset debug-asan -j && ctest --preset debug-asan --output-on-failure

# ThreadSanitizer race-freedom verification (lock-free rings, prefetch pool, UDS server, 3-phase combiner)
cmake --preset debug-tsan && cmake --build --preset debug-tsan -j && ctest --preset debug-tsan --output-on-failure

# Python zero-copy Arrow C ABI, DAG DSL, and profiler tests
PYTHONPATH=python pytest -v tests/
```

### 2. Zero-Copy PyTorch Training + Verified Fused DAG + Stall Profiler

```python
import time, torch
from streamledger import StreamLedgerLoader, StallProfiler, TransformDAG

# Canonical preprocessing DAG compiled once to native Map-Fused C++20 (zero training-serving skew)
dag = (
    TransformDAG("imagenet_norm_v1")
    .scale(1.0 / 255.0)
    .offset(-0.45)
    .normalize(mean=0.10, std=0.25)
    .clip(-3.0, 3.0)
    .relu()
)

with StreamLedgerLoader(
    shard_paths=["shard_00.slshard", "shard_01.slshard"],
    batch_size=256,
    num_workers=4,
    prefetch_depth=8,
    warm_start=True,        # Background C++20 prefetch starts immediately
    shuffle_shards=True,
    rank=0,
    world_size=1,
    dag=dag,                # Executes outside Python GIL in 1 DRAM pass, 0 B temp RAM
) as loader, StallProfiler("train_run") as profiler:
    for step, (x, y) in enumerate(loader):
        # x, y are zero-copy PyTorch tensors backed by refcounted C++ Arrow buffers
        if step == 50:
            ckpt_json = loader.checkpoint_json()  # Bit-exact resumable (shard, offset) cursor
        ...
    profiler.write_chrome_trace("benchmarks/results/streamledger_trace.json")
```

### 3. Reproduce All Benchmarks (Apple Silicon MPS/CPU or Portable 1x–4x NVIDIA CUDA)

```bash
# Local Apple Silicon / CPU full benchmark + charts
PYTHONPATH=python python benchmarks/run_benchmarks.py
python benchmarks/plot_benchmarks.py

# Portable 1x-4x NVIDIA CUDA GPU validation (pinned H2D overlap + CUDA Events + DDP sharding)
torchrun --nproc_per_node=4 cloud/run_gpu_bench.py --steps 200 --batch-size 512
```

Open `benchmarks/results/streamledger_trace.json` (`43.5 KB`) directly in [ui.perfetto.dev](https://ui.perfetto.dev) to inspect correlated host I/O, fused DAG, queue-wait, H2D transfer, and MPS compute swimlanes.

---

## Learn From First Principles — Reading & Commit Guide

For the full narrative walkthrough, math derivations, and systems trade-offs behind StreamLedger, read the companion engineering deep dive:
**[Zero-Copy ML Data Pipelines & Cryptographic Data Lineage From First Principles](https://sandeep-alajangi.github.io/posts/streamledger-zero-copy-data-lineage.html)**

Walk the repository bottom-up in exact build order:

| Step | Topic & Milestone | Key Source Files | Deep-Dive Docs |
| :--- | :--- | :--- | :--- |
| **1** | **Zero-Copy Arrow C ABI & Sharded Readers** (`SLSHARD1` + WebDataset `.tar`) | [`arrow_c_abi.h`](include/streamledger/arrow_c_abi.h), [`shard_reader.cpp`](src/readers/shard_reader.cpp), [`arrow_bridge.py`](python/streamledger/arrow_bridge.py) | [`docs/FIRST_PRINCIPLES.md`](docs/FIRST_PRINCIPLES.md#1-zero-copy-memory-ownership-across-the-apache-arrow-c-data-interface) |
| **2** | **Warm-Start Async Prefetch, Lock-Free Reorder Ring & Checkpoints** | [`prefetch_engine.hpp`](include/streamledger/prefetch_engine.hpp), [`prefetch_engine.cpp`](src/prefetch/prefetch_engine.cpp) | [`docs/FIRST_PRINCIPLES.md`](docs/FIRST_PRINCIPLES.md#2-warm-start-prefetching--littles-law-queue-sizing) |
| **3** | **Verified DAG IR, SHA-256 Hashing & Map-Fusion Roofline Pass** | [`dag_ir.hpp`](include/streamledger/dag_ir.hpp), [`dag_compiler.cpp`](src/dag/dag_compiler.cpp), [`dag.py`](python/streamledger/dag.py) | [`docs/FIRST_PRINCIPLES.md`](docs/FIRST_PRINCIPLES.md#3-map-fusion-and-the-memory-roofline-model) |
| **4** | **Out-of-Process UDS Lineage (1,000× Dedup), Merkle Proofs & 3-Phase Combiner** | [`lineage_client.hpp`](include/streamledger/lineage_client.hpp), [`lineage_collector.cpp`](src/lineage/lineage_collector.cpp), [`batch_combiner.cpp`](src/lineage/batch_combiner.cpp) | [`docs/FIRST_PRINCIPLES.md`](docs/FIRST_PRINCIPLES.md#4-cryptographic-lineage-1000-dedup--3-phase-combining) |
| **5** | **Automated GPU/MPS Input-Stall Profiler & End-to-End Benchmarks** | [`stall_profiler.hpp`](include/streamledger/stall_profiler.hpp), [`stall_profiler.cpp`](src/profiler/stall_profiler.cpp), [`run_benchmarks.py`](benchmarks/run_benchmarks.py) | [`docs/DESIGN.md`](docs/DESIGN.md) · [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) · [`docs/DEEP_DIVE_QA.md`](docs/DEEP_DIVE_QA.md) |

---

## Current Status & Roadmap (Next Steps)

### Completed & Verified on Apple M5 Pro (18 Cores · 48 GiB · macOS arm64)
- **Milestones 1–5 + Cross-Model Adversarial Review Hardening**: All C++20 readers (`SLSHARD1` + WebDataset `.tar`), Apache Arrow C Data Interface bridge, warm-start lock-free reorder prefetch engine + JSON checkpoints, SHA-256 verified Map-Fused DAG compiler/executor, out-of-process `AF_UNIX` Merkle lineage daemon + 3-phase combiner, and automated GPU/MPS input-stall profiler are complete and pushed to `main`.
- **Verification Matrix (Apple M5 Pro)**: `debug-asan` (**5/5**), `debug-tsan` (**5/5**), `release-native` (**5/5**), `pytest` (**8/8**), 0 compiler warnings (`-Wall -Wextra -Wpedantic`), 0 clean-room IP issues.
- **High-Scale Stress Proof (`benchmarks/results/scale_stress_100m.json`)**:
  - **100,000,000 raw lineage events (3.2 GB)**: `5,144.1 ms` naive sort → **`183.4 ms`** 3-phase 16T (**`545.3 M events/s`**, **`16.25 GiB/s`**, 100% bit-exact over 100,000 edges; 2,500-shard Merkle graph verified & tamper-tested in `4.31 ms`).
  - **8.0 GiB out-of-core corpus (`64 × 128 MiB SLSHARD1`)**: **`86.62 GiB/s`** zero-copy Arrow `mmap` (16T) and **`39.94 GiB/s`** warm-start prefetch + 5-stage Map-Fused DAG (`0.200 s` wall time) with **`241.6 MiB`** peak `phys_footprint` (`+79.1 MiB` streaming delta at `prefetch_depth=16`).

### Completed & Verified Roadmap Extensions (Linux 6.18 x86_64 · 4-core Intel Xeon @ 2.30 GHz · 15 GiB RAM)

All extension measurements below were captured natively on **Linux 6.18 x86_64 · 4-core Intel Xeon @ 2.30 GHz · 15 GiB RAM** (GCC 13.3, PyArrow 27.0, DuckDB 2.0.1, PyTorch 2.16 CPU) and persisted verbatim in [`benchmarks/results/extensions_x86_64.json`](benchmarks/results/extensions_x86_64.json) (see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md#9-roadmap-extensions-benchmark-suite-linux-618-x86_64--4-core-intel-xeon) for full tables):

- **Extension #2a — Apache Parquet Zero-Copy Column-Chunk Adapter** ([`parquet_adapter.py`](python/streamledger/parquet_adapter.py)):
  - Memory-mapped row-group column-chunk reader + `ParquetPrefetchIterator` (warm-start, SplitMix64 shuffle, DDP sharding, resumable JSON checkpoints, single-flight row-group cache) feeding directly into C++20 Map-Fused DAGs across the Arrow C Data Interface.
  - Verified exact virtual address provenance (`PyArrow ptr == C++ ABI ptr == NumPy ptr == PyTorch ptr`), achieving **`10.55×` speedup** over naive Parquet copy (`0.1818 GB/s` vs `0.0172 GB/s` on 64 MiB corpus) and `0.1103 GB/s` end-to-end with 4 workers + 5-stage fused C++20 DAG (`15.1 ms` step-0 wait).
- **Extension #2b — Linux `io_uring` Async Direct-I/O Backend** ([`io_uring_reader.hpp`](include/streamledger/io_uring_reader.hpp), [`io_uring_reader.cpp`](src/readers/io_uring_reader.cpp)):
  - Zero-dependency C++20 `IoUringAsyncReader` using direct Linux syscalls (`__NR_io_uring_setup`, `__NR_io_uring_enter`) with batched `IORING_OP_READ` SQE/CQE rings, 4 KiB-aligned `O_DIRECT` zero-bounce buffers (plus automatic bounce staging for unaligned slices), automatic graceful fallback to POSIX `pread` on macOS or seccomp-restricted kernels, and full `PrefetchEngine` / `StreamLedgerLoader` (`io_backend="io_uring_direct"`) integration.
  - Verified **natively on Linux 6.18 with `O_DIRECT` active** (no seccomp fallback): **`5.65×` faster** than POSIX `pread` on 4 KiB random `O_DIRECT` (`7,737 IOPS` vs `1,370 IOPS`, **`32.0×` syscall reduction**) and **`4.55×` faster** on 64 KiB chunked `O_DIRECT` (`308.7 MB/s` vs `67.8 MB/s`, **`32.0×` syscall reduction**).
- **Extension #2c — DuckDB SQL Query Bindings over Exported Merkle Lineage Graphs** ([`lineage_sql.py`](python/streamledger/lineage_sql.py)):
  - Relational DuckDB catalog (`lineage_runs`, `shard_manifests`, `lineage_edges`, `merkle_proofs`) with zero-copy PyArrow bulk ingestion, C++/Python bit-exact SHA-256 Merkle parity, and live in-SQL cryptographic verification UDFs (`sl_shard_leaf_hash`, `sl_verify_merkle_proof`, `sl_dag_node_hash`, `sl_graph_root_hash`).
  - Over **100 training runs / 6,400 shard manifests / 6,400 O(log S) Merkle proofs**: bulk Arrow ingestion in **`421.6 ms`**, `dataset_to_runs_provenance` in **`15.1 ms`**, `shard_blast_radius` (with live Merkle proof checks) in **`13.3 ms`**, `dag_skew_audit` in **`7.85 ms`**, and full cryptographic SQL audit + exact single-bit tamper detection in **`481.6 ms`**.
- **Verification Matrix (Linux 6.18 x86_64)**: `debug-asan` (**6/6**), `debug-tsan` (**6/6**), `release-native` (**6/6**), `pytest` (**15/15**), 0 compiler warnings (`-Wall -Wextra -Wpedantic`), 0 pytest warnings.

### Exact Commands on a Low-RAM Mac or Linux Host (8–16 GiB)
All unit tests, sanitizers, Python tests, and the standard / extension benchmark suites run comfortably in **< 1 GiB RAM**:
```bash
cmake --preset release-native && cmake --build --preset release-native -j
ctest --preset release-native --output-on-failure
cmake --preset debug-asan && cmake --build --preset debug-asan -j && ctest --preset debug-asan --output-on-failure
cmake --preset debug-tsan && cmake --build --preset debug-tsan -j && ctest --preset debug-tsan --output-on-failure
PYTHONPATH=python pytest -v tests/
PYTHONPATH=python python benchmarks/run_benchmarks.py        # Standard suite (~512 MiB peak)
PYTHONPATH=python python benchmarks/run_extensions_bench.py  # Parquet + Linux io_uring + DuckDB SQL suite
```
*(Skip `streamledger_scale_bench` on 8 GiB hosts — its 100M-event naive-sort comparison allocates ~6.4–10 GiB temporarily; pass `--mode part2` if you only want to run the bounded-memory 8 GiB streaming test with ~242 MiB `phys_footprint`.)*

### Remaining Optional Cloud Validation
- **1x–4x NVIDIA CUDA GPU Run (`cloud/run_gpu_bench.py`)**: Audited and hardened (syntax-verified, clean no-CUDA exit, context-managed `StallProfiler`, and multi-stream `record_stream()` caching-allocator safety); live CUDA execution still requires an NVIDIA GPU node (A100/H100/L4):
  ```bash
  cmake --preset release-native && cmake --build --preset release-native -j
  PYTHONPATH=python torchrun --nproc_per_node=4 cloud/run_gpu_bench.py --steps 200 --batch-size 512
  ```

---

## License

MIT — see [`LICENSE`](LICENSE).
