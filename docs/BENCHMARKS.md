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

## 7. Portable Cloud NVIDIA GPU Validation (`cloud/run_gpu_bench.py`)

To validate StreamLedger on any 1x–4x NVIDIA CUDA machine (A100, H100, L4, RTX 4090) with pinned-memory non-blocking H2D stream overlap, exact `torch.cuda.Event` kernel timing, and deterministic DDP rank/world-size sharding:

```bash
# Build native C++20 release library on Linux x86_64/arm64
cmake --preset release-native && cmake --build --preset release-native -j

# 1x GPU
PYTHONPATH=python python cloud/run_gpu_bench.py --steps 200 --batch-size 512

# 4x GPU DistributedDataParallel (zero-coordinator deterministic sharding)
PYTHONPATH=python torchrun --nproc_per_node=4 cloud/run_gpu_bench.py --steps 200 --batch-size 512
```
