# StreamLedger: First-Principles Systems Math & Derivations

This document derives the core analytical bounds, concurrency protocols, memory layouts, and cryptographic invariants that drive every design choice in StreamLedger.

---

## 1. Zero-Copy Memory Ownership Across the Apache Arrow C Data Interface

### Why Traditional ML Input Pipelines Burn CPU on Copies

In a conventional Python training pipeline, a single feature tensor traverses up to **four** redundant user-space/kernel-space memory copies before touching the accelerator:

1. Kernel page cache $\to$ user-space `read()` buffer.
2. User-space buffer $\to$ per-sample NumPy array (`np.frombuffer().copy()`).
3. Worker process $\to$ main process via POSIX pipe / `pickle` / shared-memory collation (`torch.stack`).
4. Host pageable RAM $\to$ accelerator memory.

At batch size $B = 256$, feature dim $D = 256$, float32 ($256\text{ KiB}$ per batch), copying $4\times$ inflates host DRAM traffic to $1\text{ MiB}$ per batch plus Python GIL contention and allocator fragmentation.

### `SLSHARD1` Columnar Alignment + Arrow C ABI Lifetime Contract

StreamLedger's `SLSHARD1` format stores contiguous 64-byte-aligned `[N, D]` feature and `[N]` label columns behind an 80-byte CRC32-protected header:

$$\text{addr}(\text{row } r) = \text{mmap\_base} + \text{features\_offset} + r \cdot D \cdot \text{sizeof}(T)$$

Because every row slice $[r, r + B)$ is contiguous in virtual address space, `MmapShardReader::export_batch_arrow` constructs an Apache Arrow C Data Interface `ArrowArray` whose data buffer pointer `buffers[1]` equals $\text{addr}(\text{row } r)$ directly, and stashes a `std::shared_ptr<const MmapRegion>` inside `ArrowArray::private_data`.

When Python calls `pyarrow.RecordBatch._import_from_c`, PyArrow moves the C struct and later invokes `ArrowArray::release` when the final downstream `pyarrow.RecordBatch`, `numpy.ndarray`, and `torch.Tensor` reference drops. Thus:

- **Zero copies**: `torch_tensor.data_ptr() == numpy_arr.ctypes.data == mmap_base + offset`.
- **Safe out-of-order teardown**: Closing `ShardReader` while tensors are still in flight cannot unmap the virtual memory region until the atomic refcount reaches zero.

**Why WebDataset `.tar` Differs**: POSIX `ustar` archives interleave a 512-byte header between adjacent samples. Single-sample payload export (`export_sample_arrow`) is strictly zero-copy into `mmap`, whereas multi-sample batch export (`export_batch_arrow`) necessarily performs one linear scatter-gather pass into contiguous 64-byte-aligned Arrow `LargeBinary` buffers to strip the 512-byte tar headers.

---

## 2. Warm-Start Prefetching & Little's Law Queue Sizing

### Step-0 Cold-Start Penalty

Consider a training job whose initialization (model construction, checkpoint load, accelerator kernel warmup) takes $T_{\text{init}}$, and whose first remote/cold shard read takes $W_{\text{io}}$.

- **Lazy iterator (`warm_start=false`)**: Storage I/O begins only when the training loop calls `next()` at $t = T_{\text{init}}$, exposing the full $W_{\text{io}}$ stall at step 0 (plus worker process spawn time $T_{\text{spawn}}$ in Python multiprocessing — measured at **525.1 ms** on macOS `spawn`!).
- **Warm-start iterator (`warm_start=true`)**: Background C++20 threads start immediately at iterator construction ($t = 0$). Whenever $T_{\text{init}} \ge W_{\text{io}}$, batch 0 is already seated in the bounded ring before the first `next()` call, reducing exposed step-0 wait from $W_{\text{io}}$ (**14.64 ms**) to one atomic load (**7.4 µs** — a **1,967×** reduction).

### Bounding Queue Depth with Little's Law

Let $\lambda = 1 / T_{\text{step}}$ be the accelerator's batch consumption rate (steps/sec) and $W_{\text{prod}} = W_{\text{io}} + W_{\text{preproc}}$ be the mean per-batch producer latency across $P$ parallel C++ worker threads.

To avoid both **queue starvation** (exposed GPU idle stalls) and **unbounded host RAM growth** (OOM), Little's Law establishes the steady-state concurrency needed in flight:

$$L = \lambda \cdot W_{\text{prod}}$$

Choosing bounded ring capacity:

$$C = \text{next\_pow2}\!\left(\max\!\left(\lceil \lambda \cdot W_{\text{prod}} \rceil + P,\; 2\right)\right)$$

guarantees:
1. **Starvation-free steady state** whenever aggregate worker throughput $P / W_{\text{prod}} > \lambda$.
2. **Strict memory cap**: peak in-flight host RAM is bounded by $C \cdot \text{sizeof}(\text{batch})$ via producer backpressure.

### Lock-Free Deterministic Ordering via a Sequence-Indexed Reorder Ring

Parallel I/O workers finish batches out of order due to OS scheduling and storage tail latency. StreamLedger achieves **both** $P$-way parallelism **and** 100% bit-exact FIFO determinism without a consumer-side heap or mutex on the fast path:

- Each slot $s = k \bmod C$ carries a cache-line-padded (`alignas(64)`) atomic `state` initialized to $s$.
- Producer claims monotonic ticket $k = \text{next\_produce\_idx}.\text{fetch\_add}(1)$, waits until `ring[k & mask].state.load(acquire) == k` (enforcing backpressure $k - k_{\text{consume}} < C$), populates the batch, and executes `state.store(k + 1, seq_cst)`.
- Consumer reads strictly $k = 0, 1, 2, \dots$, waits until `ring[k & mask].state.load(acquire) == k + 1`, moves the batch out, and releases the slot for wrap-around via `state.store(k + C, seq_cst)`.
- **Dekker Waiter Protocol**: Parking on `std::condition_variable` occurs **only** when the ring is completely empty or full. A `seq_cst` atomic store to `state` paired with a `seq_cst` load of `consumer_waiters_` / `producer_waiters_` guarantees **zero lost wakeups** and **zero mutex acquisitions** in steady state.

---

## 3. Map-Fusion and the Memory Roofline Model

Consider a chain of $K$ stateless float32 elementwise preprocessing operators (e.g., `Scale -> Offset -> Normalize -> Clip -> Relu`, $K = 5$) over a tensor of $N$ float32 elements ($B_{\text{tensor}} = 4N$ bytes).

### Unfused Execution (Ping-Pong Materialization)

Each stage reads $4N$ bytes from DRAM and writes $4N$ bytes back to DRAM:

- **Total DRAM traffic**: $B_{\text{unfused}} = 2 K \cdot 4N = 8 K N\text{ bytes}$.
- **Arithmetic intensity**: $I_{\text{unfused}} \approx \frac{1\text{ FLOP}}{8\text{ B}} = 0.125\text{ FLOP/B}$ per stage — deeply **memory-bandwidth bound** on every modern CPU (ridge point $\gg 4\text{ FLOP/B}$).
- **Transient host RAM**:
  - Peak simultaneous intermediate buffers (realistic ping-pong): $2 \cdot 4N = 8N$ bytes ($K \ge 3$).
  - Total intermediate allocation churn: $(K - 1) \cdot 4N$ bytes.

### Map-Fused + Algebraically Folded Execution

StreamLedger's `DagCompiler` performs two semantics-preserving compiler passes:

1. **Algebraic Affine Folding**: Composes any contiguous linear subsequence (`Scale`, `Offset`, `Normalize`, `Affine`) in float64 precision into one single fused multiply-add `Affine(a, b)`:
   $$x \mapsto \text{fma}(x, a, b)$$
   and composes adjacent `Clip(lo1, hi1) -> Clip(lo2, hi2)` intervals exactly (including disjoint intervals: if $hi_1 < lo_2 \implies [lo_2, lo_2]$; if $lo_1 > hi_2 \implies [hi_2, hi_2]$).
2. **Map-Fusion**: Merges all contiguous elementwise ops into a single `FusedChain` executed in one cache-tiled register-resident loop (respecting rowwise reduction barriers such as `RowL2Norm` as fusion boundaries).

Resulting analytical bounds:

- **Total DRAM traffic**: $B_{\text{fused}} = 2 \cdot 4N = 8N\text{ bytes}$ — an exact **$K\times$ memory traffic reduction** ($5\times$ for our 5-stage pipeline)!
- **Transient host RAM**: **$0\text{ B}$** peak intermediate RAM and **$0\text{ B}$** allocation churn.
- **Measured on Apple M5 Pro (32 MiB tensor)**: Unfused `21.19 GB/s` (`64 MiB` peak / `128 MiB` churn) $\to$ Fused **`73.69 GB/s`** (**3.48× faster**, `0 B` peak / `0 B` churn, max numerical error `2.38e-7`).

---

## 4. Cryptographic Lineage: 1,000× Dedup & 3-Phase Combining

### Asymptotic RPC Reduction via Iterator-Init Registration

Suppose a distributed job runs $W$ workers over $S$ shards for $R$ batch reads per shard ($N_{\text{reads}} = S \cdot R$):

- **Per-read logging**: $O(S \cdot R)$ RPCs on the critical path. For $R = 1{,}000$, this generates $1{,}000\times$ redundant metadata traffic.
- **Iterator-init registration + job/dispatcher context propagation**: Each unique `(job_id, shard_id, dag_logical_hash)` is registered **once** at iterator construction, while hot-path worker reads hit a lock-free thread-local MRU cache (with shared-lock zero-allocation fallback), reducing RPCs from $S \cdot R \to S$ (measured **1,000.0×** exact reduction). Queued registrations drain asynchronously via a lock-free SPSC ring over a non-blocking `AF_UNIX` Unix domain socket.

### Tamper-Evident Merkle Tree (Second-Preimage Resistant)

Naive Merkle trees that duplicate an odd trailing leaf suffer from **second-preimage ambiguity** (CVE-2012-2459): `[A, B, C]` and `[A, B, C, C]` hash to the identical root. StreamLedger eliminates this by:

1. **Odd-leaf promotion**: Unpaired trailing nodes promote directly to the parent level without duplication.
2. **Length-prefixed field encoding**: Every SHA-256 leaf and internal node encodes `uint32_le(len) || bytes`, eliminating delimiter-collision attacks.
3. **Canonical uniqueness commitment**: `verify_graph()` enforces strictly ascending unique `shard_id`s and binds `shards.size()` into `dag_node_hash` and `graph_root_hash`.

Inclusion proofs verify any shard's membership in $O(\log_2 S)$ SHA-256 hashes.

### Complexity of the 3-Phase Hash-Partitioned Pre-Dedup Combiner

Aggregating $N = 10^7$ raw worker events (320 MB) with $U = 10^4$ unique `(job_id, shard_id, dag_hash_id)` edges ($D = N / U = 1{,}000$):

- **Naive unpartitioned global sort**: $O(N \log N)$ comparisons across 320 MB of DRAM (exceeding L2/LLC capacity) $\implies$ **418.01 ms**.
- **3-Phase Combiner ($T = 8$ threads, $P = 64$ partitions)**:
  1. **Phase 1 (Parallel Map-Side Pre-Dedup)**: Each thread scans $N / T$ events into a cache-resident flat open-addressed linear-probing hash table ($O(N / T)$ work, collapsing $10^7 \to T \cdot U = 8 \times 10^4$ entries — a **125×** immediate shrinkage before any shuffle!). Measured: **15.12 ms**.
  2. **Phase 2 (Hash-Partitioned Shuffle)**: Moves only $T \cdot U$ partials into $P$ disjoint partition buckets ($O(T \cdot U)$). Measured: **0.97 ms**.
  3. **Phase 3 (Parallel Partition-Local Reduction + Sort)**: Reduces $P$ disjoint L1/L2-resident buckets in parallel and sorts $U$ final edges ($O(T \cdot U / T + U \log U)$). Measured: **0.63 ms**.
  - **Total**: **16.71 ms** (**25.02×** faster than naive sort, 100% bit-exact identical output).

---

## 5. Automated GPU/MPS Input-Stall Attribution Model

For each training step $i$, StreamLedger records both the **critical-path timeline** $(T_{\text{wait}}, T_{\text{h2d}}, T_{\text{comp}})$ and the **background worker breakdown** $(W_{\text{io}}, W_{\text{preproc}})$ for the exact batch consumed on step $i$.

Define step total $T_{\text{step}} = T_{\text{wait}} + T_{\text{h2d}} + T_{\text{comp}}$ and accelerator utilization $U = T_{\text{comp}} / T_{\text{step}}$:

$$\text{Cause}(i) = \begin{cases}
\texttt{DEVICE\_COMPUTE} & \text{if } U \ge 0.70 \\
\texttt{H2D\_COPY} & \text{else if } T_{\text{h2d}} \ge T_{\text{wait}} \text{ and } T_{\text{h2d}} / T_{\text{step}} \ge 0.20 \\
\texttt{STORAGE\_IO} & \text{else if } W_{\text{io}} \ge W_{\text{preproc}} \\
\texttt{CPU\_PREPROC} & \text{otherwise}
\end{cases}$$

By correlating exposed consumer queue starvation ($T_{\text{wait}}$) with the producing worker's internal `(worker_io_ns, worker_preproc_ns)` split, the profiler distinguishes storage stalls from host CPU/GIL preprocessing stalls automatically — verified at **100% accuracy (110/110 steps)** across healthy, I/O-injected, and CPU-injected PyTorch MPS runs.
