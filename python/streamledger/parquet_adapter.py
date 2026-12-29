"""Apache Parquet Zero-Copy Column-Chunk Adapter for StreamLedger.

Reads Parquet row-group column chunks via PyArrow (`pyarrow.parquet.ParquetFile`)
with projection pushdown and passes sliced Arrow RecordBatches directly across
the Apache Arrow C Data Interface ABI into StreamLedger's C++20 Map-Fused DAG
and prefetch pipeline with zero redundant input buffer copies.

Memory provenance (verified by `verify_cpp_zero_copy_ptrs`):
    Parquet row-group column chunk -> PyArrow FixedSizeList<float32, D> + Int64 buffers
      --[Arrow C Data Interface, 0 copies]--> C++20 DagExecutor (exact same virtual data_ptr)
      --[zero_copy_only=True]--> NumPy ndarray -> PyTorch Tensor (exact same data_ptr)
"""

from __future__ import annotations

import json
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from streamledger.arrow_bridge import inspect_arrow_batch_ptrs
from streamledger.dag import CompiledTransformDAG, TransformDAG


def _splitmix64_next(state: int) -> Tuple[int, int]:
    """Exact bit-compatible SplitMix64 PRNG matching C++ `PrefetchEngine`."""
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return state, z


def _deterministic_shuffle(items: List[str], seed: int, epoch: int) -> List[str]:
    out = list(items)
    if len(out) <= 1:
        return out
    combined = (
        seed ^ ((epoch * 0x9E3779B97F4A7C15 + 0x517CC1B727220A95) & 0xFFFFFFFFFFFFFFFF)
    ) & 0xFFFFFFFFFFFFFFFF
    state = combined
    for i in range(len(out) - 1, 0, -1):
        state, rnd = _splitmix64_next(state)
        j = rnd % (i + 1)
        out[i], out[j] = out[j], out[i]
    return out


def write_parquet_shard(
    path: str | Path,
    features: np.ndarray,
    labels: np.ndarray,
    row_group_size: Optional[int] = None,
    compression: str = "NONE",
) -> None:
    """Writes a canonical StreamLedger Parquet shard (`FixedSizeList<f32, D>`, `int64`).

    Using `compression="NONE"` (or `"SNAPPY"` / `"ZSTD"`) with explicit `row_group_size`
    produces contiguous column chunks that import directly into Arrow without rechunking.
    """
    feat = np.ascontiguousarray(features, dtype=np.float32)
    lbl = np.ascontiguousarray(labels, dtype=np.int64)
    if feat.ndim != 2:
        raise ValueError(f"features must be 2D [N, D], got shape {feat.shape}")
    if lbl.ndim != 1 or lbl.shape[0] != feat.shape[0]:
        raise ValueError(f"labels must be 1D [N], got shape {lbl.shape}")

    n_rows, feat_dim = feat.shape
    flat_pa = pa.array(feat.reshape(-1), type=pa.float32())
    fsl_pa = pa.FixedSizeListArray.from_arrays(flat_pa, feat_dim)
    lbl_pa = pa.array(lbl, type=pa.int64())

    table = pa.Table.from_arrays(
        [fsl_pa, lbl_pa],
        schema=pa.schema(
            [
                pa.field("features", pa.list_(pa.float32(), feat_dim), nullable=False),
                pa.field("labels", pa.int64(), nullable=False),
            ]
        ),
    )
    pq.write_table(
        table,
        str(path),
        row_group_size=row_group_size or n_rows,
        compression=compression,
        use_dictionary=False,
    )


def arrow_batch_data_ptrs(batch: pa.RecordBatch) -> Tuple[int, int]:
    """Returns exact virtual memory addresses `(features_ptr, labels_ptr)` for `batch`.

    Accounts for any zero-copy `RecordBatch.slice(offset, length)` offsets.
    """
    feat_col = batch.column(0)
    lbl_col = batch.column(1)
    if not pa.types.is_fixed_size_list(feat_col.type):
        raise ValueError(f"Expected FixedSizeList features column, got {feat_col.type}")
    dim = int(feat_col.type.list_size)

    values_arr = feat_col.values
    feat_buf = values_arr.buffers()[1]
    lbl_buf = lbl_col.buffers()[1]
    if feat_buf is None or lbl_buf is None:
        return 0, 0

    eff_flat_off = int(feat_col.offset) * dim + int(values_arr.offset)
    feat_ptr = int(feat_buf.address) + eff_flat_off * 4
    lbl_ptr = int(lbl_buf.address) + int(lbl_col.offset) * 8
    return feat_ptr, lbl_ptr


def record_batch_to_numpy_zero_copy(batch: pa.RecordBatch) -> Tuple[np.ndarray, np.ndarray]:
    """Extracts strictly zero-copy NumPy `(features [N, D], labels [N])` views."""
    feat_col = batch.column(0)
    lbl_col = batch.column(1)
    dim = int(feat_col.type.list_size)
    flat_slice = feat_col.values.slice(int(feat_col.offset) * dim, int(batch.num_rows) * dim)
    feat_np = flat_slice.to_numpy(zero_copy_only=True).reshape(batch.num_rows, dim)
    lbl_np = lbl_col.to_numpy(zero_copy_only=True)
    return feat_np, lbl_np


def record_batch_to_torch_zero_copy(batch: pa.RecordBatch):
    """Extracts strictly zero-copy PyTorch `(features [N, D], labels [N])` tensors."""
    import torch

    feat_np, lbl_np = record_batch_to_numpy_zero_copy(batch)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
        return torch.from_numpy(feat_np), torch.from_numpy(lbl_np)


class ParquetColumnChunkReader:
    """Zero-copy Parquet row-group column-chunk reader bridging into StreamLedger C++20.

    Reads only projected `(feature_col, label_col)` column chunks per row group via
    memory-mapped `pyarrow.parquet.ParquetFile`, slicing batches without copying
    column buffers and exporting directly across the Apache Arrow C Data Interface.
    """

    def __init__(
        self,
        path: str | Path,
        feature_col: str = "features",
        label_col: str = "labels",
        memory_map: bool = True,
    ) -> None:
        self._path = str(path)
        self._feature_col = feature_col
        self._label_col = label_col
        self._pf = pq.ParquetFile(self._path, memory_map=memory_map)
        self._schema = self._pf.schema_arrow

        if feature_col not in self._schema.names or label_col not in self._schema.names:
            raise ValueError(
                f"Parquet file '{self._path}' must contain columns "
                f"'{feature_col}' and '{label_col}', found {self._schema.names}"
            )
        feat_field = self._schema.field(feature_col)
        lbl_field = self._schema.field(label_col)
        if not pa.types.is_fixed_size_list(feat_field.type) or not pa.types.is_float32(
            feat_field.type.value_type
        ):
            raise ValueError(
                f"Column '{feature_col}' must be FixedSizeList<float32, D>, got {feat_field.type}"
            )
        if not pa.types.is_int64(lbl_field.type):
            raise ValueError(f"Column '{label_col}' must be int64, got {lbl_field.type}")

        self._feature_dim = int(feat_field.type.list_size)
        self._num_row_groups = int(self._pf.num_row_groups)
        self._num_rows = int(self._pf.metadata.num_rows)
        self._rg_rows = [
            int(self._pf.metadata.row_group(i).num_rows) for i in range(self._num_row_groups)
        ]

    def close(self) -> None:
        if getattr(self, "_pf", None) is not None:
            self._pf.close()
            self._pf = None  # type: ignore[assignment]

    def __enter__(self) -> "ParquetColumnChunkReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def path(self) -> str:
        return self._path

    @property
    def num_row_groups(self) -> int:
        return self._num_row_groups

    @property
    def num_rows(self) -> int:
        return self._num_rows

    @property
    def feature_dim(self) -> int:
        return self._feature_dim

    def row_group_num_rows(self, rg_idx: int) -> int:
        return self._rg_rows[rg_idx]

    def read_row_group_arrow(self, rg_idx: int) -> pa.RecordBatch:
        """Reads a single Parquet row group's projected column chunks as an Arrow RecordBatch."""
        if rg_idx < 0 or rg_idx >= self._num_row_groups:
            raise IndexError(f"row group index {rg_idx} out of range [0, {self._num_row_groups})")
        table = self._pf.read_row_group(
            rg_idx,
            columns=[self._feature_col, self._label_col],
            use_threads=False,
        )
        feat_col = table.column(self._feature_col)
        lbl_col = table.column(self._label_col)
        # Fast zero-copy path when each column chunk is a single contiguous Arrow chunk.
        feat_arr = feat_col.chunk(0) if feat_col.num_chunks == 1 else feat_col.combine_chunks()
        lbl_arr = lbl_col.chunk(0) if lbl_col.num_chunks == 1 else lbl_col.combine_chunks()
        return pa.RecordBatch.from_arrays([feat_arr, lbl_arr], names=["features", "labels"])

    def verify_cpp_zero_copy_ptrs(self, batch: pa.RecordBatch) -> Dict[str, Any]:
        """Exports `batch` across the Arrow C ABI into C++ and verifies pointer identity."""
        py_feat_ptr, py_lbl_ptr = arrow_batch_data_ptrs(batch)
        cpp_feat_ptr, cpp_lbl_ptr, cpp_rows, cpp_dim = inspect_arrow_batch_ptrs(batch)
        feat_np, lbl_np = record_batch_to_numpy_zero_copy(batch)
        return {
            "pyarrow_features_ptr": py_feat_ptr,
            "cpp_features_ptr": cpp_feat_ptr,
            "numpy_features_ptr": int(feat_np.ctypes.data),
            "pyarrow_labels_ptr": py_lbl_ptr,
            "cpp_labels_ptr": cpp_lbl_ptr,
            "numpy_labels_ptr": int(lbl_np.ctypes.data),
            "num_rows": cpp_rows,
            "feature_dim": cpp_dim,
            "zero_copy_verified": (
                py_feat_ptr == cpp_feat_ptr == int(feat_np.ctypes.data)
                and py_lbl_ptr == cpp_lbl_ptr == int(lbl_np.ctypes.data)
            ),
        }

    def iter_batches_arrow(
        self,
        batch_size: int,
        start_row_group: int = 0,
        start_row_in_rg: int = 0,
    ) -> Iterator[Tuple[int, int, pa.RecordBatch]]:
        """Yields `(rg_idx, row_offset, zero_copy_batch)` slices across row groups."""
        if batch_size <= 0:
            raise ValueError("batch_size must be >= 1")
        for rg_idx in range(start_row_group, self._num_row_groups):
            rg_batch = self.read_row_group_arrow(rg_idx)
            n = rg_batch.num_rows
            row = start_row_in_rg if rg_idx == start_row_group else 0
            while row < n:
                cnt = min(batch_size, n - row)
                yield rg_idx, row, rg_batch.slice(row, cnt)
                row += cnt

    def execute_dag_zero_copy(
        self,
        batch: pa.RecordBatch,
        compiled_dag: CompiledTransformDAG,
        fused: bool = True,
    ) -> pa.RecordBatch:
        """Executes a compiled C++20 Map-Fused DAG directly over a Parquet Arrow batch."""
        return compiled_dag.execute_arrow_batch(batch, fused=fused)


@dataclass(frozen=True)
class _ParquetSliceTask:
    global_batch_id: int
    file_index: int
    row_group_index: int
    start_row: int
    count: int


class ParquetPrefetchIterator:
    """Warm-start deterministic prefetch pipeline over Apache Parquet column chunks.

    Features:
      - Deterministic SplitMix64 file shuffle + rank/world-size sharding.
      - Background worker threads prefetch Parquet row-group column chunks and
        optionally execute StreamLedger's compiled C++20 Map-Fused DAG outside the GIL.
      - Strict bounded in-flight window (`prefetch_depth`) with FIFO deterministic order.
      - Bit-exact resumable JSON checkpoint `(file_index, row_group_index, row_offset)`.
    """

    def __init__(
        self,
        parquet_paths: Sequence[str | Path],
        batch_size: int = 64,
        num_workers: int = 4,
        prefetch_depth: int = 8,
        warm_start: bool = True,
        shuffle_shards: bool = False,
        epoch: int = 0,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
        dag: Optional[TransformDAG] = None,
        enable_fusion: bool = True,
        feature_col: str = "features",
        label_col: str = "labels",
        resume_checkpoint_json: Optional[str] = None,
    ) -> None:
        if not parquet_paths:
            raise ValueError("parquet_paths must not be empty")
        if batch_size <= 0:
            raise ValueError("batch_size must be >= 1")
        if world_size <= 0 or rank < 0 or rank >= world_size:
            raise ValueError("Invalid rank/world_size configuration")

        self._batch_size = int(batch_size)
        self._num_workers = max(1, int(num_workers))
        self._prefetch_depth = max(1, int(prefetch_depth))
        self._epoch = int(epoch)
        self._seed = int(seed)
        self._rank = int(rank)
        self._world_size = int(world_size)
        self._feature_col = feature_col
        self._label_col = label_col
        self._enable_fusion = bool(enable_fusion)
        self._compiled_dag: Optional[CompiledTransformDAG] = (
            dag.compile(fuse=enable_fusion) if dag is not None else None
        )

        ordered = [str(p) for p in parquet_paths]
        if shuffle_shards:
            ordered = _deterministic_shuffle(ordered, self._seed, self._epoch)

        if len(ordered) >= self._world_size:
            self._assigned_paths = [
                p for i, p in enumerate(ordered) if (i % self._world_size) == self._rank
            ]
        else:
            self._assigned_paths = ordered

        # Build lightweight deterministic row-group batch schedule from Parquet footers.
        self._tasks: List[_ParquetSliceTask] = []
        gid = 0
        for file_idx, p in enumerate(self._assigned_paths):
            pf = pq.ParquetFile(p, memory_map=True)
            try:
                num_rgs = pf.num_row_groups
                for rg_idx in range(num_rgs):
                    rg_rows = int(pf.metadata.row_group(rg_idx).num_rows)
                    if len(ordered) < self._world_size:
                        base = rg_rows // self._world_size
                        rem = rg_rows % self._world_size
                        begin = self._rank * base + min(self._rank, rem)
                        end = begin + base + (1 if self._rank < rem else 0)
                    else:
                        begin = 0
                        end = rg_rows
                    row = begin
                    while row < end:
                        cnt = min(self._batch_size, end - row)
                        self._tasks.append(_ParquetSliceTask(gid, file_idx, rg_idx, row, cnt))
                        gid += 1
                        row += cnt
            finally:
                pf.close()

        self._initial_consumed = 0
        self._next_consume_idx = 0
        if resume_checkpoint_json:
            ckpt = json.loads(resume_checkpoint_json)
            if (
                ckpt.get("version") != 1
                or ckpt.get("rank") != self._rank
                or ckpt.get("world_size") != self._world_size
                or ckpt.get("epoch") != self._epoch
                or ckpt.get("seed") != self._seed
                or ckpt.get("batch_size") != self._batch_size
            ):
                raise ValueError("Parquet checkpoint metadata mismatch")
            self._initial_consumed = int(ckpt["batches_consumed"])
            target = (
                int(ckpt["file_index"]),
                int(ckpt["row_group_index"]),
                int(ckpt["record_offset"]),
            )
            resume_idx = len(self._tasks)
            for idx, t in enumerate(self._tasks):
                if (t.file_index, t.row_group_index, t.start_row) >= target:
                    resume_idx = idx
                    break
            self._next_consume_idx = resume_idx

        self._next_submit_idx = self._next_consume_idx
        self._consumed_count = 0
        self._first_batch_wait_ns = 0
        self.last_io_ns = 0
        self.last_preproc_ns = 0
        self.last_batch_id = 0

        self._local = threading.local()
        self._rg_lock = threading.Lock()
        self._rg_cache: Dict[Tuple[int, int], pa.RecordBatch] = {}
        self._rg_events: Dict[Tuple[int, int], threading.Event] = {}
        self._rg_cache_cap = max(4, self._num_workers * 2)
        self._executor: Optional[ThreadPoolExecutor] = None
        self._inflight: Dict[int, Any] = {}
        self._closed = False

        if warm_start:
            self.start()

    def _get_rg_cached(self, file_idx: int, rg_idx: int) -> pa.RecordBatch:
        cache_key = (file_idx, rg_idx)
        while True:
            with self._rg_lock:
                cached = self._rg_cache.get(cache_key)
                if cached is not None:
                    return cached
                inflight_ev = self._rg_events.get(cache_key)
                if inflight_ev is None:
                    ev = threading.Event()
                    self._rg_events[cache_key] = ev
                    break
            inflight_ev.wait()

        try:
            readers = getattr(self._local, "readers", None)
            if readers is None:
                readers = {}
                self._local.readers = readers
            reader = readers.get(file_idx)
            if reader is None:
                reader = ParquetColumnChunkReader(
                    self._assigned_paths[file_idx],
                    feature_col=self._feature_col,
                    label_col=self._label_col,
                    memory_map=True,
                )
                readers[file_idx] = reader
            rg_batch = reader.read_row_group_arrow(rg_idx)
            with self._rg_lock:
                if len(self._rg_cache) >= self._rg_cache_cap:
                    oldest_key = next(iter(self._rg_cache))
                    del self._rg_cache[oldest_key]
                self._rg_cache[cache_key] = rg_batch
                ev = self._rg_events.pop(cache_key)
                ev.set()
            return rg_batch
        except Exception:
            with self._rg_lock:
                ev = self._rg_events.pop(cache_key, None)
                if ev is not None:
                    ev.set()
            raise

    def _produce_task(self, task: _ParquetSliceTask) -> Tuple[pa.RecordBatch, int, int, int]:
        t0 = time.perf_counter_ns()
        rg_batch = self._get_rg_cached(task.file_index, task.row_group_index)
        sliced = rg_batch.slice(task.start_row, task.count)
        t_io = time.perf_counter_ns()
        if self._compiled_dag is not None:
            out_batch = self._compiled_dag.execute_arrow_batch(sliced, fused=self._enable_fusion)
        else:
            out_batch = sliced
        t_end = time.perf_counter_ns()
        return out_batch, task.global_batch_id, (t_io - t0), (t_end - t_io)

    def _fill_prefetch_window(self) -> None:
        if self._executor is None:
            return
        while (
            len(self._inflight) < self._prefetch_depth
            and self._next_submit_idx < len(self._tasks)
        ):
            idx = self._next_submit_idx
            self._inflight[idx] = self._executor.submit(self._produce_task, self._tasks[idx])
            self._next_submit_idx += 1

    def start(self) -> None:
        if self._executor is not None or self._closed:
            return
        if self._next_consume_idx >= len(self._tasks):
            return
        self._executor = ThreadPoolExecutor(max_workers=self._num_workers)
        self._fill_prefetch_window()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        self._inflight.clear()
        with self._rg_lock:
            self._rg_cache.clear()
            self._rg_events.clear()
        if self._compiled_dag is not None:
            self._compiled_dag.close()
            self._compiled_dag = None

    def __enter__(self) -> "ParquetPrefetchIterator":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def total_batches(self) -> int:
        return len(self._tasks)

    @property
    def first_batch_wait_ns(self) -> int:
        return self._first_batch_wait_ns

    def checkpoint_json(self) -> str:
        if self._next_consume_idx >= len(self._tasks):
            payload = {
                "version": 1,
                "format": "parquet",
                "epoch": self._epoch,
                "seed": self._seed,
                "rank": self._rank,
                "world_size": self._world_size,
                "batch_size": self._batch_size,
                "file_index": len(self._assigned_paths),
                "row_group_index": 0,
                "record_offset": 0,
                "batches_consumed": self._initial_consumed + self._consumed_count,
                "file_path": "",
            }
        else:
            t = self._tasks[self._next_consume_idx]
            payload = {
                "version": 1,
                "format": "parquet",
                "epoch": self._epoch,
                "seed": self._seed,
                "rank": self._rank,
                "world_size": self._world_size,
                "batch_size": self._batch_size,
                "file_index": t.file_index,
                "row_group_index": t.row_group_index,
                "record_offset": t.start_row,
                "batches_consumed": self._initial_consumed + self._consumed_count,
                "file_path": self._assigned_paths[t.file_index],
            }
        return json.dumps(payload, indent=2, sort_keys=True)

    def next_arrow(self) -> Optional[pa.RecordBatch]:
        t_call = time.perf_counter_ns()
        if self._executor is None and not self._closed:
            self.start()
        if self._next_consume_idx >= len(self._tasks):
            return None

        idx = self._next_consume_idx
        fut = self._inflight.pop(idx)
        batch, batch_id, io_ns, preproc_ns = fut.result()

        if self._consumed_count == 0:
            self._first_batch_wait_ns = time.perf_counter_ns() - t_call

        self._next_consume_idx += 1
        self._consumed_count += 1
        self.last_batch_id = batch_id
        self.last_io_ns = io_ns
        self.last_preproc_ns = preproc_ns
        self._fill_prefetch_window()
        return batch

    def __iter__(self) -> "ParquetPrefetchIterator":
        return self

    def __next__(self) -> Tuple[np.ndarray, np.ndarray]:
        rb = self.next_arrow()
        if rb is None:
            raise StopIteration
        return record_batch_to_numpy_zero_copy(rb)

    def iter_torch(self) -> Iterator[Tuple[Any, Any]]:
        """Yields zero-copy PyTorch `(features, labels)` tensors."""
        import torch

        for feat_np, lbl_np in self:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
                yield torch.from_numpy(feat_np), torch.from_numpy(lbl_np)
