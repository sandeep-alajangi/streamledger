"""Zero-copy Python <-> C++20 bridge using the Apache Arrow C Data Interface ABI.

Memory flow for SLSHARD packed binary shards:
    disk -> OS page cache (mmap) -> ArrowArray (C ABI, refcounted MmapRegion)
         -> pyarrow.Array._import_from_c / pyarrow.RecordBatch._import_from_c
         -> numpy.ndarray (zero_copy_only=True)
         -> torch.Tensor (torch.from_numpy, identical virtual data_ptr)

Zero copies occur across the entire C++ -> Arrow -> NumPy -> PyTorch path.
"""

from __future__ import annotations

import ctypes
import os
import platform
import warnings
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa


class ArrowSchema(ctypes.Structure):
    """Exact ABI mirror of Apache Arrow C Data Interface `struct ArrowSchema`."""


ArrowSchema._fields_ = [
    ("format", ctypes.c_char_p),
    ("name", ctypes.c_char_p),
    ("metadata", ctypes.c_char_p),
    ("flags", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("children", ctypes.POINTER(ctypes.POINTER(ArrowSchema))),
    ("dictionary", ctypes.POINTER(ArrowSchema)),
    ("release", ctypes.c_void_p),
    ("private_data", ctypes.c_void_p),
]


class ArrowArray(ctypes.Structure):
    """Exact ABI mirror of Apache Arrow C Data Interface `struct ArrowArray`."""


ArrowArray._fields_ = [
    ("length", ctypes.c_int64),
    ("null_count", ctypes.c_int64),
    ("offset", ctypes.c_int64),
    ("n_buffers", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("buffers", ctypes.POINTER(ctypes.c_void_p)),
    ("children", ctypes.POINTER(ctypes.POINTER(ArrowArray))),
    ("dictionary", ctypes.POINTER(ArrowArray)),
    ("release", ctypes.c_void_p),
    ("private_data", ctypes.c_void_p),
]


def _default_lib_name() -> str:
    sys_name = platform.system()
    if sys_name == "Darwin":
        return "libstreamledger_c.dylib"
    if sys_name == "Windows":
        return "streamledger_c.dll"
    return "libstreamledger_c.so"


def _find_library() -> Path:
    env_path = os.environ.get("STREAMLEDGER_LIB_PATH")
    if env_path:
        p = Path(env_path)
        if p.exists():
            return p
        raise FileNotFoundError(f"STREAMLEDGER_LIB_PATH does not exist: {p}")

    lib_name = _default_lib_name()
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "build" / "release-native" / lib_name,
        repo_root / "build" / "Release" / lib_name,
        repo_root / "build" / lib_name,
        repo_root / "build" / "debug-asan" / lib_name,
        repo_root / "build" / "debug-tsan" / lib_name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not locate {lib_name}. Build streamledger (e.g. `cmake --build --preset release-native`) "
        f"or set STREAMLEDGER_LIB_PATH."
    )


_LIB: Optional[ctypes.CDLL] = None


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    lib_path = _find_library()
    lib = ctypes.CDLL(str(lib_path))

    # Error & refcount diagnostics
    lib.sl_last_error.argtypes = []
    lib.sl_last_error.restype = ctypes.c_char_p

    lib.sl_live_arrow_buffers.argtypes = []
    lib.sl_live_arrow_buffers.restype = ctypes.c_int64

    lib.sl_live_arrow_schemas.argtypes = []
    lib.sl_live_arrow_schemas.restype = ctypes.c_int64

    # SLSHARD writer / reader
    lib.sl_shard_write_f32.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.sl_shard_write_f32.restype = ctypes.c_int

    lib.sl_shard_open.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.sl_shard_open.restype = ctypes.c_void_p

    lib.sl_shard_close.argtypes = [ctypes.c_void_p]
    lib.sl_shard_close.restype = None

    lib.sl_shard_num_records.argtypes = [ctypes.c_void_p]
    lib.sl_shard_num_records.restype = ctypes.c_uint64

    lib.sl_shard_feature_dim.argtypes = [ctypes.c_void_p]
    lib.sl_shard_feature_dim.restype = ctypes.c_uint32

    lib.sl_shard_dtype.argtypes = [ctypes.c_void_p]
    lib.sl_shard_dtype.restype = ctypes.c_uint32

    lib.sl_shard_features_data_ptr.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.sl_shard_features_data_ptr.restype = ctypes.c_uint64

    lib.sl_shard_labels_data_ptr.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.sl_shard_labels_data_ptr.restype = ctypes.c_uint64

    for fn_name in (
        "sl_shard_export_features_arrow",
        "sl_shard_export_labels_arrow",
        "sl_shard_export_batch_arrow",
    ):
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(ArrowArray),
            ctypes.POINTER(ArrowSchema),
        ]
        fn.restype = ctypes.c_int

    # WebDataset tar reader
    lib.sl_wds_open.argtypes = [ctypes.c_char_p]
    lib.sl_wds_open.restype = ctypes.c_void_p

    lib.sl_wds_close.argtypes = [ctypes.c_void_p]
    lib.sl_wds_close.restype = None

    lib.sl_wds_num_samples.argtypes = [ctypes.c_void_p]
    lib.sl_wds_num_samples.restype = ctypes.c_uint64

    lib.sl_wds_sample_data_ptr.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.sl_wds_sample_data_ptr.restype = ctypes.c_uint64

    lib.sl_wds_export_sample_arrow.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ArrowArray),
        ctypes.POINTER(ArrowSchema),
    ]
    lib.sl_wds_export_sample_arrow.restype = ctypes.c_int

    lib.sl_wds_export_batch_arrow.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ArrowArray),
        ctypes.POINTER(ArrowSchema),
    ]
    lib.sl_wds_export_batch_arrow.restype = ctypes.c_int

    # Warm-start async C++ PrefetchEngine
    lib.sl_prefetch_create.argtypes = [
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_char_p,
    ]
    lib.sl_prefetch_create.restype = ctypes.c_void_p

    lib.sl_prefetch_destroy.argtypes = [ctypes.c_void_p]
    lib.sl_prefetch_destroy.restype = None

    lib.sl_prefetch_next.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ArrowArray),
        ctypes.POINTER(ArrowSchema),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.sl_prefetch_next.restype = ctypes.c_int

    lib.sl_prefetch_checkpoint_json.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sl_prefetch_checkpoint_json.restype = ctypes.c_int64

    lib.sl_prefetch_total_batches.argtypes = [ctypes.c_void_p]
    lib.sl_prefetch_total_batches.restype = ctypes.c_uint64

    lib.sl_prefetch_first_batch_wait_ns.argtypes = [ctypes.c_void_p]
    lib.sl_prefetch_first_batch_wait_ns.restype = ctypes.c_uint64

    lib.sl_prefetch_create_with_dag.argtypes = [
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.sl_prefetch_create_with_dag.restype = ctypes.c_void_p

    lib.sl_io_uring_available.argtypes = []
    lib.sl_io_uring_available.restype = ctypes.c_int

    lib.sl_prefetch_create_with_backend.argtypes = [
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint32,
    ]
    lib.sl_prefetch_create_with_backend.restype = ctypes.c_void_p

    lib.sl_arrow_inspect_batch_ptrs.argtypes = [
        ctypes.POINTER(ArrowArray),
        ctypes.POINTER(ArrowSchema),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.sl_arrow_inspect_batch_ptrs.restype = ctypes.c_int

    lib.sl_lineage_build_graph_json.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sl_lineage_build_graph_json.restype = ctypes.c_int64

    _LIB = lib
    return _LIB


def _last_error(lib: ctypes.CDLL) -> str:
    raw = lib.sl_last_error()
    return raw.decode("utf-8", errors="replace") if raw else "unknown error"


def live_arrow_buffers() -> int:
    return int(get_lib().sl_live_arrow_buffers())


def live_arrow_schemas() -> int:
    return int(get_lib().sl_live_arrow_schemas())


def io_uring_available() -> bool:
    """Returns True if native Linux io_uring syscalls are permitted on this host."""
    return bool(get_lib().sl_io_uring_available())


def inspect_arrow_batch_ptrs(batch: pa.RecordBatch) -> Tuple[int, int, int, int]:
    """Exports `batch` across the Arrow C ABI into C++ and returns
    `(features_ptr, labels_ptr, num_rows, feature_dim)` as seen by C++."""
    lib = get_lib()
    in_array = ArrowArray()
    in_schema = ArrowSchema()
    batch._export_to_c(ctypes.addressof(in_array), ctypes.addressof(in_schema))

    feat_ptr = ctypes.c_uint64(0)
    lbl_ptr = ctypes.c_uint64(0)
    num_rows = ctypes.c_uint64(0)
    feat_dim = ctypes.c_uint32(0)
    try:
        rc = lib.sl_arrow_inspect_batch_ptrs(
            ctypes.byref(in_array),
            ctypes.byref(in_schema),
            ctypes.byref(feat_ptr),
            ctypes.byref(lbl_ptr),
            ctypes.byref(num_rows),
            ctypes.byref(feat_dim),
        )
        if rc != 0:
            raise RuntimeError(_last_error(lib))
    finally:
        if in_array.release:
            ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowArray))(in_array.release)(
                ctypes.byref(in_array)
            )
        if in_schema.release:
            ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowSchema))(in_schema.release)(
                ctypes.byref(in_schema)
            )
    return int(feat_ptr.value), int(lbl_ptr.value), int(num_rows.value), int(feat_dim.value)


def build_cpp_lineage_graph_json(
    job_id: str,
    dispatcher_id: str,
    dataset_id: str,
    shards: Sequence[Tuple[str, int, int]],
    dag_logical_hash: str,
    dag_physical_hash: str,
    checkpoint_id: str,
    checkpoint_payload_hash: str,
    checkpoint_batches_consumed: int,
    include_proofs: bool = True,
) -> str:
    """Builds a cryptographic Merkle LineageGraph in C++20 and returns its detailed JSON."""
    lib = get_lib()
    n = len(shards)
    s_ids_bytes = [s[0].encode("utf-8") for s in shards]
    c_sids = (ctypes.c_char_p * n)(*s_ids_bytes) if n > 0 else None
    c_recs = (ctypes.c_uint64 * n)(*[int(s[1]) for s in shards]) if n > 0 else None
    c_crcs = (ctypes.c_uint32 * n)(*[int(s[2]) & 0xFFFFFFFF for s in shards]) if n > 0 else None

    args = (
        job_id.encode("utf-8"),
        dispatcher_id.encode("utf-8"),
        dataset_id.encode("utf-8"),
        c_sids,
        c_recs,
        c_crcs,
        ctypes.c_size_t(n),
        dag_logical_hash.encode("utf-8"),
        dag_physical_hash.encode("utf-8"),
        checkpoint_id.encode("utf-8"),
        checkpoint_payload_hash.encode("utf-8"),
        ctypes.c_uint64(checkpoint_batches_consumed),
        ctypes.c_int(1 if include_proofs else 0),
    )
    needed = int(lib.sl_lineage_build_graph_json(*args, None, ctypes.c_size_t(0)))
    if needed < 0:
        raise RuntimeError(f"sl_lineage_build_graph_json failed: {_last_error(lib)}")
    buf = ctypes.create_string_buffer(needed + 1)
    rc = int(lib.sl_lineage_build_graph_json(*args, buf, ctypes.c_size_t(needed + 1)))
    if rc < 0:
        raise RuntimeError(f"sl_lineage_build_graph_json failed: {_last_error(lib)}")
    return buf.value.decode("utf-8")


def write_float32_shard(
    path: str | Path,
    features: np.ndarray,
    labels: np.ndarray,
) -> None:
    """Writes a 64B-aligned SLSHARD1 file from contiguous float32 features & int64 labels."""
    feat = np.ascontiguousarray(features, dtype=np.float32)
    lbl = np.ascontiguousarray(labels, dtype=np.int64)
    if feat.ndim != 2:
        raise ValueError(f"features must be 2D [N, D], got shape {feat.shape}")
    if lbl.ndim != 1 or lbl.shape[0] != feat.shape[0]:
        raise ValueError(f"labels must be 1D [N], got shape {lbl.shape} for N={feat.shape[0]}")

    lib = get_lib()
    rc = lib.sl_shard_write_f32(
        str(path).encode("utf-8"),
        ctypes.c_uint64(feat.shape[0]),
        ctypes.c_uint32(feat.shape[1]),
        feat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        lbl.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    if rc != 0:
        raise RuntimeError(f"sl_shard_write_f32 failed: {_last_error(lib)}")


class ShardReader:
    """Zero-copy mmap reader for SLSHARD1 files over the Apache Arrow C Data Interface."""

    _handle: Optional[int] = None

    def __init__(self, path: str | Path, verify_payload_crc: bool = True) -> None:
        self._handle = None
        self._lib = get_lib()
        self._path = str(path)
        self._handle = self._lib.sl_shard_open(
            self._path.encode("utf-8"),
            ctypes.c_int(1 if verify_payload_crc else 0),
        )
        if not self._handle:
            raise RuntimeError(f"Failed to open shard '{self._path}': {_last_error(self._lib)}")

    def close(self) -> None:
        if self._handle:
            self._lib.sl_shard_close(self._handle)
            self._handle = None

    def __enter__(self) -> "ShardReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _ensure_open(self) -> int:
        if not self._handle:
            raise RuntimeError("ShardReader is closed")
        return self._handle

    @property
    def num_records(self) -> int:
        return int(self._lib.sl_shard_num_records(self._ensure_open()))

    @property
    def feature_dim(self) -> int:
        return int(self._lib.sl_shard_feature_dim(self._ensure_open()))

    def expected_features_ptr(self, start_row: int = 0) -> int:
        """Returns the exact virtual memory address of row `start_row` in mmap."""
        return int(self._lib.sl_shard_features_data_ptr(self._ensure_open(), start_row))

    def expected_labels_ptr(self, start_row: int = 0) -> int:
        """Returns the exact virtual memory address of label `start_row` in mmap."""
        return int(self._lib.sl_shard_labels_data_ptr(self._ensure_open(), start_row))

    def read_features_arrow(self, start_row: int, count: int) -> pa.Array:
        """Zero-copy import of flat features via `pyarrow.Array._import_from_c`."""
        c_array = ArrowArray()
        c_schema = ArrowSchema()
        rc = self._lib.sl_shard_export_features_arrow(
            self._ensure_open(),
            start_row,
            count,
            ctypes.byref(c_array),
            ctypes.byref(c_schema),
        )
        if rc != 0:
            raise RuntimeError(_last_error(self._lib))
        return pa.Array._import_from_c(ctypes.addressof(c_array), ctypes.addressof(c_schema))

    def read_labels_arrow(self, start_row: int, count: int) -> pa.Array:
        """Zero-copy import of int64 labels via `pyarrow.Array._import_from_c`."""
        c_array = ArrowArray()
        c_schema = ArrowSchema()
        rc = self._lib.sl_shard_export_labels_arrow(
            self._ensure_open(),
            start_row,
            count,
            ctypes.byref(c_array),
            ctypes.byref(c_schema),
        )
        if rc != 0:
            raise RuntimeError(_last_error(self._lib))
        return pa.Array._import_from_c(ctypes.addressof(c_array), ctypes.addressof(c_schema))

    def read_batch_arrow(self, start_row: int, count: int) -> pa.RecordBatch:
        """Zero-copy import of Struct RecordBatch via `pyarrow.RecordBatch._import_from_c`."""
        c_array = ArrowArray()
        c_schema = ArrowSchema()
        rc = self._lib.sl_shard_export_batch_arrow(
            self._ensure_open(),
            start_row,
            count,
            ctypes.byref(c_array),
            ctypes.byref(c_schema),
        )
        if rc != 0:
            raise RuntimeError(_last_error(self._lib))
        return pa.RecordBatch._import_from_c(
            ctypes.addressof(c_array), ctypes.addressof(c_schema)
        )

    def read_batch_numpy(self, start_row: int, count: int) -> Tuple[np.ndarray, np.ndarray]:
        """Returns zero-copy NumPy views (features [count, D], labels [count]) over mmap."""
        rb = self.read_batch_arrow(start_row, count)
        feat_col = rb.column("features")
        lbl_col = rb.column("labels")
        feat_np = feat_col.values.to_numpy(zero_copy_only=True).reshape(count, self.feature_dim)
        lbl_np = lbl_col.to_numpy(zero_copy_only=True)
        return feat_np, lbl_np

    def read_batch_torch(self, start_row: int, count: int):
        """Returns zero-copy read-only PyTorch tensors pointing directly into mmap pages."""
        import torch

        feat_np, lbl_np = self.read_batch_numpy(start_row, count)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            return torch.from_numpy(feat_np), torch.from_numpy(lbl_np)


class WebDatasetReader:
    """Zero-copy mmap reader for POSIX ustar WebDataset `.tar` shards."""

    _handle: Optional[int] = None

    def __init__(self, path: str | Path) -> None:
        self._handle = None
        self._lib = get_lib()
        self._path = str(path)
        self._handle = self._lib.sl_wds_open(self._path.encode("utf-8"))
        if not self._handle:
            raise RuntimeError(
                f"Failed to open WebDataset tar '{self._path}': {_last_error(self._lib)}"
            )

    def close(self) -> None:
        if self._handle:
            self._lib.sl_wds_close(self._handle)
            self._handle = None

    def __enter__(self) -> "WebDatasetReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _ensure_open(self) -> int:
        if not self._handle:
            raise RuntimeError("WebDatasetReader is closed")
        return self._handle

    @property
    def num_samples(self) -> int:
        return int(self._lib.sl_wds_num_samples(self._ensure_open()))

    def expected_sample_ptr(self, index: int) -> int:
        return int(self._lib.sl_wds_sample_data_ptr(self._ensure_open(), index))

    def read_sample_arrow(self, index: int) -> pa.Array:
        """Zero-copy uint8 Arrow array pointing directly into the mmap tar payload."""
        c_array = ArrowArray()
        c_schema = ArrowSchema()
        rc = self._lib.sl_wds_export_sample_arrow(
            self._ensure_open(),
            index,
            ctypes.byref(c_array),
            ctypes.byref(c_schema),
        )
        if rc != 0:
            raise RuntimeError(_last_error(self._lib))
        return pa.Array._import_from_c(ctypes.addressof(c_array), ctypes.addressof(c_schema))

    def read_batch_arrow(self, start: int, count: int) -> pa.RecordBatch:
        """Imports a multi-sample RecordBatch ('key', 'payload', 'label') via Arrow C ABI."""
        c_array = ArrowArray()
        c_schema = ArrowSchema()
        rc = self._lib.sl_wds_export_batch_arrow(
            self._ensure_open(),
            start,
            count,
            ctypes.byref(c_array),
            ctypes.byref(c_schema),
        )
        if rc != 0:
            raise RuntimeError(_last_error(self._lib))
        return pa.RecordBatch._import_from_c(
            ctypes.addressof(c_array), ctypes.addressof(c_schema)
        )


class PrefetchIterator:
    """Python wrapper around C++20 warm-start async PrefetchEngine with JSON checkpoints."""

    _handle: Optional[int] = None

    def __init__(
        self,
        shard_paths: Sequence[str | Path],
        batch_size: int = 64,
        num_workers: int = 4,
        prefetch_depth: int = 8,
        warm_start: bool = True,
        shuffle_shards: bool = False,
        epoch: int = 0,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
        simulated_io_delay_us: int = 0,
        resume_checkpoint_json: Optional[str] = None,
        dag_json: Optional[str] = None,
        enable_fusion: bool = True,
        io_backend: str = "mmap",
        use_direct_io: bool = True,
        io_uring_queue_depth: int = 32,
    ) -> None:
        self._handle = None
        self._lib = get_lib()
        backend_map = {"mmap": 0, "io_uring_direct": 1, "posix_pread": 2}
        if io_backend not in backend_map:
            raise ValueError(f"Unsupported io_backend '{io_backend}', expected one of {list(backend_map)}")
        backend_code = backend_map[io_backend]

        encoded: List[bytes] = [str(p).encode("utf-8") for p in shard_paths]
        c_paths = (ctypes.c_char_p * len(encoded))(*encoded)
        ckpt_bytes = (
            resume_checkpoint_json.encode("utf-8")
            if resume_checkpoint_json is not None
            else None
        )
        dag_bytes = dag_json.encode("utf-8") if dag_json is not None else None
        if backend_code != 0:
            self._handle = self._lib.sl_prefetch_create_with_backend(
                c_paths,
                ctypes.c_size_t(len(encoded)),
                ctypes.c_uint64(batch_size),
                ctypes.c_size_t(num_workers),
                ctypes.c_size_t(prefetch_depth),
                ctypes.c_int(1 if warm_start else 0),
                ctypes.c_int(1 if shuffle_shards else 0),
                ctypes.c_uint64(epoch),
                ctypes.c_uint64(seed),
                ctypes.c_uint32(rank),
                ctypes.c_uint32(world_size),
                ctypes.c_uint64(simulated_io_delay_us),
                ckpt_bytes,
                dag_bytes,
                ctypes.c_int(1 if enable_fusion else 0),
                ctypes.c_uint32(backend_code),
                ctypes.c_int(1 if use_direct_io else 0),
                ctypes.c_uint32(io_uring_queue_depth),
            )
        elif dag_bytes is not None:
            self._handle = self._lib.sl_prefetch_create_with_dag(
                c_paths,
                ctypes.c_size_t(len(encoded)),
                ctypes.c_uint64(batch_size),
                ctypes.c_size_t(num_workers),
                ctypes.c_size_t(prefetch_depth),
                ctypes.c_int(1 if warm_start else 0),
                ctypes.c_int(1 if shuffle_shards else 0),
                ctypes.c_uint64(epoch),
                ctypes.c_uint64(seed),
                ctypes.c_uint32(rank),
                ctypes.c_uint32(world_size),
                ctypes.c_uint64(simulated_io_delay_us),
                ckpt_bytes,
                dag_bytes,
                ctypes.c_int(1 if enable_fusion else 0),
            )
        else:
            self._handle = self._lib.sl_prefetch_create(
                c_paths,
                ctypes.c_size_t(len(encoded)),
                ctypes.c_uint64(batch_size),
                ctypes.c_size_t(num_workers),
                ctypes.c_size_t(prefetch_depth),
                ctypes.c_int(1 if warm_start else 0),
                ctypes.c_int(1 if shuffle_shards else 0),
                ctypes.c_uint64(epoch),
                ctypes.c_uint64(seed),
                ctypes.c_uint32(rank),
                ctypes.c_uint32(world_size),
                ctypes.c_uint64(simulated_io_delay_us),
                ckpt_bytes,
            )
        if not self._handle:
            raise RuntimeError(f"sl_prefetch_create failed: {_last_error(self._lib)}")
        self.last_batch_id: int = 0
        self.last_io_ns: int = 0
        self.last_produce_ns: int = 0

    def close(self) -> None:
        if self._handle:
            self._lib.sl_prefetch_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "PrefetchIterator":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _ensure_open(self) -> int:
        if not self._handle:
            raise RuntimeError("PrefetchIterator is closed")
        return self._handle

    @property
    def total_batches(self) -> int:
        return int(self._lib.sl_prefetch_total_batches(self._ensure_open()))

    @property
    def first_batch_wait_ns(self) -> int:
        return int(self._lib.sl_prefetch_first_batch_wait_ns(self._ensure_open()))

    def checkpoint_json(self) -> str:
        h = self._ensure_open()
        needed = int(self._lib.sl_prefetch_checkpoint_json(h, None, 0))
        if needed < 0:
            raise RuntimeError(_last_error(self._lib))
        buf = ctypes.create_string_buffer(needed + 1)
        rc = int(self._lib.sl_prefetch_checkpoint_json(h, buf, needed + 1))
        if rc < 0:
            raise RuntimeError(_last_error(self._lib))
        return buf.value.decode("utf-8")

    def next_arrow(self) -> Optional[pa.RecordBatch]:
        c_array = ArrowArray()
        c_schema = ArrowSchema()
        batch_id = ctypes.c_uint64(0)
        io_ns = ctypes.c_uint64(0)
        produce_ns = ctypes.c_uint64(0)
        rc = self._lib.sl_prefetch_next(
            self._ensure_open(),
            ctypes.byref(c_array),
            ctypes.byref(c_schema),
            ctypes.byref(batch_id),
            ctypes.byref(io_ns),
            ctypes.byref(produce_ns),
        )
        if rc == 0:
            return None
        if rc < 0:
            raise RuntimeError(_last_error(self._lib))
        self.last_batch_id = int(batch_id.value)
        self.last_io_ns = int(io_ns.value)
        self.last_produce_ns = int(produce_ns.value)
        return pa.RecordBatch._import_from_c(
            ctypes.addressof(c_array), ctypes.addressof(c_schema)
        )

    def __iter__(self) -> "PrefetchIterator":
        return self

    def __next__(self) -> Tuple[np.ndarray, np.ndarray]:
        rb = self.next_arrow()
        if rb is None:
            raise StopIteration
        feat_col = rb.column("features")
        lbl_col = rb.column("labels")
        dim = feat_col.type.list_size
        feat_np = feat_col.values.to_numpy(zero_copy_only=True).reshape(rb.num_rows, dim)
        lbl_np = lbl_col.to_numpy(zero_copy_only=True)
        return feat_np, lbl_np

