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
from typing import Optional, Tuple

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

    _LIB = lib
    return _LIB


def _last_error(lib: ctypes.CDLL) -> str:
    raw = lib.sl_last_error()
    return raw.decode("utf-8", errors="replace") if raw else "unknown error"


def live_arrow_buffers() -> int:
    return int(get_lib().sl_live_arrow_buffers())


def live_arrow_schemas() -> int:
    return int(get_lib().sl_live_arrow_schemas())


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

    def __init__(self, path: str | Path, verify_payload_crc: bool = True) -> None:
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

    def __init__(self, path: str | Path) -> None:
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
