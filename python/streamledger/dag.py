"""Verified Preprocessing DAG DSL compiling to native C++20 Map-Fused execution.

Design principle (Zero Training-Serving Skew):
    The exact same canonical DAG IR JSON and SHA-256 fingerprint produced by
    this Python DSL is executed natively by StreamLedger's C++20 engine during
    both training (inside lock-free background prefetch workers, outside the GIL)
    and online C++ inference serving.
"""

from __future__ import annotations

import ctypes
import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa

from streamledger.arrow_bridge import ArrowArray, ArrowSchema, _last_error, get_lib


def _ensure_dag_bindings(lib: ctypes.CDLL) -> None:
    if getattr(lib, "_sl_dag_bound", False):
        return
    lib.sl_dag_compile_json.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.sl_dag_compile_json.restype = ctypes.c_void_p

    lib.sl_dag_destroy.argtypes = [ctypes.c_void_p]
    lib.sl_dag_destroy.restype = None

    lib.sl_dag_logical_hash.argtypes = [ctypes.c_void_p]
    lib.sl_dag_logical_hash.restype = ctypes.c_char_p

    lib.sl_dag_physical_hash.argtypes = [ctypes.c_void_p]
    lib.sl_dag_physical_hash.restype = ctypes.c_char_p

    lib.sl_dag_num_logical_ops.argtypes = [ctypes.c_void_p]
    lib.sl_dag_num_logical_ops.restype = ctypes.c_size_t

    lib.sl_dag_num_physical_ops.argtypes = [ctypes.c_void_p]
    lib.sl_dag_num_physical_ops.restype = ctypes.c_size_t

    lib.sl_dag_execute_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.sl_dag_execute_f32.restype = ctypes.c_int

    lib.sl_dag_execute_arrow_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ArrowArray),
        ctypes.POINTER(ArrowSchema),
        ctypes.POINTER(ArrowArray),
        ctypes.POINTER(ArrowSchema),
        ctypes.c_int,
    ]
    lib.sl_dag_execute_arrow_batch.restype = ctypes.c_int
    lib._sl_dag_bound = True  # type: ignore[attr-defined]


@dataclass(frozen=True)
class DagExecTelemetry:
    peak_intermediate_bytes: int
    total_allocated_bytes: int
    num_memory_passes: int
    elapsed_ns: int


class CompiledTransformDAG:
    """Handle to a compiled & Map-Fused native C++20 preprocessing DAG."""

    _handle: Optional[int] = None

    def __init__(self, dag_json: str, enable_fusion: bool = True) -> None:
        self._handle = None
        self._lib = get_lib()
        _ensure_dag_bindings(self._lib)
        self._dag_json = dag_json
        self._enable_fusion = enable_fusion
        self._handle = self._lib.sl_dag_compile_json(
            dag_json.encode("utf-8"),
            ctypes.c_int(1 if enable_fusion else 0),
        )
        if not self._handle:
            raise RuntimeError(f"sl_dag_compile_json failed: {_last_error(self._lib)}")

    def close(self) -> None:
        if self._handle:
            self._lib.sl_dag_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "CompiledTransformDAG":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _ensure_open(self) -> int:
        if not self._handle:
            raise RuntimeError("CompiledTransformDAG is closed")
        return self._handle

    @property
    def dag_json(self) -> str:
        return self._dag_json

    @property
    def logical_hash(self) -> str:
        return self._lib.sl_dag_logical_hash(self._ensure_open()).decode("ascii")

    @property
    def physical_hash(self) -> str:
        return self._lib.sl_dag_physical_hash(self._ensure_open()).decode("ascii")

    @property
    def num_logical_ops(self) -> int:
        return int(self._lib.sl_dag_num_logical_ops(self._ensure_open()))

    @property
    def num_physical_ops(self) -> int:
        return int(self._lib.sl_dag_num_physical_ops(self._ensure_open()))

    def execute(
        self,
        array: np.ndarray,
        fused: Optional[bool] = None,
    ) -> Tuple[np.ndarray, DagExecTelemetry]:
        """Executes the compiled C++20 DAG over a 2D float32 NumPy array."""
        inp = np.ascontiguousarray(array, dtype=np.float32)
        if inp.ndim != 2:
            raise ValueError(f"Expected 2D float32 array [N, D], got shape {inp.shape}")
        out = np.empty_like(inp)

        use_fused = self._enable_fusion if fused is None else fused
        peak_bytes = ctypes.c_uint64(0)
        total_alloc = ctypes.c_uint64(0)
        num_passes = ctypes.c_uint64(0)
        elapsed_ns = ctypes.c_uint64(0)

        rc = self._lib.sl_dag_execute_f32(
            self._ensure_open(),
            inp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_size_t(inp.shape[0]),
            ctypes.c_uint32(inp.shape[1]),
            ctypes.c_int(1 if use_fused else 0),
            ctypes.byref(peak_bytes),
            ctypes.byref(total_alloc),
            ctypes.byref(num_passes),
            ctypes.byref(elapsed_ns),
        )
        if rc != 0:
            raise RuntimeError(f"sl_dag_execute_f32 failed: {_last_error(self._lib)}")

        return out, DagExecTelemetry(
            peak_intermediate_bytes=int(peak_bytes.value),
            total_allocated_bytes=int(total_alloc.value),
            num_memory_passes=int(num_passes.value),
            elapsed_ns=int(elapsed_ns.value),
        )

    def execute_arrow_batch(
        self,
        batch: pa.RecordBatch,
        fused: Optional[bool] = None,
    ) -> pa.RecordBatch:
        """Executes the compiled C++20 DAG directly over an Apache Arrow RecordBatch."""
        use_fused = self._enable_fusion if fused is None else fused
        in_array = ArrowArray()
        in_schema = ArrowSchema()
        batch._export_to_c(ctypes.addressof(in_array), ctypes.addressof(in_schema))

        out_array = ArrowArray()
        out_schema = ArrowSchema()
        try:
            rc = self._lib.sl_dag_execute_arrow_batch(
                self._ensure_open(),
                ctypes.byref(in_array),
                ctypes.byref(in_schema),
                ctypes.byref(out_array),
                ctypes.byref(out_schema),
                ctypes.c_int(1 if use_fused else 0),
            )
            if rc != 0:
                raise RuntimeError(_last_error(self._lib))
        finally:
            # Release exported input C structs if still held.
            if in_array.release:
                ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowArray))(in_array.release)(
                    ctypes.byref(in_array)
                )
            if in_schema.release:
                ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowSchema))(in_schema.release)(
                    ctypes.byref(in_schema)
                )

        return pa.RecordBatch._import_from_c(
            ctypes.addressof(out_array), ctypes.addressof(out_schema)
        )


class TransformDAG:
    """Immutable fluent Python DSL compiling to StreamLedger's verified C++20 DAG IR."""

    def __init__(
        self,
        name: str = "transform_dag",
        version: int = 1,
        ops: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self._name = name
        self._version = version
        self._ops: List[Dict[str, Any]] = list(ops) if ops else []

    def _append(self, op: Dict[str, Any]) -> "TransformDAG":
        return TransformDAG(self._name, self._version, self._ops + [op])

    def _require_finite(self, name: str, val: float) -> float:
        f = float(val)
        if not math.isfinite(f):
            raise ValueError(f"{name} must be finite (non-NaN/Inf), got {val}")
        return f

    def scale(self, factor: float) -> "TransformDAG":
        return self._append({"op": "scale", "param0": self._require_finite("factor", factor), "param1": 0.0})

    def offset(self, bias: float) -> "TransformDAG":
        return self._append({"op": "offset", "param0": self._require_finite("bias", bias), "param1": 0.0})

    def normalize(self, mean: float, std: float) -> "TransformDAG":
        m = self._require_finite("mean", mean)
        s = self._require_finite("std", std)
        if s <= 0.0:
            raise ValueError("std must be > 0")
        return self._append({"op": "normalize", "param0": m, "param1": s})

    def clip(self, min_val: float, max_val: float) -> "TransformDAG":
        lo = self._require_finite("min_val", min_val)
        hi = self._require_finite("max_val", max_val)
        if lo > hi:
            raise ValueError("min_val must be <= max_val")
        return self._append({"op": "clip", "param0": lo, "param1": hi})

    def relu(self) -> "TransformDAG":
        return self._append({"op": "relu", "param0": 0.0, "param1": 0.0})

    def log1p(self) -> "TransformDAG":
        return self._append({"op": "log1p", "param0": 0.0, "param1": 0.0})

    def row_l2_norm(self, eps: float = 1e-6) -> "TransformDAG":
        e = self._require_finite("eps", eps)
        if e <= 0.0:
            raise ValueError("eps must be > 0")
        return self._append({"op": "row_l2_norm", "param0": e, "param1": 0.0})

    def to_json(self) -> str:
        payload = {"name": self._name, "ops": self._ops, "version": self._version}
        return json.dumps(payload, separators=(",", ":"), sort_keys=True, allow_nan=False)

    def compile(self, fuse: bool = True) -> CompiledTransformDAG:
        return CompiledTransformDAG(self.to_json(), enable_fusion=fuse)

    def execute_python_reference(self, array: np.ndarray) -> np.ndarray:
        """Pure-Python / row-wise map() baseline for exactness & speedup benchmarking."""
        import math

        rows = array.tolist()
        for op in self._ops:
            kind = op["op"]
            p0 = op["param0"]
            p1 = op["param1"]
            if kind == "scale":
                rows = [list(map(lambda x: x * p0, row)) for row in rows]
            elif kind == "offset":
                rows = [list(map(lambda x: x + p0, row)) for row in rows]
            elif kind == "normalize":
                inv = 1.0 / p1
                rows = [list(map(lambda x: (x - p0) * inv, row)) for row in rows]
            elif kind == "clip":
                rows = [
                    list(map(lambda x: p0 if x < p0 else (p1 if x > p1 else x), row))
                    for row in rows
                ]
            elif kind == "relu":
                rows = [list(map(lambda x: x if x > 0.0 else 0.0, row)) for row in rows]
            elif kind == "log1p":
                rows = [
                    list(map(lambda x: math.log1p(x if x > 0.0 else 0.0), row))
                    for row in rows
                ]
            elif kind == "row_l2_norm":
                out_rows = []
                for row in rows:
                    denom = max(math.sqrt(sum(x * x for x in row)), p0)
                    out_rows.append([x / denom for x in row])
                rows = out_rows
            else:
                raise ValueError(f"Unsupported op in reference executor: {kind}")
        return np.asarray(rows, dtype=np.float32)
