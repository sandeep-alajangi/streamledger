"""Python bindings for StreamLedger's nanosecond GPU/MPS Input-Stall Profiler."""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
from typing import Any, Dict, Optional

from streamledger.arrow_bridge import _last_error, get_lib


def _ensure_profiler_bindings(lib: ctypes.CDLL) -> None:
    if getattr(lib, "_sl_profiler_bound", False):
        return
    lib.sl_profiler_create.argtypes = [ctypes.c_char_p]
    lib.sl_profiler_create.restype = ctypes.c_void_p

    lib.sl_profiler_destroy.argtypes = [ctypes.c_void_p]
    lib.sl_profiler_destroy.restype = None

    lib.sl_profiler_record_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    lib.sl_profiler_record_step.restype = None

    lib.sl_profiler_report_json.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sl_profiler_report_json.restype = ctypes.c_int64

    lib.sl_profiler_write_trace.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sl_profiler_write_trace.restype = ctypes.c_int
    lib._sl_profiler_bound = True  # type: ignore[attr-defined]


class StallProfiler:
    """Correlates C++ pipeline stage timings with MPS/CUDA/CPU training steps."""

    _handle: Optional[int] = None

    def __init__(self, run_name: str = "streamledger_run") -> None:
        self._handle = None
        self._lib = get_lib()
        _ensure_profiler_bindings(self._lib)
        self._handle = self._lib.sl_profiler_create(run_name.encode("utf-8"))
        if not self._handle:
            raise RuntimeError(f"sl_profiler_create failed: {_last_error(self._lib)}")

    def close(self) -> None:
        if self._handle:
            self._lib.sl_profiler_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "StallProfiler":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _ensure_open(self) -> int:
        if not self._handle:
            raise RuntimeError("StallProfiler is closed")
        return self._handle

    def record_step(
        self,
        *,
        step_id: int,
        batch_rows: int,
        step_start_ns: int,
        worker_io_ns: int,
        worker_preproc_ns: int,
        queue_wait_ns: int,
        h2d_copy_ns: int,
        device_compute_ns: int,
    ) -> None:
        self._lib.sl_profiler_record_step(
            self._ensure_open(),
            ctypes.c_uint64(step_id),
            ctypes.c_uint64(batch_rows),
            ctypes.c_uint64(step_start_ns),
            ctypes.c_uint64(worker_io_ns),
            ctypes.c_uint64(worker_preproc_ns),
            ctypes.c_uint64(queue_wait_ns),
            ctypes.c_uint64(h2d_copy_ns),
            ctypes.c_uint64(device_compute_ns),
        )

    def report(self) -> Dict[str, Any]:
        h = self._ensure_open()
        needed = int(self._lib.sl_profiler_report_json(h, None, 0))
        if needed < 0:
            raise RuntimeError(_last_error(self._lib))
        buf = ctypes.create_string_buffer(needed + 1)
        rc = int(self._lib.sl_profiler_report_json(h, buf, needed + 1))
        if rc < 0:
            raise RuntimeError(_last_error(self._lib))
        return json.loads(buf.value.decode("utf-8"))

    def write_chrome_trace(self, path: str | Path, max_steps: int = 120) -> None:
        rc = int(
            self._lib.sl_profiler_write_trace(
                self._ensure_open(),
                str(path).encode("utf-8"),
                ctypes.c_size_t(max_steps),
            )
        )
        if rc != 0:
            raise RuntimeError(_last_error(self._lib))
