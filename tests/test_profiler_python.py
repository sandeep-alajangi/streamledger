"""End-to-end Python tests for StreamLedgerLoader and StallProfiler."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from streamledger import (
    StallProfiler,
    StreamLedgerLoader,
    TransformDAG,
    write_float32_shard,
)


def test_streamledger_loader_and_stall_profiler_python(tmp_path: Path) -> None:
    shard_path = tmp_path / "loader_prof.slshard"
    rng = np.random.default_rng(11)
    feats = rng.uniform(0.0, 255.0, size=(128, 16)).astype(np.float32)
    lbls = np.arange(128, dtype=np.int64) % 5
    write_float32_shard(shard_path, feats, lbls)

    dag = TransformDAG("unit_norm").scale(1.0 / 255.0).clip(0.0, 1.0)

    with StreamLedgerLoader(
        [shard_path],
        batch_size=32,
        num_workers=2,
        prefetch_depth=4,
        warm_start=True,
        dag=dag,
        enable_fusion=True,
    ) as loader:
        batches = list(loader)
        assert len(batches) == 4
        assert batches[0][0].shape == (32, 16)
        assert batches[0][1].shape == (32,)
        assert float(batches[0][0].min()) >= 0.0
        assert float(batches[0][0].max()) <= 1.0

    # Verify StallProfiler C ABI + Chrome/Perfetto JSON export
    trace_path = tmp_path / "unit_trace.json"
    with StallProfiler("py_unit_test") as prof:
        for step in range(5):
            prof.record_step(
                step_id=step,
                batch_rows=32,
                step_start_ns=1_000_000_000 + step * 5_000_000,
                worker_io_ns=10_000_000,
                worker_preproc_ns=200_000,
                queue_wait_ns=8_000_000,
                h2d_copy_ns=200_000,
                device_compute_ns=2_000_000,
            )
        rpt = prof.report()
        assert rpt["dominant_cause"] == "STORAGE_IO"
        assert rpt["step_counts"]["STORAGE_IO"] == 5
        prof.write_chrome_trace(trace_path, max_steps=10)

    parsed = json.loads(trace_path.read_text(encoding="utf-8"))
    assert "traceEvents" in parsed
    assert len(parsed["traceEvents"]) > 10
