"""Tests for Python Preprocessing DAG DSL -> native C++20 Map-Fused executor."""

from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np

from streamledger import (
    PrefetchIterator,
    ShardReader,
    TransformDAG,
    live_arrow_buffers,
    write_float32_shard,
)


def test_python_dag_dsl_equivalence_fusion_and_ram_savings() -> None:
    dag = (
        TransformDAG("tabular_norm_v1")
        .scale(1.0 / 255.0)
        .offset(-0.45)
        .normalize(mean=0.1, std=0.25)
        .clip(-3.0, 3.0)
        .relu()
    )

    rng = np.random.default_rng(123)
    data = rng.uniform(0.0, 255.0, size=(1024, 32)).astype(np.float32)

    with dag.compile(fuse=True) as compiled:
        assert len(compiled.logical_hash) == 64
        assert len(compiled.physical_hash) == 64
        assert compiled.num_logical_ops == 5
        assert compiled.num_physical_ops == 1  # Fused into 1 physical stage!

        out_fused, m_fused = compiled.execute(data, fused=True)
        out_unfused, m_unfused = compiled.execute(data, fused=False)

    # Pure Python map() reference
    t0 = time.perf_counter()
    out_py = dag.execute_python_reference(data)
    py_sec = time.perf_counter() - t0

    np.testing.assert_allclose(out_fused, out_unfused, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(out_fused, out_py, atol=1e-5, rtol=1e-5)

    # Peak intermediate RAM must drop to 0 bytes with Map-Fusion!
    assert m_unfused.peak_intermediate_bytes == 4 * data.nbytes
    assert m_fused.peak_intermediate_bytes == 0
    assert m_fused.num_memory_passes == 1
    assert m_unfused.num_memory_passes == 5

    # Native C++20 fused executor must massively outperform Python map().
    cpp_sec = max(m_fused.elapsed_ns * 1e-9, 1e-9)
    assert py_sec / cpp_sec > 20.0


def test_python_dag_arrow_batch_and_prefetch_integration(tmp_path: Path) -> None:
    shard_path = tmp_path / "dag_prefetch.slshard"
    rng = np.random.default_rng(9)
    feats = rng.uniform(-5.0, 20.0, size=(256, 16)).astype(np.float32)
    lbls = np.arange(256, dtype=np.int64)
    write_float32_shard(shard_path, feats, lbls)

    dag = (
        TransformDAG("serving_exact")
        .scale(0.25)
        .offset(1.5)
        .clip(0.0, 5.0)
    )
    expected = np.clip(feats * 0.25 + 1.5, 0.0, 5.0)

    gc.collect()
    base_bufs = live_arrow_buffers()

    # 1. Direct Arrow RecordBatch execution via C Data Interface
    with ShardReader(shard_path) as reader, dag.compile(fuse=True) as compiled:
        rb_in = reader.read_batch_arrow(0, 64)
        rb_out = compiled.execute_arrow_batch(rb_in, fused=True)
        out_np = rb_out.column("features").values.to_numpy(zero_copy_only=True).reshape(64, 16)
        lbl_np = rb_out.column("labels").to_numpy(zero_copy_only=True)
        np.testing.assert_allclose(out_np, expected[:64], atol=1e-5)
        np.testing.assert_array_equal(lbl_np, lbls[:64])

    # 2. Integrated execution inside C++20 background PrefetchEngine workers (GIL-free!)
    got_feats = []
    got_lbls = []
    with PrefetchIterator(
        [shard_path],
        batch_size=64,
        num_workers=4,
        prefetch_depth=4,
        warm_start=True,
        dag_json=dag.to_json(),
        enable_fusion=True,
    ) as it:
        for f_np, l_np in it:
            got_feats.append(f_np.copy())
            got_lbls.append(l_np.copy())

    np.testing.assert_allclose(np.concatenate(got_feats, axis=0), expected, atol=1e-5)
    np.testing.assert_array_equal(np.concatenate(got_lbls, axis=0), lbls)

    del rb_in, rb_out, out_np, lbl_np, f_np, l_np
    gc.collect()
    assert live_arrow_buffers() == base_bufs
