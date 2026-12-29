"""Tests for Apache Parquet zero-copy column-chunk adapter & Linux io_uring Python bindings."""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pytest
import torch

from streamledger import (
    ParquetColumnChunkReader,
    ParquetPrefetchIterator,
    PrefetchIterator,
    StreamLedgerLoader,
    TransformDAG,
    io_uring_available,
    live_arrow_buffers,
    live_arrow_schemas,
    record_batch_to_numpy_zero_copy,
    record_batch_to_torch_zero_copy,
    write_float32_shard,
    write_parquet_shard,
)


def test_parquet_zero_copy_column_chunk_pointer_provenance(tmp_path: Path) -> None:
    pq_path = tmp_path / "zerocopy_chunks.parquet"
    rng = np.random.default_rng(101)
    num_rows, feat_dim = 512, 32
    features = rng.standard_normal((num_rows, feat_dim)).astype(np.float32)
    labels = np.arange(num_rows, dtype=np.int64) % 17

    write_parquet_shard(pq_path, features, labels, row_group_size=256, compression="NONE")

    gc.collect()
    base_bufs = live_arrow_buffers()
    base_schemas = live_arrow_schemas()

    with ParquetColumnChunkReader(pq_path) as reader:
        assert reader.num_row_groups == 2
        assert reader.num_rows == num_rows
        assert reader.feature_dim == feat_dim

        rg1 = reader.read_row_group_arrow(1)
        # Non-zero slice inside row group 1: rows [32..96) of RG1 == global [288..352)
        sliced = rg1.slice(32, 64)

        prov = reader.verify_cpp_zero_copy_ptrs(sliced)
        assert prov["zero_copy_verified"] is True
        assert prov["num_rows"] == 64
        assert prov["feature_dim"] == feat_dim
        assert prov["pyarrow_features_ptr"] == prov["cpp_features_ptr"]
        assert prov["pyarrow_features_ptr"] == prov["numpy_features_ptr"]
        assert prov["pyarrow_labels_ptr"] == prov["cpp_labels_ptr"]
        assert prov["pyarrow_labels_ptr"] == prov["numpy_labels_ptr"]

        # PyTorch tensor data_ptr() must also match the exact Arrow column-chunk virtual address!
        feat_t, lbl_t = record_batch_to_torch_zero_copy(sliced)
        assert feat_t.data_ptr() == prov["cpp_features_ptr"]
        assert lbl_t.data_ptr() == prov["cpp_labels_ptr"]
        np.testing.assert_allclose(feat_t.numpy(), features[288:352], atol=1e-6)
        np.testing.assert_array_equal(lbl_t.numpy(), labels[288:352])

    del rg1, sliced, feat_t, lbl_t
    gc.collect()
    assert live_arrow_buffers() == base_bufs
    assert live_arrow_schemas() == base_schemas


def test_parquet_zero_copy_into_cpp_fused_dag(tmp_path: Path) -> None:
    pq_path = tmp_path / "dag_input.parquet"
    rng = np.random.default_rng(7)
    feats = rng.uniform(0.0, 255.0, size=(300, 16)).astype(np.float32)
    lbls = np.arange(300, dtype=np.int64)
    write_parquet_shard(pq_path, feats, lbls, row_group_size=150, compression="SNAPPY")

    dag = (
        TransformDAG("parquet_norm_v1")
        .scale(1.0 / 255.0)
        .offset(-0.45)
        .normalize(mean=0.1, std=0.25)
        .clip(-3.0, 3.0)
        .relu()
    )
    expected = np.maximum(np.clip(((feats / 255.0 - 0.45) - 0.1) / 0.25, -3.0, 3.0), 0.0)

    gc.collect()
    base_bufs = live_arrow_buffers()

    out_feats = []
    out_lbls = []
    with ParquetColumnChunkReader(pq_path) as reader, dag.compile(fuse=True) as compiled:
        for _rg, _off, rb in reader.iter_batches_arrow(batch_size=64):
            assert reader.verify_cpp_zero_copy_ptrs(rb)["zero_copy_verified"] is True
            transformed = reader.execute_dag_zero_copy(rb, compiled, fused=True)
            f_np, l_np = record_batch_to_numpy_zero_copy(transformed)
            out_feats.append(f_np.copy())
            out_lbls.append(l_np.copy())

    np.testing.assert_allclose(np.concatenate(out_feats, axis=0), expected, atol=1e-5)
    np.testing.assert_array_equal(np.concatenate(out_lbls, axis=0), lbls)

    del rb, transformed, f_np, l_np
    gc.collect()
    assert live_arrow_buffers() == base_bufs


def test_parquet_prefetch_warm_start_ddp_and_checkpoint_resume(tmp_path: Path) -> None:
    rng = np.random.default_rng(55)
    paths = []
    for s in range(4):
        p = tmp_path / f"pq_shard_{s:02d}.parquet"
        feats = rng.uniform(0.0, 100.0, size=(128, 16)).astype(np.float32)
        lbls = np.arange(s * 128, (s + 1) * 128, dtype=np.int64)
        write_parquet_shard(p, feats, lbls, row_group_size=64, compression="NONE")
        paths.append(p)

    dag = TransformDAG("pq_prefetch_dag").scale(0.01).clip(0.0, 0.8)

    # 1. Full deterministic run
    baseline = []
    with ParquetPrefetchIterator(
        paths,
        batch_size=32,
        num_workers=2,
        prefetch_depth=6,
        warm_start=True,
        shuffle_shards=True,
        epoch=3,
        seed=99,
        dag=dag,
        enable_fusion=True,
    ) as it:
        assert it.total_batches == 16
        for f_np, l_np in it:
            baseline.append((f_np.copy(), l_np.copy()))

    assert len(baseline) == 16

    # 2. Mid-epoch crash + bit-exact checkpoint resume
    stitched = []
    with ParquetPrefetchIterator(
        paths,
        batch_size=32,
        num_workers=2,
        prefetch_depth=6,
        warm_start=True,
        shuffle_shards=True,
        epoch=3,
        seed=99,
        dag=dag,
        enable_fusion=True,
    ) as it:
        for _ in range(7):
            f_np, l_np = next(it)
            stitched.append((f_np.copy(), l_np.copy()))
        ckpt_json = it.checkpoint_json()

    with ParquetPrefetchIterator(
        paths,
        batch_size=32,
        num_workers=2,
        prefetch_depth=6,
        warm_start=True,
        shuffle_shards=True,
        epoch=3,
        seed=99,
        dag=dag,
        enable_fusion=True,
        resume_checkpoint_json=ckpt_json,
    ) as resumed:
        for f_t, l_t in resumed.iter_torch():
            assert isinstance(f_t, torch.Tensor)
            stitched.append((f_t.numpy().copy(), l_t.numpy().copy()))

    assert len(stitched) == len(baseline)
    for (bf, bl), (sf, sl) in zip(baseline, stitched):
        np.testing.assert_allclose(bf, sf, atol=1e-6)
        np.testing.assert_array_equal(bl, sl)

    # 3. DDP world_size=2 disjoint coverage
    rank_labels = []
    for r in range(2):
        with ParquetPrefetchIterator(
            paths, batch_size=32, num_workers=2, rank=r, world_size=2, shuffle_shards=False
        ) as rit:
            for _, l_np in rit:
                rank_labels.extend(l_np.tolist())
    assert sorted(rank_labels) == list(range(512))


def test_python_prefetch_io_uring_and_pread_backends(tmp_path: Path) -> None:
    # Probe runtime availability cleanly (True on Linux 6.18 with io_uring enabled).
    avail = io_uring_available()
    assert isinstance(avail, bool)

    rng = np.random.default_rng(19)
    paths = []
    for s in range(2):
        p = tmp_path / f"uring_py_{s}.slshard"
        feats = rng.uniform(0.0, 255.0, size=(128, 16)).astype(np.float32)
        lbls = np.arange(s * 128, (s + 1) * 128, dtype=np.int64)
        write_float32_shard(p, feats, lbls)
        paths.append(p)

    dag = TransformDAG("uring_dag").scale(1.0 / 255.0).clip(0.0, 1.0)

    def run_backend(backend: str):
        batches = []
        with StreamLedgerLoader(
            paths,
            batch_size=32,
            num_workers=2,
            prefetch_depth=4,
            warm_start=True,
            dag=dag,
            enable_fusion=True,
            io_backend=backend,
            use_direct_io=True,
        ) as loader:
            for fx, ly in loader:
                batches.append((fx.numpy().copy(), ly.numpy().copy()))
        return batches

    b_mmap = run_backend("mmap")
    b_uring = run_backend("io_uring_direct")
    b_pread = run_backend("posix_pread")

    assert len(b_mmap) == 8
    assert len(b_uring) == 8
    assert len(b_pread) == 8
    for i in range(8):
        np.testing.assert_allclose(b_uring[i][0], b_mmap[i][0], atol=1e-6)
        np.testing.assert_array_equal(b_uring[i][1], b_mmap[i][1])
        np.testing.assert_allclose(b_pread[i][0], b_mmap[i][0], atol=1e-6)
        np.testing.assert_array_equal(b_pread[i][1], b_mmap[i][1])

    with pytest.raises(ValueError, match="Unsupported io_backend"):
        PrefetchIterator(paths, io_backend="invalid_backend")
