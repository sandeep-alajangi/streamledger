"""Zero-copy end-to-end verification: C++ mmap -> Arrow C ABI -> PyArrow -> NumPy -> PyTorch."""

from __future__ import annotations

import gc
import io
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch

from streamledger.arrow_bridge import (
    PrefetchIterator,
    ShardReader,
    WebDatasetReader,
    live_arrow_buffers,
    live_arrow_schemas,
    write_float32_shard,
)


def test_slshard_zero_copy_pointer_equality_arrow_numpy_torch(tmp_path: Path) -> None:
    shard_path = tmp_path / "zerocopy.slshard"
    rng = np.random.default_rng(42)
    num_rows, feat_dim = 512, 32
    features = rng.standard_normal((num_rows, feat_dim)).astype(np.float32)
    labels = np.arange(num_rows, dtype=np.int64) % 10

    write_float32_shard(shard_path, features, labels)

    gc.collect()
    base_bufs = live_arrow_buffers()
    base_schemas = live_arrow_schemas()

    start_row, count = 64, 128
    with ShardReader(shard_path, verify_payload_crc=True) as reader:
        assert reader.num_records == num_rows
        assert reader.feature_dim == feat_dim

        expected_feat_ptr = reader.expected_features_ptr(start_row)
        expected_lbl_ptr = reader.expected_labels_ptr(start_row)

        # 1. Flat Arrow array -> NumPy -> Torch exact pointer equality
        flat_pa = reader.read_features_arrow(start_row, count)
        flat_np = flat_pa.to_numpy(zero_copy_only=True)
        assert flat_np.ctypes.data == expected_feat_ptr

        # 2. RecordBatch -> NumPy -> Torch exact pointer equality
        feat_np, lbl_np = reader.read_batch_numpy(start_row, count)
        assert feat_np.ctypes.data == expected_feat_ptr
        assert lbl_np.ctypes.data == expected_lbl_ptr
        np.testing.assert_allclose(feat_np, features[start_row : start_row + count])
        np.testing.assert_array_equal(lbl_np, labels[start_row : start_row + count])

        feat_t, lbl_t = reader.read_batch_torch(start_row, count)
        assert feat_t.data_ptr() == expected_feat_ptr
        assert lbl_t.data_ptr() == expected_lbl_ptr
        assert feat_t.shape == (count, feat_dim)
        assert lbl_t.shape == (count,)

    # 3. Lifetime safety: ShardReader is now CLOSED, yet Arrow refcount keeps mmap alive!
    np.testing.assert_allclose(feat_t.numpy(), features[start_row : start_row + count])
    np.testing.assert_array_equal(lbl_t.numpy(), labels[start_row : start_row + count])

    # 4. Drop all Python references and verify C++ Arrow refcount returns cleanly to baseline.
    del flat_pa, flat_np, feat_np, lbl_np, feat_t, lbl_t
    gc.collect()
    assert live_arrow_buffers() == base_bufs
    assert live_arrow_schemas() == base_schemas


def test_slshard_detects_bitflip_corruption(tmp_path: Path) -> None:
    shard_path = tmp_path / "corrupt.slshard"
    features = np.ones((16, 8), dtype=np.float32)
    labels = np.arange(16, dtype=np.int64)
    write_float32_shard(shard_path, features, labels)

    raw = bytearray(shard_path.read_bytes())
    raw[128] ^= 0x80  # Flip one bit in features payload
    shard_path.write_bytes(bytes(raw))

    with pytest.raises(RuntimeError, match="CRC32 mismatch"):
        ShardReader(shard_path, verify_payload_crc=True)


def test_webdataset_tar_zero_copy_and_record_batch(tmp_path: Path) -> None:
    tar_path = tmp_path / "wds_shard_0000.tar"
    samples = []
    with tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT) as tf:
        for i in range(10):
            payload = bytes([(i * 19 + j) % 256 for j in range(32 + i * 5)])
            key = f"{i:06d}"
            samples.append((key, payload, i % 4))

            info = tarfile.TarInfo(name=f"{key}.bin")
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))

            cls_bytes = str(i % 4).encode("ascii")
            cls_info = tarfile.TarInfo(name=f"{key}.cls")
            cls_info.size = len(cls_bytes)
            tf.addfile(cls_info, io.BytesIO(cls_bytes))

    gc.collect()
    base_bufs = live_arrow_buffers()

    with WebDatasetReader(tar_path) as reader:
        assert reader.num_samples == 10

        # Zero-copy single sample directly into mmap tar pages
        arr = reader.read_sample_arrow(4)
        arr_np = arr.to_numpy(zero_copy_only=True)
        assert arr_np.ctypes.data == reader.expected_sample_ptr(4)
        assert arr_np.tobytes() == samples[4][1]

        # Batch RecordBatch import via Arrow C Data Interface
        rb = reader.read_batch_arrow(2, 6)
        assert rb.num_rows == 6
        assert rb.schema.names == ["key", "payload", "label"]
        assert rb.column("key").to_pylist() == [s[0] for s in samples[2:8]]
        assert rb.column("payload").to_pylist() == [s[1] for s in samples[2:8]]
        assert rb.column("label").to_pylist() == [s[2] for s in samples[2:8]]

    del arr, arr_np, rb
    gc.collect()
    assert live_arrow_buffers() == base_bufs


def test_python_prefetch_warm_start_and_checkpoint_resume(tmp_path: Path) -> None:
    shard_paths = []
    rng = np.random.default_rng(7)
    for s in range(4):
        p = tmp_path / f"shard_{s:02d}.slshard"
        feats = rng.standard_normal((128, 16)).astype(np.float32)
        lbls = np.arange(s * 128, (s + 1) * 128, dtype=np.int64)
        write_float32_shard(p, feats, lbls)
        shard_paths.append(p)

    # Full baseline run
    baseline = []
    with PrefetchIterator(
        shard_paths, batch_size=32, num_workers=4, prefetch_depth=8,
        warm_start=True, shuffle_shards=True, epoch=2, seed=99,
    ) as it:
        for f_np, l_np in it:
            baseline.append((f_np.copy(), l_np.copy()))

    assert len(baseline) == 16

    # Mid-epoch checkpoint + resume
    stitched = []
    with PrefetchIterator(
        shard_paths, batch_size=32, num_workers=4, prefetch_depth=8,
        warm_start=True, shuffle_shards=True, epoch=2, seed=99,
    ) as it:
        for _ in range(7):
            f_np, l_np = next(it)
            stitched.append((f_np.copy(), l_np.copy()))
        ckpt_json = it.checkpoint_json()

    with PrefetchIterator(
        shard_paths, batch_size=32, num_workers=4, prefetch_depth=8,
        warm_start=True, shuffle_shards=True, epoch=2, seed=99,
        resume_checkpoint_json=ckpt_json,
    ) as resumed:
        for f_np, l_np in resumed:
            stitched.append((f_np.copy(), l_np.copy()))

    assert len(stitched) == len(baseline)
    for (bf, bl), (sf, sl) in zip(baseline, stitched):
        np.testing.assert_array_equal(bf, sf)
        np.testing.assert_array_equal(bl, sl)

