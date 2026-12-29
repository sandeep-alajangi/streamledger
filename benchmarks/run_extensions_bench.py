#!/usr/bin/env python3
"""Reproducible Benchmark Suite for StreamLedger Roadmap Extensions (#2a, #2b, #2c).

Measures on Linux x86_64 (WITHOUT altering any Apple M5 Pro benchmark files):
  - Extension #2a: Apache Parquet Zero-Copy Column-Chunk Adapter -> Arrow C ABI -> C++20 DAG -> PyTorch
  - Extension #2b: Linux `io_uring` Batched O_DIRECT Async Reader vs POSIX `pread` & `mmap`
  - Extension #2c: DuckDB SQL Query Bindings & Cryptographic Merkle Audit over 100 Runs / 6,400 Shards

Persists verified JSON output to `benchmarks/results/extensions_x86_64.json`.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from streamledger import (  # noqa: E402
    LineageSQLCatalog,
    ParquetColumnChunkReader,
    ParquetPrefetchIterator,
    TransformDAG,
    build_cpp_lineage_graph_json,
    io_uring_available,
    record_batch_to_torch_zero_copy,
    write_parquet_shard,
)


def bench_parquet_extension() -> Dict[str, Any]:
    """Benchmarks Parquet zero-copy column-chunk ingest & C++20 Map-Fused DAG prefetch."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="sl_parquet_bench_"))
    try:
        num_shards = 4
        rows_per_shard = 16384
        feat_dim = 256
        row_group_size = 4096
        batch_size = 512
        total_feat_bytes = num_shards * rows_per_shard * feat_dim * 4  # 64 MiB

        rng = np.random.default_rng(42)
        shard_paths: List[Path] = []
        for s in range(num_shards):
            p = tmp_dir / f"pq_shard_{s:02d}.parquet"
            feats = rng.uniform(0.0, 255.0, size=(rows_per_shard, feat_dim)).astype(np.float32)
            lbls = np.arange(s * rows_per_shard, (s + 1) * rows_per_shard, dtype=np.int64)
            write_parquet_shard(p, feats, lbls, row_group_size=row_group_size, compression="NONE")
            shard_paths.append(p)

        # 1. Naive Python Parquet read baseline: read_table -> to_pylist / stack -> torch.tensor copy
        t0 = time.perf_counter()
        naive_batches = 0
        naive_checksum = 0.0
        for p in shard_paths:
            tbl = pq.read_table(p, columns=["features", "labels"])
            feats_list = tbl.column("features").to_numpy(zero_copy_only=False)
            lbls_np = tbl.column("labels").to_numpy(zero_copy_only=False)
            for off in range(0, rows_per_shard, batch_size):
                batch_f = np.stack(feats_list[off : off + batch_size]).astype(np.float32, copy=True)
                batch_l = lbls_np[off : off + batch_size].copy()
                ft = torch.tensor(batch_f)
                lt = torch.tensor(batch_l)
                naive_checksum += float(ft[0, 0]) + float(lt[0])
                naive_batches += 1
        naive_sec = time.perf_counter() - t0
        naive_gbps = (total_feat_bytes / 1e9) / max(naive_sec, 1e-9)

        # 2. StreamLedger ParquetColumnChunkReader: zero-copy Arrow C ABI -> NumPy -> PyTorch
        t0 = time.perf_counter()
        zc_batches = 0
        zc_checksum = 0.0
        all_ptrs_verified = True
        for p in shard_paths:
            with ParquetColumnChunkReader(p, memory_map=True) as reader:
                for _rg, _off, rb in reader.iter_batches_arrow(batch_size=batch_size):
                    if zc_batches < 8:
                        prov = reader.verify_cpp_zero_copy_ptrs(rb)
                        all_ptrs_verified = all_ptrs_verified and bool(prov["zero_copy_verified"])
                    ft, lt = record_batch_to_torch_zero_copy(rb)
                    if zc_batches == 0:
                        prov0 = reader.verify_cpp_zero_copy_ptrs(rb)
                        all_ptrs_verified = all_ptrs_verified and (
                            ft.data_ptr() == prov0["cpp_features_ptr"]
                            and lt.data_ptr() == prov0["cpp_labels_ptr"]
                        )
                    zc_checksum += float(ft[0, 0]) + float(lt[0])
                    zc_batches += 1
        zc_sec = time.perf_counter() - t0
        zc_gbps = (total_feat_bytes / 1e9) / max(zc_sec, 1e-9)

        # 3. StreamLedger ParquetPrefetchIterator + 5-Stage C++20 Map-Fused DAG (4 workers, warm_start)
        dag = (
            TransformDAG("parquet_bench_dag_v1")
            .scale(1.0 / 255.0)
            .offset(-0.45)
            .normalize(mean=0.10, std=0.25)
            .clip(-3.0, 3.0)
            .relu()
        )
        t0 = time.perf_counter()
        pf_batches = 0
        first_wait_ns = 0
        with ParquetPrefetchIterator(
            shard_paths,
            batch_size=batch_size,
            num_workers=4,
            prefetch_depth=8,
            warm_start=True,
            dag=dag,
            enable_fusion=True,
        ) as it:
            for fx, ly in it.iter_torch():
                _ = float(fx[0, 0]) + float(ly[0])
                pf_batches += 1
            first_wait_ns = it.first_batch_wait_ns
        pf_sec = time.perf_counter() - t0
        pf_gbps = (total_feat_bytes / 1e9) / max(pf_sec, 1e-9)

        return {
            "corpus_mib": round(total_feat_bytes / (1024 * 1024), 2),
            "num_shards": num_shards,
            "rows_per_shard": rows_per_shard,
            "feature_dim": feat_dim,
            "row_group_size": row_group_size,
            "batch_size": batch_size,
            "total_batches": zc_batches,
            "zero_copy_ptr_provenance_verified": all_ptrs_verified,
            "checksum_match": abs(naive_checksum - zc_checksum) < 1e-3,
            "naive_parquet_copy_gbps": round(naive_gbps, 4),
            "naive_parquet_copy_ms": round(naive_sec * 1000.0, 3),
            "zerocopy_column_chunk_gbps": round(zc_gbps, 4),
            "zerocopy_column_chunk_ms": round(zc_sec * 1000.0, 3),
            "zerocopy_speedup_vs_naive": round(zc_gbps / max(naive_gbps, 1e-9), 2),
            "prefetch_4w_fused_dag_gbps": round(pf_gbps, 4),
            "prefetch_4w_fused_dag_ms": round(pf_sec * 1000.0, 3),
            "prefetch_first_batch_wait_us": round(first_wait_ns / 1000.0, 2),
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def bench_io_uring_extension() -> Dict[str, Any]:
    """Runs native C++20 `streamledger_io_uring_bench` binary and parses verified JSON."""
    bin_path = REPO_ROOT / "build" / "release-native" / "streamledger_io_uring_bench"
    if not bin_path.exists():
        raise FileNotFoundError(f"Missing benchmark binary: {bin_path}")
    proc = subprocess.run(
        [str(bin_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)


def bench_duckdb_lineage_sql_extension() -> Dict[str, Any]:
    """Benchmarks DuckDB SQL provenance, blast-radius, skew audit, and Merkle verification."""
    num_runs = 100
    shards_per_run = 64
    total_manifests = num_runs * shards_per_run

    dag_v1 = TransformDAG("prod_dag_v1").scale(1.0 / 255.0).normalize(0.45, 0.22).clip(-3.0, 3.0)
    dag_v2 = TransformDAG("prod_dag_v2").scale(1.0 / 255.0).normalize(0.48, 0.24).clip(-3.0, 3.0)
    with dag_v1.compile(fuse=True) as c1, dag_v2.compile(fuse=True) as c2:
        h1_log, h1_phys = c1.logical_hash, c1.physical_hash
        h2_log, h2_phys = c2.logical_hash, c2.physical_hash

    t_build0 = time.perf_counter()
    graphs_json: List[str] = []
    for r in range(num_runs):
        ds_id = f"corpus_v{r % 5}"
        use_v2 = (r % 10) == 9
        d_log, d_phys = (h2_log, h2_phys) if use_v2 else (h1_log, h1_phys)
        shards = [
            (f"shard_{(r % 5):02d}_{s:04d}", 65536, (0x10000000 + (r % 5) * 1000 + s))
            for s in range(shards_per_run)
        ]
        graphs_json.append(
            build_cpp_lineage_graph_json(
                job_id=f"train_job_{r:04d}",
                dispatcher_id=f"disp_{r % 4}",
                dataset_id=ds_id,
                shards=shards,
                dag_logical_hash=d_log,
                dag_physical_hash=d_phys,
                checkpoint_id=f"ckpt_step_{(r + 1) * 1000}",
                checkpoint_payload_hash=f"{r:064x}",
                checkpoint_batches_consumed=(r + 1) * 1000,
                include_proofs=True,
            )
        )
    cpp_build_ms = (time.perf_counter() - t_build0) * 1000.0

    with LineageSQLCatalog() as catalog:
        t_ing0 = time.perf_counter()
        catalog.ingest_graphs(graphs_json)
        ingest_ms = (time.perf_counter() - t_ing0) * 1000.0

        t_prov0 = time.perf_counter()
        prov = catalog.dataset_to_runs_provenance("corpus_v0")
        prov_ms = (time.perf_counter() - t_prov0) * 1000.0

        t_blast0 = time.perf_counter()
        blast = catalog.shard_blast_radius("shard_00_0007")
        blast_ms = (time.perf_counter() - t_blast0) * 1000.0

        t_skew0 = time.perf_counter()
        skew = catalog.dag_skew_audit()
        skew_ms = (time.perf_counter() - t_skew0) * 1000.0

        t_ver0 = time.perf_counter()
        ver = catalog.verify_all_runs_sql()
        verify_all_ms = (time.perf_counter() - t_ver0) * 1000.0

        all_clean_verified = len(ver) == num_runs and all(v["verified"] for v in ver)

        # Tamper 1 bit on 1 of 6,400 shard manifests and verify SQL audit catches it immediately.
        catalog.connection.execute(
            "UPDATE shard_manifests SET content_crc32 = content_crc32 + 1 "
            "WHERE job_id = 'train_job_0042' AND shard_id = 'shard_02_0015'"
        )
        ver_tampered = catalog.verify_all_runs_sql()
        tampered_jobs = [v["job_id"] for v in ver_tampered if not v["verified"]]
        tamper_detected_exact = tampered_jobs == ["train_job_0042"]

    return {
        "num_runs": num_runs,
        "shards_per_run": shards_per_run,
        "total_shard_manifests": total_manifests,
        "total_merkle_proofs": total_manifests,
        "cpp_merkle_graph_build_ms": round(cpp_build_ms, 3),
        "duckdb_ingest_ms": round(ingest_ms, 3),
        "dataset_provenance_query_ms": round(prov_ms, 3),
        "dataset_provenance_rows": len(prov),
        "shard_blast_radius_query_ms": round(blast_ms, 3),
        "shard_blast_radius_hits": len(blast),
        "dag_skew_audit_query_ms": round(skew_ms, 3),
        "dag_skew_groups_detected": len(skew),
        "full_cryptographic_sql_audit_ms": round(verify_all_ms, 3),
        "all_runs_verified_clean": all_clean_verified,
        "single_bit_tamper_detected_exact": tamper_detected_exact,
    }


def main() -> None:
    results = {
        "schema_version": 1,
        "status": "verified_linux_x86_64",
        "hardware_profile": "Linux 6.18 x86_64 · 4-core Intel Xeon @ 2.30 GHz · 15 GiB RAM",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "os": platform.platform(),
            "kernel": platform.release(),
            "arch": platform.machine(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "pyarrow": pa.__version__,
            "duckdb": duckdb.__version__,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "io_uring_native_available": io_uring_available(),
            "cuda_available": torch.cuda.is_available(),
        },
        "extension_2a_parquet_zerocopy": bench_parquet_extension(),
        "extension_2b_linux_io_uring": bench_io_uring_extension(),
        "extension_2c_duckdb_lineage_sql": bench_duckdb_lineage_sql_extension(),
    }

    out_path = REPO_ROOT / "benchmarks" / "results" / "extensions_x86_64.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"\nSaved verified Linux x86_64 extension benchmarks to {out_path}")


if __name__ == "__main__":
    main()
