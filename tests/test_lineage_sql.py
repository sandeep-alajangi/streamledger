"""Tests for DuckDB SQL query bindings over exported Merkle lineage graphs."""

from __future__ import annotations

import json
from pathlib import Path

from streamledger import (
    LineageSQLCatalog,
    ShardManifestRecord,
    TransformDAG,
    build_cpp_lineage_graph_json,
    build_lineage_graph,
    verify_lineage_graph,
)


def test_cpp_and_python_merkle_lineage_bit_exact_compatibility() -> None:
    """Verifies Python `lineage_sql` SHA-256 Merkle hashes match C++20 `MerkleLineage` bit-for-bit."""
    dag = TransformDAG("compat_dag_v1").scale(1.0 / 255.0).clip(-1.0, 1.0).relu()
    with dag.compile(fuse=True) as compiled:
        dag_log = compiled.logical_hash
        dag_phys = compiled.physical_hash

    # Deliberately unsorted + odd shard count (5) to test canonical sort & odd-leaf promotion.
    raw_shards = [
        ("shard_004", 1024, 0xCAFEBABE),
        ("shard_001", 2048, 0x12345678),
        ("shard_003", 512, 0xDEADBEEF),
        ("shard_000", 4096, 0x0000ABCD),
        ("shard_002", 4096, 0x89ABCDEF),
    ]

    cpp_json = build_cpp_lineage_graph_json(
        job_id="job_compat_01",
        dispatcher_id="disp_rank0",
        dataset_id="imagenet_packed_v1",
        shards=raw_shards,
        dag_logical_hash=dag_log,
        dag_physical_hash=dag_phys,
        checkpoint_id="ckpt_step_5000",
        checkpoint_payload_hash="a" * 64,
        checkpoint_batches_consumed=5000,
        include_proofs=True,
    )
    cpp_graph = json.loads(cpp_json)

    py_graph = build_lineage_graph(
        job_id="job_compat_01",
        dispatcher_id="disp_rank0",
        dataset_id="imagenet_packed_v1",
        shards=[ShardManifestRecord(s, n, c) for s, n, c in raw_shards],
        dag_logical_hash=dag_log,
        dag_physical_hash=dag_phys,
        checkpoint_id="ckpt_step_5000",
        checkpoint_payload_hash="a" * 64,
        checkpoint_batches_consumed=5000,
        include_proofs=True,
    )

    assert cpp_graph["dataset_merkle_root"] == py_graph["dataset_merkle_root"]
    assert cpp_graph["dag_node_hash"] == py_graph["dag_node_hash"]
    assert cpp_graph["graph_root_hash"] == py_graph["graph_root_hash"]
    assert [s["leaf_hash"] for s in cpp_graph["shards"]] == [
        s["leaf_hash"] for s in py_graph["shards"]
    ]
    assert cpp_graph["merkle_proofs"] == py_graph["merkle_proofs"]

    ok, err = verify_lineage_graph(cpp_graph)
    assert ok is True, err


def test_duckdb_provenance_blast_radius_skew_audit_and_parquet_export(tmp_path: Path) -> None:
    dag_v1 = TransformDAG("norm_v1").scale(1.0 / 255.0).clip(0.0, 1.0)
    dag_v2 = TransformDAG("norm_v2").scale(1.0 / 255.0).offset(-0.5).clip(-1.0, 1.0)
    with dag_v1.compile(fuse=True) as c1, dag_v2.compile(fuse=True) as c2:
        h1_log, h1_phys = c1.logical_hash, c1.physical_hash
        h2_log, h2_phys = c2.logical_hash, c2.physical_hash

    shards_a = [
        ("shard_shared_00", 10000, 0x11111111),
        ("shard_shared_01", 10000, 0x22222222),
        ("shard_only_a", 5000, 0x33333333),
    ]
    shards_b = [
        ("shard_shared_00", 10000, 0x11111111),
        ("shard_only_b", 8000, 0x44444444),
    ]

    g_run1 = build_cpp_lineage_graph_json(
        "run_001", "disp_0", "vision_ds_v1", shards_a, h1_log, h1_phys, "ckpt_100", "1" * 64, 100
    )
    g_run2 = build_cpp_lineage_graph_json(
        "run_002", "disp_1", "vision_ds_v1", shards_a, h2_log, h2_phys, "ckpt_200", "2" * 64, 200
    )
    g_run3 = build_cpp_lineage_graph_json(
        "run_003", "disp_0", "vision_ds_v2", shards_b, h1_log, h1_phys, "ckpt_300", "3" * 64, 300
    )

    json_file = tmp_path / "exported_lineage.json"
    json_file.write_text(
        json.dumps([json.loads(g_run1), json.loads(g_run2), json.loads(g_run3)]),
        encoding="utf-8",
    )

    with LineageSQLCatalog() as catalog:
        assert catalog.ingest_json_files([json_file]) == 3

        # 1. Dataset-to-training-run provenance query
        prov = catalog.dataset_to_runs_provenance("vision_ds_v1")
        assert [r["job_id"] for r in prov] == ["run_001", "run_002"]
        assert prov[0]["total_shard_records"] == 25000
        assert prov[0]["dataset_merkle_root"] == prov[1]["dataset_merkle_root"]

        # 2. Shard blast-radius impact query
        blast = catalog.shard_blast_radius("shard_shared_00")
        assert [r["job_id"] for r in blast] == ["run_001", "run_002", "run_003"]
        assert all(r["merkle_proof_valid"] is True for r in blast)

        blast_only_b = catalog.shard_blast_radius("shard_only_b", content_crc32=0x44444444)
        assert [r["job_id"] for r in blast_only_b] == ["run_003"]

        # 3. Training-serving DAG skew audit (same dataset_merkle_root, 2 distinct DAGs!)
        skew = catalog.dag_skew_audit()
        assert len(skew) == 1
        assert skew[0]["dataset_id"] == "vision_ds_v1"
        assert skew[0]["distinct_logical_dags"] == 2
        assert skew[0]["job_ids"] == ["run_001", "run_002"]

        # 4. Zero-copy Arrow Table query result + Parquet export
        tbl = catalog.query_arrow(
            "SELECT job_id, num_shards FROM lineage_runs ORDER BY job_id"
        )
        assert tbl.num_rows == 3
        assert tbl.column("job_id").to_pylist() == ["run_001", "run_002", "run_003"]

        exported = catalog.export_parquet(tmp_path / "lineage_parquet")
        assert all(p.exists() and p.stat().st_size > 0 for p in exported.values())

        # 5. Full cryptographic verification across all runs passes cleanly
        checks = catalog.verify_all_runs_sql()
        assert len(checks) == 3
        assert all(c["verified"] is True for c in checks)


def test_duckdb_sql_cryptographic_tamper_detection_end_to_end() -> None:
    """Mutating any shard CRC32, Merkle proof, DAG hash, checkpoint, or shard set MUST fail SQL audit."""
    shards = [
        ("shard_a", 1024, 0xAAAA0001),
        ("shard_b", 2048, 0xBBBB0002),
        ("shard_c", 4096, 0xCCCC0003),
    ]
    clean_json = build_cpp_lineage_graph_json(
        "job_audit", "disp_0", "ds_secure", shards, "d" * 64, "p" * 64, "ckpt_9", "c" * 64, 900
    )

    with LineageSQLCatalog() as catalog:
        catalog.ingest_graph(clean_json)
        res = catalog.verify_all_runs_sql()
        assert len(res) == 1 and res[0]["verified"] is True

        # Tamper 1: single-bit CRC32 flip in shard_manifests
        catalog.connection.execute(
            "UPDATE shard_manifests SET content_crc32 = content_crc32 + 1 WHERE shard_id = 'shard_b'"
        )
        t1 = catalog.verify_all_runs_sql()[0]
        assert t1["verified"] is False
        assert t1["all_leaves_valid"] is False
        assert t1["merkle_root_valid"] is False

        # Re-ingest clean, Tamper 2: corrupt Merkle proof sibling hash
        catalog.ingest_graph(clean_json)
        catalog.connection.execute(
            "UPDATE merkle_proofs SET proof_json = REPLACE(proof_json, 'a', 'b') WHERE shard_id = 'shard_a'"
        )
        # Ensure proof_json actually changed even if no 'a' was present
        catalog.connection.execute(
            "UPDATE merkle_proofs SET proof_json = '[{\"sibling_hash\":\"0000\",\"sibling_is_left\":false}]' "
            "WHERE shard_id = 'shard_a'"
        )
        t2 = catalog.verify_all_runs_sql()[0]
        assert t2["verified"] is False
        assert t2["all_proofs_valid"] is False

        # Re-ingest clean, Tamper 3: mutate dag_logical_hash on lineage_runs
        catalog.ingest_graph(clean_json)
        catalog.connection.execute(
            "UPDATE lineage_runs SET dag_logical_hash = ? WHERE job_id = 'job_audit'",
            ["e" * 64],
        )
        t3 = catalog.verify_all_runs_sql()[0]
        assert t3["verified"] is False
        assert t3["dag_node_valid"] is False

        # Re-ingest clean, Tamper 4: mutate checkpoint_batches_consumed
        catalog.ingest_graph(clean_json)
        catalog.connection.execute(
            "UPDATE lineage_runs SET checkpoint_batches_consumed = 901 WHERE job_id = 'job_audit'"
        )
        t4 = catalog.verify_all_runs_sql()[0]
        assert t4["verified"] is False
        assert t4["graph_root_valid"] is False

        # Re-ingest clean, Tamper 5: silently delete one shard manifest
        catalog.ingest_graph(clean_json)
        catalog.connection.execute(
            "DELETE FROM shard_manifests WHERE shard_id = 'shard_c'"
        )
        t5 = catalog.verify_all_runs_sql()[0]
        assert t5["verified"] is False
        assert t5["merkle_root_valid"] is False
