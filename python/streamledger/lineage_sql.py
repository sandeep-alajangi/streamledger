"""DuckDB SQL Query Bindings over StreamLedger Exported Merkle Lineage Graphs.

Implements exact bit-compatible SHA-256 cryptographic lineage primitives matching
`src/lineage/lineage_collector.cpp` (length-prefixed SHA-256 fields, odd-leaf
Merkle promotion preventing CVE-2012-2459 second-preimage attacks, and canonical
ascending `shard_id` ordering) and exposes a relational DuckDB SQL catalog with
in-SQL cryptographic verification UDFs over:
  - `lineage_runs`:     Dataset -> Shards (Merkle Root) -> TransformDAG -> Checkpoint
  - `shard_manifests`:  Per-job shard manifests (`shard_id`, `num_records`, `content_crc32`, `leaf_hash`)
  - `lineage_edges`:    Deduplicated `(job_id, shard_id, dag_logical_hash, checkpoint_id)` edges
  - `merkle_proofs`:    O(log S) Merkle inclusion proofs per `(job_id, shard_id)`
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import duckdb
import pyarrow as pa


# ============================================================================
# Exact Bit-Compatible SHA-256 Merkle Primitives (mirrors C++ MerkleLineage)
# ============================================================================


def _update_lp(hasher: "hashlib._Hash", field: str) -> None:
    """Length-prefixed UTF-8 SHA-256 update matching C++ `update_lp`."""
    raw = field.encode("utf-8")
    hasher.update(struct.pack("<I", len(raw)))
    hasher.update(raw)


def _hash_pair(left: str, right: str) -> str:
    h = hashlib.sha256()
    h.update(b"NODE")
    _update_lp(h, left)
    _update_lp(h, right)
    return h.hexdigest()


def compute_shard_leaf_hash(shard_id: str, content_crc32: int, num_records: int) -> str:
    """Computes the exact SHA-256 leaf hash for a ShardManifest."""
    h = hashlib.sha256()
    h.update(b"SHARD")
    _update_lp(h, shard_id)
    _update_lp(h, f"{int(content_crc32) & 0xFFFFFFFF:08x}")
    _update_lp(h, str(int(num_records)))
    return h.hexdigest()


def compute_merkle_root(leaf_hashes: Sequence[str]) -> str:
    """Computes Merkle root with odd-leaf promotion (never duplicates trailing leaf)."""
    if not leaf_hashes:
        return hashlib.sha256(b"EMPTY_DATASET").hexdigest()
    level = list(leaf_hashes)
    while len(level) > 1:
        nxt: List[str] = []
        for i in range(0, len(level), 2):
            if i + 1 < len(level):
                nxt.append(_hash_pair(level[i], level[i + 1]))
            else:
                nxt.append(level[i])
        level = nxt
    return level[0]


def generate_merkle_proof(leaf_hashes: Sequence[str], leaf_index: int) -> Dict[str, Any]:
    """Generates an O(log S) Merkle inclusion proof for `leaf_index`."""
    if leaf_index < 0 or leaf_index >= len(leaf_hashes):
        raise IndexError(f"leaf_index {leaf_index} out of range for {len(leaf_hashes)} leaves")
    steps: List[Dict[str, Any]] = []
    level = list(leaf_hashes)
    idx = leaf_index
    while len(level) > 1:
        is_right = (idx % 2) == 1
        if is_right:
            steps.append({"sibling_hash": level[idx - 1], "sibling_is_left": True})
        elif idx + 1 < len(level):
            steps.append({"sibling_hash": level[idx + 1], "sibling_is_left": False})
        nxt: List[str] = []
        for i in range(0, len(level), 2):
            if i + 1 < len(level):
                nxt.append(_hash_pair(level[i], level[i + 1]))
            else:
                nxt.append(level[i])
        level = nxt
        idx //= 2
    return {
        "leaf_index": leaf_index,
        "leaf_hash": leaf_hashes[leaf_index],
        "steps": steps,
    }


def verify_merkle_proof(proof: Dict[str, Any], expected_root: str) -> bool:
    """Verifies an O(log S) Merkle inclusion proof against `expected_root`."""
    current = str(proof["leaf_hash"])
    for step in proof.get("steps", []):
        sib = str(step["sibling_hash"])
        if bool(step["sibling_is_left"]):
            current = _hash_pair(sib, current)
        else:
            current = _hash_pair(current, sib)
    return current == expected_root


def compute_dag_node_hash(
    dataset_id: str,
    num_shards: int,
    dataset_merkle_root: str,
    dag_logical_hash: str,
    dag_physical_hash: str,
) -> str:
    h = hashlib.sha256()
    h.update(b"DAG")
    _update_lp(h, dataset_id)
    _update_lp(h, str(int(num_shards)))
    _update_lp(h, dataset_merkle_root)
    _update_lp(h, dag_logical_hash)
    _update_lp(h, dag_physical_hash)
    return h.hexdigest()


def compute_graph_root_hash(
    dag_node_hash: str,
    job_id: str,
    dispatcher_id: str,
    checkpoint_id: str,
    checkpoint_payload_hash: str,
    checkpoint_batches_consumed: int,
) -> str:
    h = hashlib.sha256()
    h.update(b"CKPT")
    _update_lp(h, dag_node_hash)
    _update_lp(h, job_id)
    _update_lp(h, dispatcher_id)
    _update_lp(h, checkpoint_id)
    _update_lp(h, checkpoint_payload_hash)
    _update_lp(h, str(int(checkpoint_batches_consumed)))
    return h.hexdigest()


@dataclass(frozen=True)
class ShardManifestRecord:
    shard_id: str
    num_records: int
    content_crc32: int


def build_lineage_graph(
    job_id: str,
    dispatcher_id: str,
    dataset_id: str,
    shards: Sequence[ShardManifestRecord | Dict[str, Any]],
    dag_logical_hash: str,
    dag_physical_hash: str,
    checkpoint_id: str,
    checkpoint_payload_hash: str,
    checkpoint_batches_consumed: int,
    include_proofs: bool = True,
) -> Dict[str, Any]:
    """Builds a canonical Merkle-rooted lineage graph dict matching C++ `MerkleLineage`."""
    normalized: List[Dict[str, Any]] = []
    for s in shards:
        if isinstance(s, ShardManifestRecord):
            normalized.append(
                {
                    "shard_id": s.shard_id,
                    "num_records": int(s.num_records),
                    "content_crc32": int(s.content_crc32) & 0xFFFFFFFF,
                }
            )
        else:
            normalized.append(
                {
                    "shard_id": str(s["shard_id"]),
                    "num_records": int(s["num_records"]),
                    "content_crc32": int(s["content_crc32"]) & 0xFFFFFFFF,
                }
            )
    normalized.sort(key=lambda item: item["shard_id"])

    leaf_hashes: List[str] = []
    for item in normalized:
        lh = compute_shard_leaf_hash(
            item["shard_id"], item["content_crc32"], item["num_records"]
        )
        item["leaf_hash"] = lh
        leaf_hashes.append(lh)

    ds_root = compute_merkle_root(leaf_hashes)
    dag_node = compute_dag_node_hash(
        dataset_id, len(normalized), ds_root, dag_logical_hash, dag_physical_hash
    )
    graph_root = compute_graph_root_hash(
        dag_node,
        job_id,
        dispatcher_id,
        checkpoint_id,
        checkpoint_payload_hash,
        checkpoint_batches_consumed,
    )

    proofs: List[Dict[str, Any]] = []
    if include_proofs:
        for idx, item in enumerate(normalized):
            proof = generate_merkle_proof(leaf_hashes, idx)
            proof["shard_id"] = item["shard_id"]
            proofs.append(proof)

    return {
        "job_id": job_id,
        "dispatcher_id": dispatcher_id,
        "dataset_id": dataset_id,
        "num_shards": len(normalized),
        "shards": normalized,
        "shard_leaf_hashes": leaf_hashes,
        "dataset_merkle_root": ds_root,
        "dag_logical_hash": dag_logical_hash,
        "dag_physical_hash": dag_physical_hash,
        "dag_node_hash": dag_node,
        "checkpoint_id": checkpoint_id,
        "checkpoint_payload_hash": checkpoint_payload_hash,
        "checkpoint_batches_consumed": int(checkpoint_batches_consumed),
        "graph_root_hash": graph_root,
        "merkle_proofs": proofs,
    }


def verify_lineage_graph(graph: Dict[str, Any]) -> Tuple[bool, str]:
    """Recomputes every cryptographic link in `graph` and returns `(ok, error_msg)`."""
    shards = graph.get("shards", [])
    if len(shards) != int(graph.get("num_shards", len(shards))):
        return False, "Shard count mismatch vs num_shards"

    for i in range(1, len(shards)):
        if not (str(shards[i - 1]["shard_id"]) < str(shards[i]["shard_id"])):
            return False, f"Non-canonical or duplicate shard_id ordering at index {i}"

    recomputed_leaves: List[str] = []
    for idx, s in enumerate(shards):
        expected_leaf = compute_shard_leaf_hash(
            str(s["shard_id"]), int(s["content_crc32"]), int(s["num_records"])
        )
        recorded_leaf = s.get("leaf_hash")
        if recorded_leaf is not None and recorded_leaf != expected_leaf:
            return False, f"Shard leaf tamper detected at index {idx} ({s['shard_id']})"
        recomputed_leaves.append(expected_leaf)

    ds_root = compute_merkle_root(recomputed_leaves)
    if ds_root != graph.get("dataset_merkle_root"):
        return False, "Dataset Merkle root mismatch"

    dag_node = compute_dag_node_hash(
        str(graph["dataset_id"]),
        len(shards),
        ds_root,
        str(graph["dag_logical_hash"]),
        str(graph["dag_physical_hash"]),
    )
    if dag_node != graph.get("dag_node_hash"):
        return False, "TransformDAG node hash tamper detected"

    root = compute_graph_root_hash(
        dag_node,
        str(graph["job_id"]),
        str(graph["dispatcher_id"]),
        str(graph["checkpoint_id"]),
        str(graph["checkpoint_payload_hash"]),
        int(graph["checkpoint_batches_consumed"]),
    )
    if root != graph.get("graph_root_hash"):
        return False, "Checkpoint / Lineage root tamper detected"

    for proof in graph.get("merkle_proofs", []):
        if not verify_merkle_proof(proof, ds_root):
            return False, f"Merkle inclusion proof failed for shard {proof.get('shard_id')}"

    return True, ""


# ============================================================================
# DuckDB SQL Query Engine over Exported Merkle Lineage Graphs
# ============================================================================


def _udf_verify_proof_json(leaf_hash: str, proof_json: str, expected_root: str) -> bool:
    try:
        steps = json.loads(proof_json)
        return verify_merkle_proof({"leaf_hash": leaf_hash, "steps": steps}, expected_root)
    except Exception:
        return False


class LineageSQLCatalog:
    """DuckDB-backed SQL provenance & cryptographic audit engine for Merkle lineage graphs."""

    def __init__(self, database: str = ":memory:") -> None:
        self._conn = duckdb.connect(database=database)
        self._init_schema()
        self._register_udfs()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "LineageSQLCatalog":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def connection(self) -> duckdb.DuckDBPyConnection:
        if self._conn is None:
            raise RuntimeError("LineageSQLCatalog is closed")
        return self._conn

    def _init_schema(self) -> None:
        c = self.connection
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS lineage_runs (
                job_id VARCHAR PRIMARY KEY,
                dispatcher_id VARCHAR NOT NULL,
                dataset_id VARCHAR NOT NULL,
                num_shards UBIGINT NOT NULL,
                dataset_merkle_root VARCHAR NOT NULL,
                dag_logical_hash VARCHAR NOT NULL,
                dag_physical_hash VARCHAR NOT NULL,
                dag_node_hash VARCHAR NOT NULL,
                checkpoint_id VARCHAR NOT NULL,
                checkpoint_payload_hash VARCHAR NOT NULL,
                checkpoint_batches_consumed UBIGINT NOT NULL,
                graph_root_hash VARCHAR NOT NULL
            );

            CREATE TABLE IF NOT EXISTS shard_manifests (
                job_id VARCHAR NOT NULL,
                dataset_id VARCHAR NOT NULL,
                shard_idx UBIGINT NOT NULL,
                shard_id VARCHAR NOT NULL,
                num_records UBIGINT NOT NULL,
                content_crc32 UBIGINT NOT NULL,
                leaf_hash VARCHAR NOT NULL,
                PRIMARY KEY (job_id, shard_id)
            );

            CREATE TABLE IF NOT EXISTS lineage_edges (
                job_id VARCHAR NOT NULL,
                dataset_id VARCHAR NOT NULL,
                shard_id VARCHAR NOT NULL,
                dag_logical_hash VARCHAR NOT NULL,
                dag_physical_hash VARCHAR NOT NULL,
                checkpoint_id VARCHAR NOT NULL,
                read_count UBIGINT NOT NULL,
                total_rows UBIGINT NOT NULL,
                min_timestamp_ns UBIGINT NOT NULL,
                max_timestamp_ns UBIGINT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS merkle_proofs (
                job_id VARCHAR NOT NULL,
                shard_id VARCHAR NOT NULL,
                leaf_index UBIGINT NOT NULL,
                leaf_hash VARCHAR NOT NULL,
                expected_root VARCHAR NOT NULL,
                proof_json VARCHAR NOT NULL,
                PRIMARY KEY (job_id, shard_id)
            );
            """
        )

    def _register_udfs(self) -> None:
        c = self.connection
        c.create_function(
            "sl_shard_leaf_hash",
            compute_shard_leaf_hash,
            ["VARCHAR", "UBIGINT", "UBIGINT"],
            "VARCHAR",
        )
        c.create_function(
            "sl_verify_merkle_proof",
            _udf_verify_proof_json,
            ["VARCHAR", "VARCHAR", "VARCHAR"],
            "BOOLEAN",
        )
        c.create_function(
            "sl_dag_node_hash",
            compute_dag_node_hash,
            ["VARCHAR", "UBIGINT", "VARCHAR", "VARCHAR", "VARCHAR"],
            "VARCHAR",
        )
        c.create_function(
            "sl_graph_root_hash",
            compute_graph_root_hash,
            ["VARCHAR", "VARCHAR", "VARCHAR", "VARCHAR", "VARCHAR", "UBIGINT"],
            "VARCHAR",
        )

    def ingest_graph(
        self,
        graph: Dict[str, Any] | str,
        default_read_count: int = 1,
    ) -> None:
        """Ingests a single exported Merkle LineageGraph (dict or JSON string)."""
        self.ingest_graphs([graph], default_read_count=default_read_count)

    def ingest_graphs(
        self,
        graphs: Iterable[Dict[str, Any] | str],
        default_read_count: int = 1,
    ) -> int:
        """Bulk-ingests Merkle LineageGraphs via zero-copy PyArrow Tables into DuckDB."""
        parsed: List[Dict[str, Any]] = [
            json.loads(g) if isinstance(g, str) else g for g in graphs
        ]
        if not parsed:
            return 0

        c = self.connection
        job_ids = [str(g["job_id"]) for g in parsed]

        # Clear any existing rows for replaced job_ids in a single batch.
        del_tbl = pa.table({"job_id": pa.array(job_ids, type=pa.string())})
        c.register("_sl_del_jobs", del_tbl)
        try:
            for tbl_name in ("merkle_proofs", "lineage_edges", "shard_manifests", "lineage_runs"):
                c.execute(f"DELETE FROM {tbl_name} WHERE job_id IN (SELECT job_id FROM _sl_del_jobs)")
        finally:
            c.unregister("_sl_del_jobs")

        run_cols: Dict[str, List[Any]] = {
            "job_id": [],
            "dispatcher_id": [],
            "dataset_id": [],
            "num_shards": [],
            "dataset_merkle_root": [],
            "dag_logical_hash": [],
            "dag_physical_hash": [],
            "dag_node_hash": [],
            "checkpoint_id": [],
            "checkpoint_payload_hash": [],
            "checkpoint_batches_consumed": [],
            "graph_root_hash": [],
        }
        shard_cols: Dict[str, List[Any]] = {
            "job_id": [],
            "dataset_id": [],
            "shard_idx": [],
            "shard_id": [],
            "num_records": [],
            "content_crc32": [],
            "leaf_hash": [],
        }
        edge_cols: Dict[str, List[Any]] = {
            "job_id": [],
            "dataset_id": [],
            "shard_id": [],
            "dag_logical_hash": [],
            "dag_physical_hash": [],
            "checkpoint_id": [],
            "read_count": [],
            "total_rows": [],
            "min_timestamp_ns": [],
            "max_timestamp_ns": [],
        }
        proof_cols: Dict[str, List[Any]] = {
            "job_id": [],
            "shard_id": [],
            "leaf_index": [],
            "leaf_hash": [],
            "expected_root": [],
            "proof_json": [],
        }

        for g in parsed:
            job_id = str(g["job_id"])
            dataset_id = str(g["dataset_id"])
            shards = g.get("shards", [])
            ds_root = str(g["dataset_merkle_root"])
            dag_log = str(g["dag_logical_hash"])
            dag_phys = str(g["dag_physical_hash"])
            ckpt_id = str(g["checkpoint_id"])

            run_cols["job_id"].append(job_id)
            run_cols["dispatcher_id"].append(str(g["dispatcher_id"]))
            run_cols["dataset_id"].append(dataset_id)
            run_cols["num_shards"].append(int(g.get("num_shards", len(shards))))
            run_cols["dataset_merkle_root"].append(ds_root)
            run_cols["dag_logical_hash"].append(dag_log)
            run_cols["dag_physical_hash"].append(dag_phys)
            run_cols["dag_node_hash"].append(str(g["dag_node_hash"]))
            run_cols["checkpoint_id"].append(ckpt_id)
            run_cols["checkpoint_payload_hash"].append(str(g["checkpoint_payload_hash"]))
            run_cols["checkpoint_batches_consumed"].append(int(g["checkpoint_batches_consumed"]))
            run_cols["graph_root_hash"].append(str(g["graph_root_hash"]))

            if not shards:
                continue

            leaf_hashes_list = g.get("shard_leaf_hashes", [])
            local_leaves: List[str] = []
            local_sids: List[str] = []
            for idx, s in enumerate(shards):
                sid = str(s["shard_id"])
                nrec = int(s["num_records"])
                crc = int(s["content_crc32"]) & 0xFFFFFFFF
                lh = s.get("leaf_hash")
                if lh is None:
                    lh = (
                        str(leaf_hashes_list[idx])
                        if idx < len(leaf_hashes_list)
                        else compute_shard_leaf_hash(sid, crc, nrec)
                    )
                lh_str = str(lh)
                local_leaves.append(lh_str)
                local_sids.append(sid)

                shard_cols["job_id"].append(job_id)
                shard_cols["dataset_id"].append(dataset_id)
                shard_cols["shard_idx"].append(idx)
                shard_cols["shard_id"].append(sid)
                shard_cols["num_records"].append(nrec)
                shard_cols["content_crc32"].append(crc)
                shard_cols["leaf_hash"].append(lh_str)

                edge_cols["job_id"].append(job_id)
                edge_cols["dataset_id"].append(dataset_id)
                edge_cols["shard_id"].append(sid)
                edge_cols["dag_logical_hash"].append(dag_log)
                edge_cols["dag_physical_hash"].append(dag_phys)
                edge_cols["checkpoint_id"].append(ckpt_id)
                edge_cols["read_count"].append(int(s.get("read_count", default_read_count)))
                edge_cols["total_rows"].append(int(s.get("total_rows", nrec)))
                edge_cols["min_timestamp_ns"].append(int(s.get("min_timestamp_ns", 0)))
                edge_cols["max_timestamp_ns"].append(int(s.get("max_timestamp_ns", 0)))

            proofs = g.get("merkle_proofs", [])
            if not proofs:
                proofs = []
                for idx, sid in enumerate(local_sids):
                    p = generate_merkle_proof(local_leaves, idx)
                    p["shard_id"] = sid
                    proofs.append(p)

            for p in proofs:
                proof_cols["job_id"].append(job_id)
                proof_cols["shard_id"].append(str(p["shard_id"]))
                proof_cols["leaf_index"].append(int(p["leaf_index"]))
                proof_cols["leaf_hash"].append(str(p["leaf_hash"]))
                proof_cols["expected_root"].append(ds_root)
                proof_cols["proof_json"].append(
                    json.dumps(p.get("steps", []), separators=(",", ":"))
                )

        runs_tbl = pa.table(
            {
                "job_id": pa.array(run_cols["job_id"], type=pa.string()),
                "dispatcher_id": pa.array(run_cols["dispatcher_id"], type=pa.string()),
                "dataset_id": pa.array(run_cols["dataset_id"], type=pa.string()),
                "num_shards": pa.array(run_cols["num_shards"], type=pa.uint64()),
                "dataset_merkle_root": pa.array(run_cols["dataset_merkle_root"], type=pa.string()),
                "dag_logical_hash": pa.array(run_cols["dag_logical_hash"], type=pa.string()),
                "dag_physical_hash": pa.array(run_cols["dag_physical_hash"], type=pa.string()),
                "dag_node_hash": pa.array(run_cols["dag_node_hash"], type=pa.string()),
                "checkpoint_id": pa.array(run_cols["checkpoint_id"], type=pa.string()),
                "checkpoint_payload_hash": pa.array(
                    run_cols["checkpoint_payload_hash"], type=pa.string()
                ),
                "checkpoint_batches_consumed": pa.array(
                    run_cols["checkpoint_batches_consumed"], type=pa.uint64()
                ),
                "graph_root_hash": pa.array(run_cols["graph_root_hash"], type=pa.string()),
            }
        )
        c.register("_sl_in_runs", runs_tbl)
        try:
            c.execute("INSERT INTO lineage_runs SELECT * FROM _sl_in_runs")
        finally:
            c.unregister("_sl_in_runs")

        if shard_cols["job_id"]:
            shards_tbl = pa.table(
                {
                    "job_id": pa.array(shard_cols["job_id"], type=pa.string()),
                    "dataset_id": pa.array(shard_cols["dataset_id"], type=pa.string()),
                    "shard_idx": pa.array(shard_cols["shard_idx"], type=pa.uint64()),
                    "shard_id": pa.array(shard_cols["shard_id"], type=pa.string()),
                    "num_records": pa.array(shard_cols["num_records"], type=pa.uint64()),
                    "content_crc32": pa.array(shard_cols["content_crc32"], type=pa.uint64()),
                    "leaf_hash": pa.array(shard_cols["leaf_hash"], type=pa.string()),
                }
            )
            edges_tbl = pa.table(
                {
                    "job_id": pa.array(edge_cols["job_id"], type=pa.string()),
                    "dataset_id": pa.array(edge_cols["dataset_id"], type=pa.string()),
                    "shard_id": pa.array(edge_cols["shard_id"], type=pa.string()),
                    "dag_logical_hash": pa.array(edge_cols["dag_logical_hash"], type=pa.string()),
                    "dag_physical_hash": pa.array(
                        edge_cols["dag_physical_hash"], type=pa.string()
                    ),
                    "checkpoint_id": pa.array(edge_cols["checkpoint_id"], type=pa.string()),
                    "read_count": pa.array(edge_cols["read_count"], type=pa.uint64()),
                    "total_rows": pa.array(edge_cols["total_rows"], type=pa.uint64()),
                    "min_timestamp_ns": pa.array(edge_cols["min_timestamp_ns"], type=pa.uint64()),
                    "max_timestamp_ns": pa.array(edge_cols["max_timestamp_ns"], type=pa.uint64()),
                }
            )
            proofs_tbl = pa.table(
                {
                    "job_id": pa.array(proof_cols["job_id"], type=pa.string()),
                    "shard_id": pa.array(proof_cols["shard_id"], type=pa.string()),
                    "leaf_index": pa.array(proof_cols["leaf_index"], type=pa.uint64()),
                    "leaf_hash": pa.array(proof_cols["leaf_hash"], type=pa.string()),
                    "expected_root": pa.array(proof_cols["expected_root"], type=pa.string()),
                    "proof_json": pa.array(proof_cols["proof_json"], type=pa.string()),
                }
            )
            c.register("_sl_in_shards", shards_tbl)
            c.register("_sl_in_edges", edges_tbl)
            c.register("_sl_in_proofs", proofs_tbl)
            try:
                c.execute("INSERT INTO shard_manifests SELECT * FROM _sl_in_shards")
                c.execute("INSERT INTO lineage_edges SELECT * FROM _sl_in_edges")
                c.execute("INSERT INTO merkle_proofs SELECT * FROM _sl_in_proofs")
            finally:
                c.unregister("_sl_in_shards")
                c.unregister("_sl_in_edges")
                c.unregister("_sl_in_proofs")

        return len(parsed)

    def ingest_json_files(self, paths: Sequence[str | Path]) -> int:
        count = 0
        for p in paths:
            raw = Path(p).read_text(encoding="utf-8")
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                count += self.ingest_graphs(parsed)
            else:
                self.ingest_graph(parsed)
                count += 1
        return count

    def ingest_combined_edges(self, edges: pa.Table | Sequence[Dict[str, Any]]) -> None:
        """Bulk-ingests deduplicated lineage edges (zero-copy via Arrow Table if provided)."""
        c = self.connection
        if isinstance(edges, pa.Table):
            c.register("_sl_tmp_edges", edges)
            try:
                c.execute("INSERT INTO lineage_edges SELECT * FROM _sl_tmp_edges")
            finally:
                c.unregister("_sl_tmp_edges")
            return

        rows = [
            (
                str(e["job_id"]),
                str(e.get("dataset_id", "")),
                str(e["shard_id"]),
                str(e["dag_logical_hash"]),
                str(e.get("dag_physical_hash", e["dag_logical_hash"])),
                str(e.get("checkpoint_id", "")),
                int(e.get("read_count", 1)),
                int(e.get("total_rows", 0)),
                int(e.get("min_timestamp_ns", 0)),
                int(e.get("max_timestamp_ns", 0)),
            )
            for e in edges
        ]
        if rows:
            c.executemany("INSERT INTO lineage_edges VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)

    def query(self, sql: str, params: Optional[Sequence[Any]] = None) -> List[Dict[str, Any]]:
        """Executes an arbitrary DuckDB SQL query and returns list-of-dicts rows."""
        cur = self.connection.execute(sql, list(params) if params is not None else [])
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def query_arrow(self, sql: str, params: Optional[Sequence[Any]] = None) -> pa.Table:
        """Executes an arbitrary DuckDB SQL query returning a zero-copy PyArrow Table."""
        if params is not None:
            rel = self.connection.sql(sql, params=list(params))
        else:
            rel = self.connection.sql(sql)
        if hasattr(rel, "to_arrow_table"):
            return rel.to_arrow_table()
        return rel.arrow()

    def dataset_to_runs_provenance(self, dataset_id: str) -> List[Dict[str, Any]]:
        """Dataset -> Training Runs -> TransformDAG -> Checkpoint provenance query."""
        return self.query(
            """
            SELECT
                r.job_id,
                r.dispatcher_id,
                r.dataset_id,
                r.num_shards,
                COALESCE(SUM(s.num_records), 0) AS total_shard_records,
                r.dataset_merkle_root,
                r.dag_logical_hash,
                r.dag_physical_hash,
                r.checkpoint_id,
                r.checkpoint_batches_consumed,
                r.graph_root_hash
            FROM lineage_runs r
            LEFT JOIN shard_manifests s ON r.job_id = s.job_id
            WHERE r.dataset_id = ?
            GROUP BY
                r.job_id, r.dispatcher_id, r.dataset_id, r.num_shards,
                r.dataset_merkle_root, r.dag_logical_hash, r.dag_physical_hash,
                r.checkpoint_id, r.checkpoint_batches_consumed, r.graph_root_hash
            ORDER BY r.job_id
            """,
            [dataset_id],
        )

    def shard_blast_radius(
        self,
        shard_id: str,
        content_crc32: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Finds every downstream training job, DAG, and checkpoint affected by a shard."""
        if content_crc32 is None:
            return self.query(
                """
                SELECT
                    s.shard_id,
                    s.content_crc32,
                    s.num_records,
                    r.job_id,
                    r.dataset_id,
                    r.dag_logical_hash,
                    r.checkpoint_id,
                    r.graph_root_hash,
                    sl_verify_merkle_proof(p.leaf_hash, p.proof_json, r.dataset_merkle_root)
                        AS merkle_proof_valid
                FROM shard_manifests s
                JOIN lineage_runs r ON s.job_id = r.job_id
                LEFT JOIN merkle_proofs p
                    ON s.job_id = p.job_id AND s.shard_id = p.shard_id
                WHERE s.shard_id = ?
                ORDER BY r.job_id
                """,
                [shard_id],
            )
        return self.query(
            """
            SELECT
                s.shard_id,
                s.content_crc32,
                s.num_records,
                r.job_id,
                r.dataset_id,
                r.dag_logical_hash,
                r.checkpoint_id,
                r.graph_root_hash,
                sl_verify_merkle_proof(p.leaf_hash, p.proof_json, r.dataset_merkle_root)
                    AS merkle_proof_valid
            FROM shard_manifests s
            JOIN lineage_runs r ON s.job_id = r.job_id
            LEFT JOIN merkle_proofs p
                ON s.job_id = p.job_id AND s.shard_id = p.shard_id
            WHERE s.shard_id = ? AND s.content_crc32 = ?
            ORDER BY r.job_id
            """,
            [shard_id, int(content_crc32) & 0xFFFFFFFF],
        )

    def dag_skew_audit(self) -> List[Dict[str, Any]]:
        """Detects datasets trained with differing TransformDAG hashes (skew audit)."""
        return self.query(
            """
            SELECT
                dataset_id,
                dataset_merkle_root,
                COUNT(DISTINCT dag_logical_hash) AS distinct_logical_dags,
                COUNT(DISTINCT dag_physical_hash) AS distinct_physical_dags,
                COUNT(*) AS num_runs,
                LIST(job_id ORDER BY job_id) AS job_ids
            FROM lineage_runs
            GROUP BY dataset_id, dataset_merkle_root
            HAVING COUNT(DISTINCT dag_logical_hash) > 1
            ORDER BY dataset_id
            """
        )

    def verify_all_runs_sql(self) -> List[Dict[str, Any]]:
        """Verifies every ingested run end-to-end via DuckDB SQL UDFs + Merkle root check.

        Checks:
          1. Every shard manifest leaf hash matches `sl_shard_leaf_hash(shard_id, crc32, num_records)`.
          2. Every shard's Merkle inclusion proof validates against `dataset_merkle_root`.
          3. Recomputed Merkle root over canonical ordered shard manifests equals `dataset_merkle_root`.
          4. `dag_node_hash` matches `sl_dag_node_hash(...)`.
          5. `graph_root_hash` matches `sl_graph_root_hash(...)`.
        """
        sql_rows = self.query(
            """
            WITH shard_checks AS (
                SELECT
                    s.job_id,
                    COUNT(*) AS actual_shard_count,
                    BOOL_AND(
                        sl_shard_leaf_hash(s.shard_id, s.content_crc32, s.num_records) = s.leaf_hash
                    ) AS all_leaves_valid,
                    BOOL_AND(
                        p.shard_id IS NOT NULL
                        AND p.leaf_hash = s.leaf_hash
                        AND sl_verify_merkle_proof(p.leaf_hash, p.proof_json, r.dataset_merkle_root)
                    ) AS all_proofs_valid
                FROM shard_manifests s
                JOIN lineage_runs r ON s.job_id = r.job_id
                LEFT JOIN merkle_proofs p
                    ON s.job_id = p.job_id AND s.shard_id = p.shard_id
                GROUP BY s.job_id
            )
            SELECT
                r.job_id,
                r.dataset_id,
                r.checkpoint_id,
                r.num_shards,
                COALESCE(sc.actual_shard_count, 0) AS actual_shard_count,
                COALESCE(sc.all_leaves_valid, r.num_shards = 0) AS all_leaves_valid,
                COALESCE(sc.all_proofs_valid, r.num_shards = 0) AS all_proofs_valid,
                (sl_dag_node_hash(
                    r.dataset_id,
                    r.num_shards,
                    r.dataset_merkle_root,
                    r.dag_logical_hash,
                    r.dag_physical_hash
                ) = r.dag_node_hash) AS dag_node_valid,
                (sl_graph_root_hash(
                    r.dag_node_hash,
                    r.job_id,
                    r.dispatcher_id,
                    r.checkpoint_id,
                    r.checkpoint_payload_hash,
                    r.checkpoint_batches_consumed
                ) = r.graph_root_hash) AS graph_root_valid,
                r.dataset_merkle_root
            FROM lineage_runs r
            LEFT JOIN shard_checks sc ON r.job_id = sc.job_id
            ORDER BY r.job_id
            """
        )

        # Also recompute full Merkle root in canonical shard_id order to catch missing/extra leaves.
        results: List[Dict[str, Any]] = []
        for row in sql_rows:
            job_id = row["job_id"]
            ordered_shards = self.connection.execute(
                """
                SELECT shard_id, content_crc32, num_records
                FROM shard_manifests
                WHERE job_id = ?
                ORDER BY shard_id ASC
                """,
                [job_id],
            ).fetchall()
            recomputed_leaves = [
                compute_shard_leaf_hash(sid, crc, nrec)
                for sid, crc, nrec in ordered_shards
            ]
            merkle_root_valid = (
                compute_merkle_root(recomputed_leaves) == row["dataset_merkle_root"]
                and len(ordered_shards) == int(row["num_shards"])
            )
            verified = bool(
                row["all_leaves_valid"]
                and row["all_proofs_valid"]
                and row["dag_node_valid"]
                and row["graph_root_valid"]
                and merkle_root_valid
            )
            results.append(
                {
                    "job_id": job_id,
                    "dataset_id": row["dataset_id"],
                    "checkpoint_id": row["checkpoint_id"],
                    "num_shards": int(row["num_shards"]),
                    "all_leaves_valid": bool(row["all_leaves_valid"]),
                    "all_proofs_valid": bool(row["all_proofs_valid"]),
                    "merkle_root_valid": merkle_root_valid,
                    "dag_node_valid": bool(row["dag_node_valid"]),
                    "graph_root_valid": bool(row["graph_root_valid"]),
                    "verified": verified,
                }
            )
        return results

    def export_parquet(self, output_dir: str | Path) -> Dict[str, Path]:
        """Exports all lineage tables to Apache Parquet files via DuckDB COPY."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        exported: Dict[str, Path] = {}
        for table in ("lineage_runs", "shard_manifests", "lineage_edges", "merkle_proofs"):
            dest = out / f"{table}.parquet"
            escaped = str(dest).replace("'", "''")
            self.connection.execute(f"COPY {table} TO '{escaped}' (FORMAT PARQUET)")
            exported[table] = dest
        return exported
