"""StreamLedger: High-throughput, zero-copy, lineage-verified ML input pipeline."""

from streamledger.arrow_bridge import (
    PrefetchIterator,
    ShardReader,
    WebDatasetReader,
    build_cpp_lineage_graph_json,
    inspect_arrow_batch_ptrs,
    io_uring_available,
    live_arrow_buffers,
    live_arrow_schemas,
    write_float32_shard,
)
from streamledger.dag import CompiledTransformDAG, DagExecTelemetry, TransformDAG
from streamledger.lineage_sql import (
    LineageSQLCatalog,
    ShardManifestRecord,
    build_lineage_graph,
    compute_merkle_root,
    compute_shard_leaf_hash,
    generate_merkle_proof,
    verify_lineage_graph,
    verify_merkle_proof,
)
from streamledger.parquet_adapter import (
    ParquetColumnChunkReader,
    ParquetPrefetchIterator,
    arrow_batch_data_ptrs,
    record_batch_to_numpy_zero_copy,
    record_batch_to_torch_zero_copy,
    write_parquet_shard,
)
from streamledger.profiler import StallProfiler
from streamledger.pytorch_loader import StreamLedgerLoader

__all__ = [
    "CompiledTransformDAG",
    "DagExecTelemetry",
    "LineageSQLCatalog",
    "ParquetColumnChunkReader",
    "ParquetPrefetchIterator",
    "PrefetchIterator",
    "ShardManifestRecord",
    "ShardReader",
    "StallProfiler",
    "StreamLedgerLoader",
    "TransformDAG",
    "WebDatasetReader",
    "arrow_batch_data_ptrs",
    "build_cpp_lineage_graph_json",
    "build_lineage_graph",
    "compute_merkle_root",
    "compute_shard_leaf_hash",
    "generate_merkle_proof",
    "inspect_arrow_batch_ptrs",
    "io_uring_available",
    "live_arrow_buffers",
    "live_arrow_schemas",
    "record_batch_to_numpy_zero_copy",
    "record_batch_to_torch_zero_copy",
    "verify_lineage_graph",
    "verify_merkle_proof",
    "write_float32_shard",
    "write_parquet_shard",
]
