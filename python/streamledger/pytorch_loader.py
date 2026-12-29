"""PyTorch drop-in training loader backed by StreamLedger's C++20 warm-start engine.

Key advantages over naive PyTorch DataLoader:
  1. Zero-copy mmap -> Apache Arrow C Data Interface -> NumPy -> PyTorch tensors.
  2. Warm-start C++20 thread pool prefetches before step 0 (eliminating cold stalls).
  3. Map-Fused native C++20 preprocessing DAG executes inside background workers
     completely outside the Python GIL.
  4. Built-in nanosecond stage telemetry feeding StallProfiler + Perfetto traces.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Iterator, Optional, Sequence, Tuple

import torch

from streamledger.arrow_bridge import PrefetchIterator
from streamledger.dag import TransformDAG


class StreamLedgerLoader:
    """Drop-in PyTorch batch iterator powered by C++20 warm-start prefetch + fused DAG."""

    def __init__(
        self,
        shard_paths: Sequence[str | Path],
        batch_size: int = 64,
        num_workers: int = 4,
        prefetch_depth: int = 8,
        warm_start: bool = True,
        shuffle_shards: bool = False,
        epoch: int = 0,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
        dag: Optional[TransformDAG] = None,
        enable_fusion: bool = True,
        simulated_io_delay_us: int = 0,
        resume_checkpoint_json: Optional[str] = None,
        io_backend: str = "mmap",
        use_direct_io: bool = True,
        io_uring_queue_depth: int = 32,
    ) -> None:
        self._iter = PrefetchIterator(
            shard_paths=shard_paths,
            batch_size=batch_size,
            num_workers=num_workers,
            prefetch_depth=prefetch_depth,
            warm_start=warm_start,
            shuffle_shards=shuffle_shards,
            epoch=epoch,
            seed=seed,
            rank=rank,
            world_size=world_size,
            simulated_io_delay_us=simulated_io_delay_us,
            resume_checkpoint_json=resume_checkpoint_json,
            dag_json=dag.to_json() if dag is not None else None,
            enable_fusion=enable_fusion,
            io_backend=io_backend,
            use_direct_io=use_direct_io,
            io_uring_queue_depth=io_uring_queue_depth,
        )

    def close(self) -> None:
        self._iter.close()

    def __enter__(self) -> "StreamLedgerLoader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def total_batches(self) -> int:
        return self._iter.total_batches

    @property
    def first_batch_wait_ns(self) -> int:
        return self._iter.first_batch_wait_ns

    @property
    def last_worker_io_ns(self) -> int:
        return self._iter.last_io_ns

    @property
    def last_worker_preproc_ns(self) -> int:
        return max(0, self._iter.last_produce_ns - self._iter.last_io_ns)

    def checkpoint_json(self) -> str:
        return self._iter.checkpoint_json()

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        return self

    def __next__(self) -> Tuple[torch.Tensor, torch.Tensor]:
        feat_np, lbl_np = next(self._iter)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            return torch.from_numpy(feat_np), torch.from_numpy(lbl_np)
