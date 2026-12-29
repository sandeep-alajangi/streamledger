#!/usr/bin/env python3
"""Portable 1x-4x NVIDIA CUDA GPU Validation & Benchmark Script for StreamLedger.

Ready to execute on any Linux/CUDA GPU host (A100, H100, L4, T4, RTX 4090):
    # Single GPU:
    python cloud/run_gpu_bench.py --steps 200 --batch-size 512

    # Multi-GPU DDP (e.g. 4x A100/H100 with deterministic rank/world sharding):
    torchrun --nproc_per_node=4 cloud/run_gpu_bench.py --steps 200 --batch-size 512

Features validated on NVIDIA CUDA:
  - Deterministic DDP rank/world-size shard partitioning (zero coordinator RPCs).
  - Zero-copy Arrow C ABI -> pinned host buffer -> async non_blocking H2D stream overlap.
  - Exact CUDA Event timing (`torch.cuda.Event(enable_timing=True)`) correlated with
    StreamLedger's C++20 StallProfiler and Chrome/Perfetto JSON trace export.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from streamledger import (  # noqa: E402
    StallProfiler,
    StreamLedgerLoader,
    TransformDAG,
    write_float32_shard,
)


class ResidualBlock(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.fc2(self.act(self.fc1(x))))


class CudaBenchNet(nn.Module):
    def __init__(self, dim: int = 512, hidden: int = 1024, num_classes: int = 100) -> None:
        super().__init__()
        self.stem = nn.Linear(dim, hidden)
        self.blocks = nn.Sequential(ResidualBlock(hidden), ResidualBlock(hidden))
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.stem(x)))


def main() -> None:
    parser = argparse.ArgumentParser(description="StreamLedger NVIDIA CUDA GPU Benchmark")
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--feature-dim", type=int, default=512)
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument("--rows-per-shard", type=int, default=16384)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prefetch-depth", type=int, default=8)
    parser.add_argument("--trace-out", type=str, default="cuda_streamledger_trace.json")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA GPU not available on this host. Run on a 1x-4x NVIDIA GPU machine.")
        sys.exit(0)

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if world_size > 1:
        torch.distributed.init_process_group(backend="nccl")

    # Generate synthetic SLSHARD1 files on rank 0 (or shared tmp dir).
    tmp_dir = Path(tempfile.gettempdir()) / "streamledger_cuda_shards"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    shard_paths: List[str] = [
        str(tmp_dir / f"cuda_shard_{s:02d}.slshard") for s in range(args.num_shards)
    ]

    if rank == 0:
        rng = np.random.default_rng(42)
        for p in shard_paths:
            if not Path(p).exists():
                feats = rng.uniform(0.0, 255.0, size=(args.rows_per_shard, args.feature_dim)).astype(
                    np.float32
                )
                lbls = rng.integers(0, 100, size=(args.rows_per_shard,), dtype=np.int64)
                write_float32_shard(p, feats, lbls)

    if world_size > 1:
        torch.distributed.barrier()

    dag = (
        TransformDAG("cuda_norm_v1")
        .scale(1.0 / 255.0)
        .offset(-0.45)
        .normalize(mean=0.10, std=0.25)
        .clip(-3.0, 3.0)
        .relu()
    )

    model: nn.Module = CudaBenchNet(dim=args.feature_dim).to(device)
    if world_size > 1:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    # Warmup CUDA kernels + cuBLAS handles
    wx = torch.randn(args.batch_size, args.feature_dim, device=device)
    wy = torch.randint(0, 100, (args.batch_size,), device=device)
    loss_fn(model(wx), wy).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)

    h2d_stream = torch.cuda.Stream(device=device)

    t_wall0 = time.perf_counter()
    completed = 0
    with (
        StreamLedgerLoader(
            shard_paths=shard_paths,
            batch_size=args.batch_size,
            num_workers=args.workers,
            prefetch_depth=args.prefetch_depth,
            warm_start=True,
            shuffle_shards=True,
            rank=rank,
            world_size=world_size,
            dag=dag,
            enable_fusion=True,
        ) as loader,
        StallProfiler(f"cuda_rank{rank}") as profiler,
    ):
        for step_idx in range(args.steps):
            step_start_ns = time.perf_counter_ns()
            t_w0 = time.perf_counter_ns()
            try:
                x_cpu, y_cpu = next(loader)
            except StopIteration:
                break
            t_w1 = time.perf_counter_ns()

            ev_h2d_start = torch.cuda.Event(enable_timing=True)
            ev_h2d_end = torch.cuda.Event(enable_timing=True)
            ev_comp_start = torch.cuda.Event(enable_timing=True)
            ev_comp_end = torch.cuda.Event(enable_timing=True)

            compute_stream = torch.cuda.current_stream(device)
            with torch.cuda.stream(h2d_stream):
                ev_h2d_start.record(h2d_stream)
                x_dev = x_cpu.pin_memory().to(device, non_blocking=True)
                y_dev = y_cpu.pin_memory().to(device, non_blocking=True)
                ev_h2d_end.record(h2d_stream)

            compute_stream.wait_stream(h2d_stream)
            x_dev.record_stream(compute_stream)
            y_dev.record_stream(compute_stream)
            ev_comp_start.record()
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_dev), y_dev)
            loss.backward()
            opt.step()
            ev_comp_end.record()
            torch.cuda.synchronize(device)

            h2d_ns = int(ev_h2d_start.elapsed_time(ev_h2d_end) * 1e6)
            comp_ns = int(ev_comp_start.elapsed_time(ev_comp_end) * 1e6)

            profiler.record_step(
                step_id=step_idx,
                batch_rows=int(x_cpu.shape[0]),
                step_start_ns=step_start_ns,
                worker_io_ns=loader.last_worker_io_ns,
                worker_preproc_ns=loader.last_worker_preproc_ns,
                queue_wait_ns=t_w1 - t_w0,
                h2d_copy_ns=h2d_ns,
                device_compute_ns=comp_ns,
            )
            completed += 1

        wall_sec = time.perf_counter() - t_wall0
        report = profiler.report()

        if rank == 0:
            profiler.write_chrome_trace(args.trace_out, max_steps=100)
            summary = {
                "gpu_name": torch.cuda.get_device_name(device),
                "world_size": world_size,
                "steps": completed,
                "batch_size_per_rank": args.batch_size,
                "aggregate_samples_per_sec": round(
                    (completed * args.batch_size * world_size) / max(wall_sec, 1e-6), 2
                ),
                "steps_per_sec": round(completed / max(wall_sec, 1e-6), 2),
                "stall_report": report,
            }
            print(json.dumps(summary, indent=2))

    if world_size > 1:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
