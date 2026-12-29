#!/usr/bin/env python3
"""Generates high-DPI matplotlib benchmark charts in docs/assets/ from summary.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = REPO_ROOT / "benchmarks" / "results" / "summary.json"
STRESS_PATH = REPO_ROOT / "benchmarks" / "results" / "scale_stress_100m.json"
ASSETS_DIR = REPO_ROOT / "docs" / "assets"


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#94A3B8")
    ax.set_axisbelow(True)


def plot_throughput_and_warmstart(summary: dict) -> None:
    b1_cpp = summary["cpp_benchmarks"]["bench1_arrow_ingest"]
    b1_py = summary["python_arrow_ingest"]
    b2 = summary["cpp_benchmarks"]["bench2_warm_start_prefetch"]
    b5 = summary["pytorch_training_and_profiler"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel 1: Zero-Copy Arrow Ingest Bandwidth (GB/s)
    ax = axes[0]
    labels = [
        "C++ Buffered\nCopy",
        "C++ Zero-Copy\nArrow mmap",
        "Python Naive\nReader",
        "Python Zero-Copy\nArrow->Torch",
    ]
    vals = [
        b1_cpp["buffered_copy_gbps"],
        b1_cpp["zerocopy_mmap_gbps"],
        b1_py["naive_python_reader_gbps"],
        b1_py["streamledger_python_arrow_gbps"],
    ]
    colors = ["#94A3B8", "#2563EB", "#94A3B8", "#059669"]
    bars = ax.bar(labels, vals, color=colors, width=0.58, edgecolor="#1E293B", linewidth=0.6)
    _style_ax(ax)
    ax.set_title("Zero-Copy Arrow C ABI Ingest", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_ylabel("Throughput (GB/s)", fontsize=10)
    ax.set_ylim(0, max(vals) * 1.24)
    ax.tick_params(axis="x", labelsize=8.5)
    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + max(vals) * 0.03,
            f"{v:.1f} GB/s",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#0F172A",
        )

    # Panel 2: Cold vs Warm-Start Step-0 Latency (log scale)
    ax = axes[1]
    w_labels = [
        "PyTorch DL\n(nw=4 spawn)",
        "C++ Prefetch\n(Cold Start)",
        "StreamLedger\n(Warm Start)",
    ]
    w_vals = [
        b5["pytorch_dataloader_nw4_first_batch_ms"],
        b2["cold_first_batch_ms"],
        b2["warm_first_batch_ms"],
    ]
    w_colors = ["#EF4444", "#F59E0B", "#059669"]
    bars = ax.bar(w_labels, w_vals, color=w_colors, width=0.55, edgecolor="#1E293B", linewidth=0.6)
    _style_ax(ax)
    ax.set_yscale("log")
    ax.set_title("First-Batch Latency (Log Scale)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_ylabel("Step-0 Wait Latency (ms, lower is better)", fontsize=9.5)
    ax.set_ylim(0.002, max(w_vals) * 4.0)
    ax.tick_params(axis="x", labelsize=8.8)
    for bar, v in zip(bars, w_vals):
        lbl = f"{v * 1000:.1f} us" if v < 0.1 else f"{v:.1f} ms"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v * 1.35,
            lbl,
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#0F172A",
        )

    # Panel 3: End-to-End PyTorch MPS Training Throughput (steps/s)
    ax = axes[2]
    t_labels = [
        "PyTorch DL\n(nw=4 cold)",
        "PyTorch DL\n(nw=0)",
        "PyTorch DL\n(nw=4 steady)",
        "StreamLedger\n(Warm+Fused)",
    ]
    t_vals = [
        b5["pytorch_dataloader_nw4_cold_steps_per_sec"],
        b5["pytorch_dataloader_nw0_steps_per_sec"],
        b5["pytorch_dataloader_nw4_steady_steps_per_sec"],
        b5["streamledger_steps_per_sec"],
    ]
    t_colors = ["#CBD5E1", "#94A3B8", "#64748B", "#2563EB"]
    bars = ax.bar(t_labels, t_vals, color=t_colors, width=0.58, edgecolor="#1E293B", linewidth=0.6)
    _style_ax(ax)
    ax.set_title("PyTorch MPS Training Throughput", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_ylabel("Training Steps / sec (higher is better)", fontsize=9.5)
    ax.set_ylim(0, max(t_vals) * 1.24)
    ax.tick_params(axis="x", labelsize=8.5)
    for bar, v in zip(bars, t_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + max(t_vals) * 0.03,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#0F172A",
        )

    fig.suptitle(
        "StreamLedger on Apple M5 Pro (18-Core / 48 GiB / PyTorch MPS): Ingest, Warm-Start & End-to-End Training",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = ASSETS_DIR / "throughput_and_warmstart.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_dag_fusion_and_combiner(summary: dict) -> None:
    b3_cpp = summary["cpp_benchmarks"]["bench3_dag_fusion"]
    b3_py = summary["python_dag_comparison"]
    b4 = summary["cpp_benchmarks"]["bench4_lineage_combiner"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel 1: 5-Stage Preprocessing DAG Effective Bandwidth (GB/s) + RAM Callout
    ax = axes[0]
    d_labels = ["C++ Unfused\n(5 passes)", "C++ Map-Fused\n(1 pass)"]
    d_vals = [b3_cpp["unfused_effective_gbps"], b3_cpp["fused_effective_gbps"]]
    bars = ax.bar(d_labels, d_vals, color=["#F59E0B", "#2563EB"], width=0.5, edgecolor="#1E293B", linewidth=0.6)
    _style_ax(ax)
    ax.set_title("Map-Fusion DAG Throughput (32 MiB)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_ylabel("Effective Bandwidth (GB/s)", fontsize=10)
    ax.set_ylim(0, max(d_vals) * 1.28)
    for bar, v in zip(bars, d_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + max(d_vals) * 0.03,
            f"{v:.1f} GB/s",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#0F172A",
        )
    ax.set_xlim(-0.55, 1.45)
    ax.annotate(
        f"{b3_cpp['fused_speedup_vs_unfused']:.2f}x faster\n({b3_py['fused_speedup_vs_python_map']:.0f}x vs Python map)",
        xy=(0.72, d_vals[1] * 0.72),
        xytext=(-0.30, d_vals[1] * 0.76),
        fontsize=8.2,
        fontweight="bold",
        color="#1E40AF",
        bbox=dict(boxstyle="round,pad=0.32", fc="#EFF6FF", ec="#93C5FD"),
    )

    # Panel 2: Transient Host RAM & Allocation Churn (MiB)
    ax = axes[1]
    x = np.arange(2)
    width = 0.34
    peak_mib = [
        b3_cpp["unfused_peak_intermediate_bytes"] / (1024**2),
        b3_cpp["fused_peak_intermediate_bytes"] / (1024**2),
    ]
    churn_mib = [
        b3_cpp["unfused_total_allocated_bytes"] / (1024**2),
        b3_cpp["fused_total_allocated_bytes"] / (1024**2),
    ]
    b_peak = ax.bar(x - width / 2, peak_mib, width, label="Peak Live Intermediate", color="#EF4444", edgecolor="#1E293B", linewidth=0.6)
    b_churn = ax.bar(x + width / 2, churn_mib, width, label="Total Alloc Churn", color="#FB923C", edgecolor="#1E293B", linewidth=0.6)
    _style_ax(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(["Unfused Ping-Pong\n(5 stages)", "Map-Fused Single-Pass\n(1 stage)"], fontsize=9)
    ax.set_title("Intermediate Host RAM Elimination", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_ylabel("Transient Host RAM (MiB, lower is better)", fontsize=9.5)
    ax.set_ylim(0, max(churn_mib) * 1.25)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    for bars_grp in (b_peak, b_churn):
        for bar in bars_grp:
            v = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 3.0,
                f"{v:.0f} MiB",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#0F172A",
            )

    # Panel 3: 10M-Event Lineage Batch Combiner (ms)
    ax = axes[2]
    c_labels = ["Naive Global Sort\n(10M events)", "3-Phase Combiner\n(8T / 64 parts)"]
    naive_ms = b4["naive_sort_ms"]
    p1 = b4["phase1_prededup_ms"]
    p2 = b4["phase2_partition_ms"]
    p3 = b4["phase3_reduce_ms"]
    ax.bar([0], [naive_ms], width=0.5, color="#94A3B8", edgecolor="#1E293B", linewidth=0.6, label="Naive Sort+Scan")
    ax.bar([1], [p1], width=0.5, color="#059669", edgecolor="#1E293B", linewidth=0.6, label="Phase 1: Pre-Dedup")
    ax.bar([1], [p2], bottom=[p1], width=0.5, color="#0EA5E9", edgecolor="#1E293B", linewidth=0.6, label="Phase 2: Partition")
    ax.bar([1], [p3], bottom=[p1 + p2], width=0.5, color="#6366F1", edgecolor="#1E293B", linewidth=0.6, label="Phase 3: Reduce")
    _style_ax(ax)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(c_labels, fontsize=9)
    ax.set_title("10M-Event Lineage Combiner (1,000x Dedup)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_ylabel("Wall Time (ms, lower is better)", fontsize=9.5)
    ax.set_ylim(0, naive_ms * 1.24)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.text(0, naive_ms + 10, f"{naive_ms:.1f} ms", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    tot_3p = b4["three_phase_ms"]
    ax.text(
        1,
        tot_3p + 12,
        f"{tot_3p:.1f} ms\n({b4['combiner_speedup']:.1f}x faster)",
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        color="#047857",
    )

    fig.suptitle(
        "StreamLedger Compiler & Lineage Engine: Map-Fusion Roofline Gains & 10M-Event 3-Phase Combiner",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = ASSETS_DIR / "dag_fusion_and_combiner.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_stall_profiler_attribution(summary: dict) -> None:
    b5 = summary["pytorch_training_and_profiler"]
    scenarios = [
        ("Healthy StreamLedger\n(Attr: DEVICE_COMPUTE)", b5["profiler_healthy_run"]),
        ("Injected Storage Stall\n(Attr: STORAGE_IO)", b5["profiler_injected_storage_io_stall"]),
        ("Injected Python Preproc\n(Attr: CPU_PREPROC)", b5["profiler_injected_cpu_preproc_stall"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.5), dpi=200)
    fig.patch.set_facecolor("white")

    x = np.arange(len(scenarios))
    q_wait = [s[1]["stage_mean_ms"]["queue_wait"] for s in scenarios]
    h2d = [s[1]["stage_mean_ms"]["h2d_copy"] for s in scenarios]
    comp = [s[1]["stage_mean_ms"]["device_compute"] for s in scenarios]

    # Panel 1: Critical-path step time breakdown (stacked ms)
    ax1.bar(x, comp, width=0.52, label="Device Compute (MPS)", color="#059669", edgecolor="#1E293B", linewidth=0.6)
    ax1.bar(x, h2d, bottom=comp, width=0.52, label="H2D Transfer", color="#3B82F6", edgecolor="#1E293B", linewidth=0.6)
    ax1.bar(
        x,
        q_wait,
        bottom=[c + h for c, h in zip(comp, h2d)],
        width=0.52,
        label="Exposed Queue Wait (Stall)",
        color="#EF4444",
        edgecolor="#1E293B",
        linewidth=0.6,
    )
    _style_ax(ax1)
    ax1.set_xticks(x)
    ax1.set_xticklabels([s[0] for s in scenarios], fontsize=8.8)
    ax1.set_ylabel("Mean Step Critical-Path Time (ms)", fontsize=10)
    ax1.set_title("Per-Step Critical-Path Breakdown", fontsize=11.5, fontweight="bold", pad=10)
    totals = [c + h + w for c, h, w in zip(comp, h2d, q_wait)]
    ax1.set_ylim(0, max(totals) * 1.25)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")
    for idx, tot in enumerate(totals):
        ax1.text(idx, tot + 0.4, f"{tot:.2f} ms", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel 2: Accelerator Utilization % + Pinpoint Blame
    utils = [s[1]["accelerator_utilization_pct"] for s in scenarios]
    stalls = [s[1]["exposed_input_stall_pct"] for s in scenarios]
    ax2.bar(x, utils, width=0.52, label="Accelerator Utilization (%)", color="#059669", edgecolor="#1E293B", linewidth=0.6)
    ax2.bar(x, stalls, bottom=utils, width=0.52, label="Exposed Input Stall (%)", color="#FCA5A5", edgecolor="#1E293B", linewidth=0.6)
    _style_ax(ax2)
    ax2.set_xticks(x)
    ax2.set_xticklabels([s[0] for s in scenarios], fontsize=8.8)
    ax2.set_ylabel("Share of Training Step (%)", fontsize=10)
    ax2.set_title("Automated Stall Attribution (100% Accuracy)", fontsize=11.5, fontweight="bold", pad=26)
    ax2.set_ylim(0, 124)
    ax2.legend(
        frameon=False,
        fontsize=8.5,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=2,
    )
    for idx, (u, (_, rpt)) in enumerate(zip(utils, scenarios)):
        cause = rpt["dominant_cause"]
        ax2.text(
            idx,
            102.5,
            f"{u:.1f}% Util\n{cause}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#0F172A",
        )

    fig.suptitle(
        "StreamLedger Automated GPU/MPS Input-Stall Profiler: Pinpointing Compute vs Storage I/O vs CPU Preproc",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = ASSETS_DIR / "stall_profiler_attribution.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_scale_stress_100m(stress: dict) -> None:
    p1 = stress["part1_lineage_100m_combiner"]
    p2 = stress["part2_8gib_corpus_streaming"]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel 1: 1M -> 100M Combiner Wall Time (log scale)
    ax = axes[0]
    sweep = p1["scale_sweep"]
    x = np.arange(len(sweep))
    width = 0.36
    x_labels = [f"{int(pt['num_events'] // 1_000_000)}M\n({pt['raw_bytes']/1e9:.2g} GB)" for pt in sweep]
    naive_ms = [pt["naive_sort_ms"] for pt in sweep]
    fast_ms = [pt["three_phase_16t_ms"] for pt in sweep]
    speedups = [pt["speedup_vs_naive"] for pt in sweep]

    b1 = ax.bar(x - width / 2, naive_ms, width, label="Naive Global Sort", color="#94A3B8", edgecolor="#1E293B", linewidth=0.6)
    b2 = ax.bar(x + width / 2, fast_ms, width, label="3-Phase Combiner (16T)", color="#059669", edgecolor="#1E293B", linewidth=0.6)
    _style_ax(ax)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.5)
    ax.set_ylabel("Wall Time (ms, log scale — lower is better)", fontsize=9.2)
    ax.set_title("1M -> 100M Lineage Combiner Scaling", fontsize=11.2, fontweight="bold", pad=10)
    ax.set_ylim(0.8, max(naive_ms) * 5.0)
    ax.legend(frameon=False, fontsize=8.3, loc="upper left")
    for bar, v in zip(b1, naive_ms):
        lbl = f"{v/1000:.2f}s" if v >= 1000 else f"{v:.0f}ms"
        ax.text(bar.get_x() + bar.get_width() / 2, v * 1.25, lbl, ha="center", va="bottom", fontsize=7.8, color="#334155")
    for bar, v, sp in zip(b2, fast_ms, speedups):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v * 1.32,
            f"{v:.1f}ms\n({sp:.0f}x)",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#047857",
        )

    # Panel 2: 100M-Event (3.2 GB) Thread Scaling (M events/s)
    ax = axes[1]
    ts = p1["thread_sweep_100m"]
    t_labels = [f"{pt['threads']}T" for pt in ts]
    mev_s = [pt["throughput_mevents_per_sec"] for pt in ts]
    bars = ax.bar(t_labels, mev_s, color=["#93C5FD", "#60A5FA", "#3B82F6", "#1D4ED8"], width=0.52, edgecolor="#1E293B", linewidth=0.6)
    _style_ax(ax)
    ax.set_ylabel("Throughput (Million events / sec)", fontsize=9.5)
    ax.set_xlabel("Worker Threads (Apple M5 Pro 18-Core)", fontsize=9)
    ax.set_title("100M-Event (3.2 GB) Thread Scaling", fontsize=11.2, fontweight="bold", pad=10)
    ax.set_ylim(0, max(mev_s) * 1.28)
    for bar, pt in zip(bars, ts):
        v = pt["throughput_mevents_per_sec"]
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + max(mev_s) * 0.03,
            f"{v:.0f} M/s\n({pt['total_ms']:.0f} ms)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#0F172A",
        )
    ax.annotate(
        f"100% bit-exact (100K edges)\nMerkle 2,500 shards: {p1['merkle_100m_build_verify_ms']:.1f} ms",
        xy=(0.04, 0.84),
        xycoords="axes fraction",
        fontsize=8.0,
        fontweight="bold",
        color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.32", fc="#EFF6FF", ec="#93C5FD"),
    )

    # Panel 3: 8.0 GiB Multi-Shard Corpus Streaming (64 x 128 MiB SLSHARD1)
    ax = axes[2]
    cs = p2["thread_sweep_8gib"]
    cx = np.arange(len(cs))
    c_labels = [f"{pt['threads']}T" for pt in cs]
    mmap_gb = [pt["zerocopy_mmap_arrow_gib_per_sec"] for pt in cs]
    pref_gb = [pt["warm_prefetch_fused_dag_gib_per_sec"] for pt in cs]
    buf_gb = p2["buffered_copy_1t_gib_per_sec"]

    c1 = ax.bar(cx - width / 2, mmap_gb, width, label="Zero-Copy Arrow mmap", color="#2563EB", edgecolor="#1E293B", linewidth=0.6)
    c2 = ax.bar(cx + width / 2, pref_gb, width, label="Warm Prefetch + 5-Stage Fused DAG", color="#059669", edgecolor="#1E293B", linewidth=0.6)
    ax.axhline(buf_gb, color="#EF4444", linestyle="--", linewidth=1.3, label=f"Buffered Copy 1T ({buf_gb:.1f} GiB/s)")
    _style_ax(ax)
    ax.set_xticks(cx)
    ax.set_xticklabels(c_labels, fontsize=9)
    ax.set_xlabel("Worker Threads (64 x 128 MiB Shards = 8.0 GiB)", fontsize=9)
    ax.set_ylabel("Sustained Throughput (GiB/s)", fontsize=9.5)
    ax.set_title("8.0 GiB Out-of-Core Corpus Streaming", fontsize=11.2, fontweight="bold", pad=10)
    ax.set_ylim(0, max(mmap_gb) * 1.30)
    ax.legend(frameon=False, fontsize=7.9, loc="upper left")
    for bar, v in zip(c1, mmap_gb):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1E3A8A")
    for bar, v in zip(c2, pref_gb):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#047857")
    max_fp = cs[-1]["peak_phys_footprint_mib"]
    delta_fp = max_fp - p2["baseline_phys_footprint_mib"]
    ax.annotate(
        f"8,192 MiB corpus -> {max_fp:.0f} MiB phys footprint\n(+{delta_fp:.0f} MiB streaming delta @ depth=16)",
        xy=(0.03, 0.67),
        xycoords="axes fraction",
        fontsize=7.6,
        fontweight="bold",
        color="#065F46",
        bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec="#6EE7B7"),
    )

    fig.suptitle(
        "StreamLedger High-Scale Stress Suite (Apple M5 Pro · 18 Cores · 48 GiB): 100M-Event Lineage & 8.0 GiB Out-of-Core Corpus",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = ASSETS_DIR / "scale_stress_100m.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    plot_throughput_and_warmstart(summary)
    plot_dag_fusion_and_combiner(summary)
    plot_stall_profiler_attribution(summary)
    if STRESS_PATH.exists():
        stress = json.loads(STRESS_PATH.read_text(encoding="utf-8"))
        plot_scale_stress_100m(stress)
    for png in sorted(ASSETS_DIR.glob("*.png")):
        print(f"Generated {png} ({png.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
