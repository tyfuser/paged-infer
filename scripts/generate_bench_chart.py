"""Regenerate docs/bench_chart.png directly from the verified README.md benchmark tables."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0d1117",
            "axes.facecolor": "#131922",
            "axes.edgecolor": "#2d3748",
            "axes.labelcolor": "#e2e8f0",
            "xtick.color": "#94a3b8",
            "ytick.color": "#94a3b8",
            "text.color": "#f1f5f9",
            "grid.color": "#263142",
            "grid.linestyle": "--",
            "grid.alpha": 0.65,
            "font.family": "DejaVu Sans",
        }
    )

    fig, (ax_gpu, ax_cpu) = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=220)
    fig.subplots_adjust(wspace=0.22, left=0.06, right=0.98, top=0.88, bottom=0.16)

    # Panel A (Left): NVIDIA A800-SXM4-80GB v5 GQA+Split-KV (96 MiB L2 Flush) — matches README.md exactly
    gpu_labels = [
        "B=1\nS=2048",
        "B=1\nS=8192",
        "B=8\nS=2048",
        "B=32\nS=2048",
        "B=32\nS=4096",
        "B=64\nS=4096",
        "B=64\nS=8192",
    ]
    gpu_bw = [145.6, 304.9, 581.8, 700.9, 722.2, 736.0, 400.1]
    gpu_colors = [
        "#38bdf8",
        "#38bdf8",
        "#34d399",
        "#34d399",
        "#34d399",
        "#a78bfa",
        "#f59e0b",  # Highlight L2/TLB cliff honestly
    ]

    bars_gpu = ax_gpu.bar(gpu_labels, gpu_bw, width=0.58, color=gpu_colors, zorder=3)
    ax_gpu.set_title("A800-SXM4-80GB v5 GQA+Split-KV (96 MiB L2 Flush)", fontsize=13, pad=10)
    ax_gpu.set_ylabel("Cold-L2 Effective HBM2e BW (GB/s)", fontsize=11)
    ax_gpu.set_ylim(0, 860)
    ax_gpu.yaxis.grid(True, zorder=0)
    ax_gpu.tick_params(axis="x", labelsize=9.5)
    for bar, val in zip(bars_gpu, gpu_bw):
        ax_gpu.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 16,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#f8fafc",
        )
    ax_gpu.annotate(
        "L2/TLB cliff",
        xy=(6, 448),
        xytext=(6.0, 560),
        fontsize=8.5,
        color="#fcd34d",
        fontweight="bold",
        ha="center",
        arrowprops={"arrowstyle": "->", "color": "#fcd34d", "lw": 1.2},
    )

    # Panel B (Right): Qwen2.5-0.5B-Instruct Real CPU Inference (Apple Silicon) — matches README.md exactly
    cpu_labels = [
        "FP32\n(1884.6 MiB)",
        "Q8_0 NEON\n(530.2 MiB)",
        "Q8_0 + Pool\n(530.2 MiB)",
        "Q4_0 (mix Q8)\n(359.6 MiB)",
    ]
    cpu_tps = [18.09, 65.43, 79.94, 74.19]
    cpu_colors = ["#6b7280", "#38bdf8", "#34d399", "#a78bfa"]

    bars_cpu = ax_cpu.bar(cpu_labels, cpu_tps, width=0.52, color=cpu_colors, zorder=3)
    ax_cpu.set_title("Qwen2.5-0.5B-Instruct Real CPU Inference (Apple Silicon)", fontsize=13, pad=10)
    ax_cpu.set_ylabel("Decode Throughput (tok/s)", fontsize=11)
    ax_cpu.set_ylim(0, 95)
    ax_cpu.yaxis.grid(True, zorder=0)
    ax_cpu.tick_params(axis="x", labelsize=9.5)
    for bar, val in zip(bars_cpu, cpu_tps):
        ax_cpu.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.8,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#f8fafc",
        )

    out_path = Path(__file__).resolve().parents[1] / "docs" / "bench_chart.png"
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
