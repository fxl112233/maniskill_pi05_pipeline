"""Plotting helpers generating clean portfolio figures strictly from JSON artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
        }
    )


def plot_eval_comparison(
    eval_results: dict[str, dict[str, Any]],
    out_path: str | Path,
    title: str = "ManiSkill3 PutOnPlateInScene25: ID vs OOD Success Rate",
) -> Path:
    """Grouped bar chart comparing checkpoints across ID and OOD splits."""
    _style()
    models = list(eval_results.keys())
    if not models:
        raise ValueError("Empty eval_results")
    splits = list(eval_results[models[0]].keys())

    x = np.arange(len(splits))
    width = 0.78 / max(1, len(models))
    palette = ["#2563EB", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6"]

    fig, ax = plt.subplots(figsize=(max(9, len(splits) * 1.35), 4.8))
    for i, model in enumerate(models):
        vals = [100.0 * float(eval_results[model].get(sp, {}).get("success_rate", 0.0)) for sp in splits]
        offset = (i - (len(models) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width, label=model, color=palette[i % len(palette)], alpha=0.92)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 1.2,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(splits, rotation=18, ha="right")
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(0, 108)
    ax.set_title(title)
    ax.legend(frameon=True, loc="upper right")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_sft_efficiency(
    records: list[dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Two-panel chart comparing SFT strategies: Peak VRAM & Throughput / Success."""
    _style()
    names = [r["strategy"] for r in records]
    short_names = [n.replace("qc_action_expert_only", "qc_ae_only").replace("qc_lora_r16_1e5", "qc_lora_1e-5") for n in names]
    vrams = [float(r["peak_vram_gb"]) for r in records]
    tps = [float(r["samples_per_sec"]) for r in records]
    srs = [100.0 * float(r.get("eval_success_rate", 0.0)) for r in records]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))
    colors = ["#2563EB", "#10B981", "#F59E0B", "#8B5CF6", "#0EA5E9"][: len(names)]

    for ax, vals, ylabel, title in (
        (axes[0], vrams, "Peak VRAM (GB)", "GPU Memory (48GB Card)"),
        (axes[1], tps, "Samples / sec", "Training Throughput"),
        (axes[2], srs, "Success Rate (%)", "Eval ID_main SR"),
    ):
        bars = ax.bar(short_names, vals, color=colors, alpha=0.92, width=0.55)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + (max(vals) * 0.03 if max(vals) > 0 else 0.5),
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(range(len(short_names)))
        ax.set_xticklabels(short_names, rotation=24, ha="right")

    axes[2].set_ylim(0, max(105, max(srs) + 12 if srs else 100))
    fig.suptitle("Pi0.5 SFT Strategy Comparison on RTX 4090 (48GB)", fontweight="bold", y=1.02)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_latency_pareto(
    records: list[dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Plot P50/P99 latency vs closed-loop success rate across flow steps / precision."""
    _style()
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for r in records:
        x = float(r["p95_ms"])
        y = 100.0 * float(r["success_rate"])
        label = r["config_name"]
        ax.scatter(x, y, s=110, alpha=0.92)
        ax.annotate(label, (x, y), xytext=(6, 6), textcoords="offset points", fontsize=8.5)
    ax.set_xlabel("Inference Latency P95 (ms)")
    ax.set_ylabel("Closed-Loop Success Rate (%)")
    ax.set_title("Pi0.5 Latency-Success Pareto (Steps / Precision / Compile)")
    ax.set_ylim(-2, 108)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fault_robustness(
    records: list[dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Horizontal bar chart of success rate under hardware fault injection."""
    _style()
    names = [r["fault_name"] for r in records][::-1]
    vals = [100.0 * float(r["success_rate"]) for r in records][::-1]
    colors = ["#10B981" if n == "clean" else ("#EF4444" if v < 40 else "#F59E0B") for n, v in zip(names, vals)]

    fig, ax = plt.subplots(figsize=(8.4, max(4.2, len(names) * 0.42)))
    bars = ax.barh(names, vals, color=colors, alpha=0.92, height=0.62)
    for b, v in zip(bars, vals):
        ax.text(v + 1.2, b.get_y() + b.get_height() / 2.0, f"{v:.1f}%", va="center", fontsize=8.5)
    ax.set_xlim(0, 110)
    ax.set_xlabel("Closed-Loop Success Rate (%)")
    ax.set_title("Async Policy Server Robustness Under Hardware Fault Injection")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_failure_breakdown(
    breakdowns: dict[str, dict[str, int]],
    out_path: str | Path,
) -> Path:
    """Stacked bar chart showing outcome / Bad-Case breakdown per policy."""
    _style()
    policies = list(breakdowns.keys())
    all_cats = sorted({c for d in breakdowns.values() for c in d.keys()})
    # Put success first
    if "success" in all_cats:
        all_cats = ["success"] + [c for c in all_cats if c != "success"]
    color_map = {
        "success": "#10B981",
        "grasp_miss": "#EF4444",
        "drop_or_slip": "#F59E0B",
        "wrong_target_or_misplace": "#8B5CF6",
        "stall_or_oscillation": "#6366F1",
        "timeout_in_progress": "#3B82F6",
        "unknown_failure": "#9CA3AF",
    }

    fig, ax = plt.subplots(figsize=(max(7.2, len(policies) * 1.8), 4.6))
    bottom = np.zeros(len(policies), dtype=np.float64)
    totals = np.array([max(1, sum(breakdowns[p].values())) for p in policies], dtype=np.float64)
    for cat in all_cats:
        fracs = np.array([breakdowns[p].get(cat, 0) for p in policies], dtype=np.float64) / totals * 100.0
        ax.bar(
            policies,
            fracs,
            bottom=bottom,
            label=cat,
            color=color_map.get(cat, "#64748B"),
            width=0.52,
        )
        bottom += fracs

    ax.set_ylabel("Episode Share (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Automatic Failure Taxonomy & Bad-Case Attribution")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
