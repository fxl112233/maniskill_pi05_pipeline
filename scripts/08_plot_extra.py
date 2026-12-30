#!/usr/bin/env python3
"""Generate additional portfolio figures: RL curve, Data QC & ablation, and chunking ablation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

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
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
        }
    )


def plot_rl_curve(rl_json: Path, out_path: Path) -> bool:
    if not rl_json.is_file():
        return False
    data = json.loads(rl_json.read_text(encoding="utf-8"))
    scalars = data.get("scalars", {})
    if not scalars:
        return False
    _style()

    def pick(*candidates):
        for c in candidates:
            if c in scalars:
                return c, scalars[c]
        for k in scalars:
            for c in candidates:
                if c in k:
                    return k, scalars[k]
        return None, None

    panels = [
        ("Success Rate (Train / Eval)", [("env/success_once", "#2563EB", "train success_once"), ("eval/success_once", "#10B981", "eval success_once")]),
        ("PPO Losses & Critic", [("train/actor/policy_loss", "#EF4444", "policy_loss"), ("train/critic/value_loss", "#F59E0B", "value_loss")]),
        ("Rollout Return & Critic EV", [("rollout/returns_mean", "#2563EB", "returns_mean"), ("train/critic/explained_variance", "#8B5CF6", "explained_var")]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    plotted_any = False
    for ax, (title, specs) in zip(axes, panels):
        seen_tags = set()
        for key, color, label in specs:
            k, pts = pick(key)
            if k is None or k in seen_tags:
                continue
            seen_tags.add(k)
            xs = [p["step"] for p in pts]
            ys = [p["value"] for p in pts]
            ax.plot(xs, ys, marker="o", markersize=3.0, linewidth=1.9, color=color, label=label)
            plotted_any = True
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        if seen_tags:
            ax.legend(fontsize=8.5)
    if not plotted_any:
        plt.close(fig)
        return False
    fig.suptitle("Online RL Post-Training (PPO + Flow-Noise) on ManiSkill3", fontweight="bold", y=1.03)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_data_qc_and_ablation(qc_json: Path, sft_json: Path, out_path: Path) -> bool:
    if not qc_json.is_file():
        return False
    qc = json.loads(qc_json.read_text(encoding="utf-8"))
    s = qc["qc_summary"]
    _style()

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    # Left panel: Raw vs Kept vs Rejection breakdown
    cats = ["Kept (QC Pass)"] + list(s["rejection_reason_counts"].keys())
    vals = [s["accepted_episodes"]] + list(s["rejection_reason_counts"].values())
    colors = ["#10B981"] + ["#EF4444", "#F59E0B", "#8B5CF6"][: len(cats) - 1]
    bars = axes[0].bar(cats, vals, color=colors, width=0.52, alpha=0.92)
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 2, str(v), ha="center", va="bottom", fontsize=9)
    axes[0].set_ylabel("Episodes")
    axes[0].set_title(f"ManiSkill3 Data QC Breakdown (Raw={s['total_episodes']})")
    axes[0].tick_params(axis="x", rotation=15)

    # Right panel: QC-filtered vs Raw-unfiltered LoRA eval (if present)
    if sft_json.is_file():
        sft = json.loads(sft_json.read_text(encoding="utf-8"))
        by_name = {r["strategy"]: r for r in sft.get("runs", [])}
        compare_keys = [k for k in ("qc_lora_r16", "raw_lora_r16", "qc_lora_r16_1e5") if k in by_name and by_name[k].get("eval_success_rate") is not None]
        if compare_keys:
            x = np.arange(len(compare_keys))
            id_v = [100 * by_name[k]["eval_success_rate"] for k in compare_keys]
            ood_v = [100 * (by_name[k].get("eval_ood_mean_sr") or 0.0) for k in compare_keys]
            w = 0.34
            b1 = axes[1].bar(x - w / 2, id_v, width=w, color="#2563EB", label="ID_main")
            b2 = axes[1].bar(x + w / 2, ood_v, width=w, color="#10B981", label="OOD mean (3 splits)")
            for bs in (b1, b2):
                for b in bs:
                    axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8)
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(compare_keys, rotation=12)
            axes[1].set_ylim(0, max(60, max(id_v + ood_v) + 15))
            axes[1].set_ylabel("Success Rate (%)")
            axes[1].set_title("Data-Centric & LR Stability Ablation (LoRA r=16)")
            axes[1].legend(fontsize=8.5)
        else:
            axes[1].axis("off")
    else:
        axes[1].axis("off")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_chunking_ablation(chunk_json: Path, out_path: Path) -> bool:
    if not chunk_json.is_file():
        return False
    runs = json.loads(chunk_json.read_text(encoding="utf-8")).get("runs", [])
    if not runs:
        return False
    _style()
    names = [r["config_name"] for r in runs]
    srs = [100 * r["success_rate"] for r in runs]
    rtts = [r["mean_rtt_ms"] for r in runs]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    b1 = axes[0].bar(names, srs, color="#2563EB", alpha=0.92, width=0.55)
    for b, v in zip(b1, srs):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", fontsize=8.5)
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Success Rate (%)")
    axes[0].set_title("Chunk Horizon & Temporal Ensembling SR")
    axes[0].tick_params(axis="x", rotation=18)

    b2 = axes[1].bar(names, rtts, color="#F59E0B", alpha=0.92, width=0.55)
    for b, v in zip(b2, rtts):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.0f}", ha="center", fontsize=8.5)
    axes[1].set_ylabel("Mean Round-Trip Latency (ms)")
    axes[1].set_title("Policy Server RTT per Replan")
    axes[1].tick_params(axis="x", rotation=18)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    res, media = root / "results", root / "media"
    print("rl_curve:", plot_rl_curve(res / "rl_training_curve.json", media / "fig_rl_curve.png"))
    print("qc_ablation:", plot_data_qc_and_ablation(res / "data_qc_report.json", res / "sft_comparison.json", media / "fig_data_qc_ablation.png"))
    print("chunking:", plot_chunking_ablation(res / "chunking_ablation.json", media / "fig_chunking_ablation.png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
