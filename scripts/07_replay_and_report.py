#!/usr/bin/env python3
"""Generate publication-quality plots and a standalone HTML audit report from results/*.json."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from embodied_pipeline.plotting import (
    plot_eval_comparison,
    plot_failure_breakdown,
    plot_fault_robustness,
    plot_latency_pareto,
    plot_sft_efficiency,
)


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    res = root / "results"
    media = root / "media"
    media.mkdir(parents=True, exist_ok=True)

    generated_figs: list[tuple[str, str]] = []
    sections: list[str] = []

    eval_data = _load(res / "eval_comparison.json")
    if eval_data and "models" in eval_data:
        fig = media / "fig_eval_id_ood.png"
        plot_eval_comparison(eval_data["models"], fig)
        generated_figs.append(("ID vs OOD Success Rate", fig.name))
        breakdowns = {
            m: {}
            for m in eval_data["models"].keys()
        }
        for m, splits in eval_data["models"].items():
            agg: dict[str, int] = {}
            for sp_res in splits.values():
                for k, v in sp_res.get("outcome_counts", {}).items():
                    agg[k] = agg.get(k, 0) + int(v)
            breakdowns[m] = agg
        if any(breakdowns.values()):
            fig2 = media / "fig_failure_breakdown.png"
            plot_failure_breakdown(breakdowns, fig2)
            generated_figs.append(("Failure Taxonomy Breakdown", fig2.name))

        rows = []
        for m, splits in eval_data["models"].items():
            for sp, info in splits.items():
                rows.append(
                    f"<tr><td>{html.escape(m)}</td><td>{html.escape(sp)}</td>"
                    f"<td>{100*info.get('success_rate',0):.1f}%</td>"
                    f"<td>{info.get('num_episodes',0)}</td></tr>"
                )
        sections.append(
            "<h2>1. ID &amp; OOD Evaluation Matrix</h2>"
            "<table><tr><th>Checkpoint</th><th>Split</th><th>Success Rate</th><th>Episodes</th></tr>"
            + "".join(rows)
            + "</table>"
        )

    sft_data = _load(res / "sft_comparison.json")
    if sft_data and sft_data.get("runs"):
        fig = media / "fig_sft_efficiency.png"
        plot_sft_efficiency(sft_data["runs"], fig)
        generated_figs.append(("SFT Strategy Efficiency (48GB 4090)", fig.name))
        rows = "".join(
            f"<tr><td>{html.escape(r['strategy'])}</td>"
            f"<td>{r.get('trainable_params_m', 0):.2f}M ({r.get('trainable_pct',0):.2f}%)</td>"
            f"<td>{r['peak_vram_gb']:.2f} GB</td>"
            f"<td>{r['samples_per_sec']:.2f}</td>"
            f"<td>{r.get('final_loss', 0):.4f}</td>"
            f"<td>{100*r.get('eval_success_rate',0):.1f}%</td></tr>"
            for r in sft_data["runs"]
        )
        sections.append(
            "<h2>2. Pi0.5 SFT Strategy Comparison</h2>"
            "<table><tr><th>Strategy</th><th>Trainable Params</th><th>Peak VRAM</th>"
            "<th>Samples/s</th><th>Final Loss</th><th>Eval SR</th></tr>"
            + rows
            + "</table>"
        )

    pareto_data = _load(res / "latency_pareto.json")
    if pareto_data and pareto_data.get("runs"):
        fig = media / "fig_latency_pareto.png"
        plot_latency_pareto(pareto_data["runs"], fig)
        generated_figs.append(("Latency vs Success Pareto", fig.name))
        rows = "".join(
            f"<tr><td>{html.escape(r['config_name'])}</td>"
            f"<td>{r['p50_ms']:.1f}</td><td>{r['p95_ms']:.1f}</td><td>{r['p99_ms']:.1f}</td>"
            f"<td>{r['peak_vram_gb']:.2f} GB</td><td>{100*r['success_rate']:.1f}%</td></tr>"
            for r in pareto_data["runs"]
        )
        sections.append(
            "<h2>3. Async Policy Server Inference Profiling</h2>"
            "<table><tr><th>Config</th><th>P50 (ms)</th><th>P95 (ms)</th><th>P99 (ms)</th>"
            "<th>Peak VRAM</th><th>Closed-Loop SR</th></tr>"
            + rows
            + "</table>"
        )

    fault_data = _load(res / "fault_stress.json")
    if fault_data and fault_data.get("runs"):
        fig = media / "fig_fault_robustness.png"
        plot_fault_robustness(fault_data["runs"], fig)
        generated_figs.append(("Hardware Fault Robustness", fig.name))
        rows = "".join(
            f"<tr><td>{html.escape(r['fault_name'])}</td>"
            f"<td>{100*r['success_rate']:.1f}%</td>"
            f"<td>{r.get('num_episodes',0)}</td>"
            f"<td>{r.get('mean_infer_ms',0):.1f} ms</td></tr>"
            for r in fault_data["runs"]
        )
        sections.append(
            "<h2>4. Hardware Fault-Injection Stress Test</h2>"
            "<table><tr><th>Fault Scenario</th><th>Success Rate</th><th>Episodes</th><th>Mean Latency</th></tr>"
            + rows
            + "</table>"
        )

    replay_data = _load(res / "replay_verification.json")
    if replay_data:
        sections.append(
            "<h2>5. Deterministic Regression Replay Audit</h2>"
            f"<pre>{html.escape(json.dumps(replay_data, indent=2))}</pre>"
        )

    fig_html = "".join(
        f"<figure><img src='../media/{fn}' style='max-width:100%;border:1px solid #e5e7eb;border-radius:8px;'/>"
        f"<figcaption>{html.escape(cap)}</figcaption></figure>"
        for cap, fn in generated_figs
    )
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>ManiSkill3 x Pi0.5 Pipeline Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 1080px; margin: 2rem auto; padding: 0 1.2rem; color: #111827; line-height: 1.5; }}
  h1 {{ border-bottom: 2px solid #2563EB; padding-bottom: .4rem; }}
  h2 {{ margin-top: 2rem; color: #1E3A8A; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; font-size: .92rem; }}
  th, td {{ border: 1px solid #e5e7eb; padding: .45rem .7rem; text-align: left; }}
  th {{ background: #f3f4f6; }}
  figure {{ margin: 1.5rem 0; }}
  figcaption {{ font-size: .88rem; color: #4b5563; margin-top: .3rem; }}
  pre {{ background: #f9fafb; padding: .9rem; border-radius: 6px; overflow-x: auto; font-size: .84rem; }}
</style>
</head>
<body>
<h1>ManiSkill3 × π<sub>0.5</sub> Embodied Pipeline Audit Report</h1>
<p>Generated strictly from verified JSON run artifacts in <code>results/</code>.</p>
{''.join(sections)}
<h2>Figures</h2>
{fig_html}
</body>
</html>
"""
    out_html = res / "report.html"
    out_html.write_text(html_doc, encoding="utf-8")
    print(f"Wrote {out_html} with {len(generated_figs)} figures.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
