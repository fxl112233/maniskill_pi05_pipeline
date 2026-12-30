#!/usr/bin/env python3
"""Launch RLinf Online RL (PPO + Flow-Noise) on ManiSkill3 and parse TensorBoard metrics."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def parse_tensorboard_scalars(log_dir: Path, out_json: Path) -> dict:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea_files = sorted(log_dir.rglob("events.out.tfevents.*"))
    series: dict[str, list[dict]] = {}
    for ef in ea_files:
        ea = EventAccumulator(str(ef))
        ea.Reload()
        for tag in ea.Tags().get("scalars", []):
            pts = [{"step": int(e.step), "value": float(e.value), "wall_time": float(e.wall_time)} for e in ea.Scalars(tag)]
            if pts:
                series[tag] = pts

    out = {"log_dir": str(log_dir), "num_event_files": len(ea_files), "scalars": series}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rlinf-root", default="/home/fangxiaolin/embodied_intern_proj/RLinf")
    ap.add_argument("--config-path", default=str(Path(__file__).resolve().parent.parent / "configs"))
    ap.add_argument("--config-name", default="rl_maniskill_pi05_48gb")
    ap.add_argument("--log-path", default=str(Path(__file__).resolve().parent.parent / "results" / "rl_run"))
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--total-num-envs", type=int, default=64)
    ap.add_argument("--micro-batch-size", type=int, default=16)
    ap.add_argument("--global-batch-size", type=int, default=1024)
    ap.add_argument("--parse-only", action="store_true")
    args = ap.parse_args()

    log_dir = Path(args.log_path)
    out_json = Path(__file__).resolve().parent.parent / "results" / "rl_training_curve.json"

    if not args.parse_only:
        env = os.environ.copy()
        embodied_path = str(Path(args.rlinf_root) / "examples" / "embodiment")
        env["EMBODIED_PATH"] = embodied_path
        env["REPO_PATH"] = str(args.rlinf_root)
        env["PYTHONPATH"] = f"{args.rlinf_root}:{env.get('PYTHONPATH', '')}"
        env["ROBOT_PLATFORM"] = "BRIDGE"
        env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")
        env["MUJOCO_GL"] = "egl"
        env["PYOPENGL_PLATFORM"] = "egl"

        log_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(Path(embodied_path) / "train_embodied_agent.py"),
            "--config-path", str(Path(args.config_path)),
            "--config-name", args.config_name,
            f"runner.logger.log_path={log_dir}",
            f"actor.model.model_path={args.model_path}",
            f"runner.max_epochs={args.max_epochs}",
            f"env.train.total_num_envs={args.total_num_envs}",
            f"env.eval.total_num_envs={args.total_num_envs}",
            f"actor.micro_batch_size={args.micro_batch_size}",
            f"actor.global_batch_size={args.global_batch_size}",
        ]
        print("Launching RLinf PPO:", " ".join(cmd))
        rc = subprocess.call(cmd, env=env)
        if rc != 0:
            print(f"RLinf exited with code {rc}", file=sys.stderr)
            if list(log_dir.rglob("events.out.tfevents.*")):
                parse_tensorboard_scalars(log_dir, out_json)
            return rc

    parsed = parse_tensorboard_scalars(log_dir, out_json)
    print(f"Parsed {len(parsed['scalars'])} scalar tags into {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
