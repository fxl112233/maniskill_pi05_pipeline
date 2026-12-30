#!/usr/bin/env python3
"""Deterministic regression replay verifier for saved ManiSkill3 episode bundles."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from embodied_pipeline.trajectory_store import compare_replay_arrays, load_episode_bundle


def _to_np(x: Any) -> np.ndarray:
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--replay-dir",
        default=str(Path(__file__).resolve().parent.parent / "results" / "replay_bundles"),
    )
    ap.add_argument(
        "--out-json",
        default=str(Path(__file__).resolve().parent.parent / "results" / "replay_verification.json"),
    )
    ap.add_argument("--max-bundles", type=int, default=6)
    ap.add_argument("--state-tol", type=float, default=5e-3)
    ap.add_argument("--reward-tol", type=float, default=2e-2)
    args = ap.parse_args()

    from rlinf.envs.sim.maniskill import import_all_tasks
    from rlinf.envs.sim.maniskill.utils import allow_pci_render_backend

    import_all_tasks()
    allow_pci_render_backend()

    bundles = sorted(Path(args.replay_dir).glob("*.json"))[: args.max_bundles]
    if not bundles:
        print(f"No replay bundles found in {args.replay_dir}", file=sys.stderr)
        return 1

    results = []
    for bp in bundles:
        meta, arrs = load_episode_bundle(bp)
        m_extra = meta.get("meta", {})
        num_envs = int(m_extra.get("num_envs", 1))
        env_idx = int(m_extra.get("env_index", 0))
        obj_set = m_extra.get("obj_set", "train")
        env = gym.make(
            meta["task_id"],
            num_envs=num_envs,
            obs_mode="rgb+segmentation",
            control_mode="arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos",
            sim_backend="gpu",
            sim_config={"sim_freq": 500, "control_freq": 5},
            max_episode_steps=80,
            sensor_configs={"shader_pack": "default"},
            render_mode="all",
            obj_set=obj_set,
        )
        try:
            env.reset(seed=int(meta["seed"]))
            device = env.unwrapped.device
            rec_actions = arrs["actions"]
            rep_states = []
            rep_rewards = []
            rep_succ = False
            for t in range(len(rec_actions)):
                qpos = _to_np(env.unwrapped.agent.robot.get_qpos()[env_idx]).astype(np.float32)
                rep_states.append(qpos)
                act_batch = torch.zeros((num_envs, rec_actions.shape[-1]), dtype=torch.float32, device=device)
                act_batch[env_idx] = torch.from_numpy(rec_actions[t]).to(device=device, dtype=torch.float32)
                _, rew, term, trunc, info = env.step(act_batch)
                rep_rewards.append(float(_to_np(rew)[env_idx]))
                if "success" in info and bool(_to_np(info["success"])[env_idx]):
                    rep_succ = True
                if bool(_to_np(term)[env_idx]) or bool(_to_np(trunc)[env_idx]):
                    break
        finally:
            env.close()

        cmp = compare_replay_arrays(
            arrs,
            np.stack(rep_states, axis=0) if rep_states else np.zeros((0, 1), np.float32),
            np.asarray(rep_rewards, dtype=np.float32),
            rep_succ,
            bool(meta["success"]),
            state_tol=args.state_tol,
            reward_tol=args.reward_tol,
        )
        cmp["episode_id"] = meta["episode_id"]
        cmp["task_id"] = meta["task_id"]
        results.append(cmp)
        print(f"  [replay] {meta['episode_id']}: passed={cmp['passed']} max_s_err={cmp['max_state_abs_err']:.5f} max_r_err={cmp['max_reward_abs_err']:.5f}")

    summary = {
        "total_bundles": len(results),
        "passed_bundles": sum(1 for r in results if r["passed"]),
        "all_passed": all(r["passed"] for r in results),
        "bundles": results,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
