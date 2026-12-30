#!/usr/bin/env python3
"""Unified ID + OOD evaluation suite for Pi0.5 checkpoints on ManiSkill3.

Features:
- Fixed deterministic reset seeds for apples-to-apples comparisons across checkpoints
- Supports both model.safetensors and RLinf full_weights.pt checkpoints
- Automatic Bad-Case failure taxonomy (grasp_miss / drop_or_slip / wrong_target / stall / timeout)
- Saves real MP4 rollout tiles (success & failure samples) and compact replay bundles
- Never fabricates metrics; writes raw per-split and aggregate JSON artifacts.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
import yaml
from mani_skill.utils.visualization.misc import tile_images
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from embodied_pipeline.failure_analysis import classify_episode_outcome, summarize_outcomes
from embodied_pipeline.trajectory_store import save_episode_bundle


def load_pi05_eval_model(
    model_path: str,
    precision: str = "bf16",
    num_steps: int = 4,
    action_chunk: int = 5,
    action_horizon: int = 8,
    action_dim: int = 7,
    config_name: str = "pi05_maniskill",
    torch_compile: bool = False,
    device: str = "cuda:0",
    norm_stats_path: str | None = None,
):
    from rlinf.models.embodiment.openpi import get_model

    openpi_cfg: dict[str, Any] = {
        "task": "eval",
        "config_name": config_name,
        "num_images_in_input": 1,
        "action_horizon": int(action_horizon),
        "action_chunk": int(action_chunk),
        "action_env_dim": int(action_dim),
        "num_steps": int(num_steps),
        "model_action_dim": 32,
        "paligemma_variant": "gemma_2b",
        "action_expert_variant": "gemma_300m",
        "max_token_len": 200,
        "discrete_state_input": False,
        "torch_compile": bool(torch_compile),
        "sample_compile": bool(torch_compile),
    }
    if norm_stats_path:
        openpi_cfg["openpi_data"] = {"norm_stats_path": norm_stats_path}

    cfg = OmegaConf.create(
        {
            "model_path": str(model_path),
            "model_type": "openpi",
            "precision": precision,
            "pi05": True,
            "is_lora": False,
            "num_action_chunks": int(action_chunk),
            "action_dim": int(action_dim),
            "use_proprio": True,
            "num_steps": int(num_steps),
            "add_value_head": False,
            "openpi": openpi_cfg,
        }
    )
    model = get_model(cfg)
    model.to(device=device)
    model.eval()
    return model


def _to_numpy(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def eval_split(
    model,
    split: dict[str, Any],
    num_envs: int,
    max_episode_steps: int,
    action_chunk: int,
    sim_freq: int,
    control_freq: int,
    seed: int,
    save_video_path: Path | None = None,
    save_replay_dir: Path | None = None,
    model_label: str = "model",
) -> dict[str, Any]:
    from rlinf.envs.sim.maniskill import import_all_tasks
    from rlinf.envs.sim.maniskill.utils import allow_pci_render_backend

    import_all_tasks()
    allow_pci_render_backend()

    env_id = split["env_id"]
    obj_set = split.get("obj_set", "train")
    env = gym.make(
        env_id,
        num_envs=num_envs,
        obs_mode="rgb+segmentation",
        control_mode="arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos",
        sim_backend="gpu",
        sim_config={"sim_freq": sim_freq, "control_freq": control_freq},
        max_episode_steps=max_episode_steps,
        sensor_configs={"shader_pack": "default"},
        render_mode="all",
        obj_set=obj_set,
    )
    try:
        obs, info = env.reset(seed=seed)
        device = env.unwrapped.device
        raw_inst = env.unwrapped.get_language_instruction()
        instructions = list(raw_inst) if isinstance(raw_inst, (list, tuple)) else [str(raw_inst)] * num_envs

        success_once = np.zeros(num_envs, dtype=bool)
        done_mask = np.zeros(num_envs, dtype=bool)
        ep_infos: list[list[dict[str, Any]]] = [[] for _ in range(num_envs)]
        ep_actions: list[list[np.ndarray]] = [[] for _ in range(num_envs)]
        ep_rewards: list[list[float]] = [[] for _ in range(num_envs)]
        ep_states: list[list[np.ndarray]] = [[] for _ in range(num_envs)]
        video_frames: list[np.ndarray] = []
        infer_latencies_ms: list[float] = []
        record_n = min(4, num_envs)

        t0 = time.perf_counter()
        step_idx = 0
        while step_idx < max_episode_steps:
            rgb_t = obs["sensor_data"]["3rd_view_camera"]["rgb"].to(torch.uint8)
            qpos_t = env.unwrapped.agent.robot.get_qpos().to(rgb_t.device, dtype=torch.float32)

            if save_video_path is not None and step_idx == 0:
                imgs = _to_numpy(rgb_t[:record_n])
                video_frames.append(tile_images(list(imgs)))

            env_obs = {
                "main_images": rgb_t,
                "states": qpos_t,
                "task_descriptions": instructions,
            }
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ti = time.perf_counter()
            with torch.inference_mode():
                chunk_actions, _ = model.predict_action_batch(env_obs=env_obs, mode="eval")
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            infer_latencies_ms.append((time.perf_counter() - ti) * 1000.0)

            chunk_np = _to_numpy(chunk_actions).astype(np.float32)  # (B, K, D)
            n_exec = min(action_chunk, chunk_np.shape[1], max_episode_steps - step_idx)

            for k in range(n_exec):
                act_k = chunk_np[:, k, :]
                qpos_np = _to_numpy(env.unwrapped.agent.robot.get_qpos())
                obs, reward, terminated, truncated, info = env.step(
                    torch.from_numpy(act_k).to(device=device, dtype=torch.float32)
                )
                rew_np = _to_numpy(reward).astype(np.float32)
                term_np = _to_numpy(terminated).astype(bool)
                trunc_np = _to_numpy(truncated).astype(bool)
                succ_np = _to_numpy(info["success"]).astype(bool) if "success" in info else np.zeros(num_envs, dtype=bool)

                # Extract diagnostic flags safely
                diag_keys = ("is_src_obj_grasped", "src_on_target", "moved_wrong_obj", "is_obj_near_target")
                diag_np = {
                    dk: _to_numpy(info[dk]) for dk in diag_keys if dk in info
                }

                for i in range(num_envs):
                    if not done_mask[i]:
                        ep_actions[i].append(act_k[i])
                        ep_rewards[i].append(float(rew_np[i]))
                        ep_states[i].append(qpos_np[i])
                        d_i = {"reward": float(rew_np[i])}
                        for dk, dv in diag_np.items():
                            d_i[dk] = bool(dv[i]) if dv.ndim >= 1 else bool(dv)
                        ep_infos[i].append(d_i)
                    if succ_np[i]:
                        success_once[i] = True
                    if term_np[i] or trunc_np[i]:
                        done_mask[i] = True

                step_idx += 1
                if save_video_path is not None:
                    imgs = _to_numpy(obs["sensor_data"]["3rd_view_camera"]["rgb"][:record_n]).astype(np.uint8)
                    video_frames.append(tile_images(list(imgs)))

        wall_s = time.perf_counter() - t0
    finally:
        env.close()

    outcomes = [
        classify_episode_outcome(
            bool(success_once[i]),
            ep_infos[i],
            np.stack(ep_actions[i], axis=0) if ep_actions[i] else None,
            max_steps=max_episode_steps,
        )
        for i in range(num_envs)
    ]
    summary = summarize_outcomes(outcomes)

    if save_video_path is not None and video_frames:
        save_video_path.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(
            str(save_video_path), fps=control_freq, codec="libx264", pixelformat="yuv420p", macro_block_size=1
        )
        for fr in video_frames:
            writer.append_data(np.asarray(fr, dtype=np.uint8))
        writer.close()

    if save_replay_dir is not None:
        # Save up to 2 bundles (1 success + 1 failure if available) for deterministic regression replay
        picked = []
        succ_ids = [i for i in range(num_envs) if success_once[i]]
        fail_ids = [i for i in range(num_envs) if not success_once[i]]
        if succ_ids:
            picked.append(succ_ids[0])
        if fail_ids:
            picked.append(fail_ids[0])
        for i in picked:
            save_episode_bundle(
                save_replay_dir,
                episode_id=f"{model_label}_{split['name']}_env{i}",
                task_id=env_id,
                prompt=instructions[i],
                seed=seed,
                actions=np.stack(ep_actions[i], axis=0),
                rewards=np.asarray(ep_rewards[i], dtype=np.float32),
                states=np.stack(ep_states[i], axis=0),
                outcome=outcomes[i],
                success=bool(success_once[i]),
                meta={"obj_set": obj_set, "env_index": i, "num_envs": num_envs},
            )

    lat = np.asarray(infer_latencies_ms, dtype=np.float64)
    return {
        "split": split["name"],
        "category": split.get("category", ""),
        "env_id": env_id,
        "obj_set": obj_set,
        "num_episodes": int(num_envs),
        "success_count": int(summary["success_count"]),
        "success_rate": float(summary["success_rate"]),
        "outcome_counts": summary["counts"],
        "mean_chunk_infer_ms": round(float(lat.mean()), 2) if lat.size else 0.0,
        "p95_chunk_infer_ms": round(float(np.percentile(lat, 95)), 2) if lat.size else 0.0,
        "wall_s": round(wall_s, 2),
        "video_path": str(save_video_path) if save_video_path else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--suite-yaml", default=str(Path(__file__).resolve().parent.parent / "configs" / "eval_suite.yaml"))
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--compare-json", default="")
    ap.add_argument("--splits", default="", help="Comma-separated split names (empty=all)")
    ap.add_argument("--num-envs", type=int, default=0)
    ap.add_argument("--num-steps", type=int, default=0)
    ap.add_argument("--precision", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--save-videos", action="store_true")
    ap.add_argument("--save-replays", action="store_true")
    ap.add_argument("--media-dir", default=str(Path(__file__).resolve().parent.parent / "media"))
    ap.add_argument("--replay-dir", default=str(Path(__file__).resolve().parent.parent / "results" / "replay_bundles"))
    args = ap.parse_args()

    suite = yaml.safe_load(Path(args.suite_yaml).read_text(encoding="utf-8"))
    d = suite["defaults"]
    num_envs = args.num_envs or int(d["num_envs"])
    num_steps = args.num_steps or int(d["num_steps"])
    action_chunk = int(d["action_chunk"])
    max_ep = int(d["max_episode_steps"])
    sim_freq = int(d["sim_freq"])
    control_freq = int(d["control_freq"])
    seed = int(d["seed"])

    selected = set(s.strip() for s in args.splits.split(",") if s.strip())
    splits = [s for s in suite["splits"] if not selected or s["name"] in selected]

    print(f"[{args.label}] Loading Pi0.5 from {args.model_path} (precision={args.precision}, steps={num_steps})...")
    model = load_pi05_eval_model(
        model_path=args.model_path,
        precision=args.precision,
        num_steps=num_steps,
        action_chunk=action_chunk,
    )

    results: dict[str, Any] = {}
    for sp in splits:
        vpath = Path(args.media_dir) / f"eval_{args.label}_{sp['name']}.mp4" if args.save_videos else None
        rdir = Path(args.replay_dir) if args.save_replays else None
        r = eval_split(
            model=model,
            split=sp,
            num_envs=num_envs,
            max_episode_steps=max_ep,
            action_chunk=action_chunk,
            sim_freq=sim_freq,
            control_freq=control_freq,
            seed=seed,
            save_video_path=vpath,
            save_replay_dir=rdir,
            model_label=args.label,
        )
        results[sp["name"]] = r
        print(
            f"  [{args.label}] {sp['name']}: SR={100*r['success_rate']:.1f}% "
            f"({r['success_count']}/{r['num_episodes']}) outcomes={r['outcome_counts']} "
            f"infer_p95={r['p95_chunk_infer_ms']:.1f}ms wall={r['wall_s']:.1f}s"
        )

    ood_srs = [r["success_rate"] for r in results.values() if r["category"] != "ID"]
    payload = {
        "label": args.label,
        "model_path": args.model_path,
        "precision": args.precision,
        "num_steps": num_steps,
        "num_envs": num_envs,
        "seed": seed,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mean_ood_success_rate": float(np.mean(ood_srs)) if ood_srs else None,
        "splits": results,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.compare_json:
        cp = Path(args.compare_json)
        comp = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {"models": {}}
        comp["models"][args.label] = results
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps(comp, indent=2, ensure_ascii=False), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
