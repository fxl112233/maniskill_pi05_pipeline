#!/usr/bin/env python3
"""Collect ManiSkill3 rollouts, run automated QC + SHA-256 dedup, and export LeRobotDataset v2.1.

Supports building paired datasets for Data-Centric ablations:
  - e.g. `raw_unfiltered` vs `diverse_qc_filtered`
  - or `low_div_static` (narrow seed/scene set) vs `high_div_multi` (varied scenes/objects)
All rejections and metrics are computed directly from real simulator rollouts.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from embodied_pipeline.data_qc import EpisodeRecord, QCConfig, filter_episodes
from embodied_pipeline.lerobot_export import export_lerobot_v21, validate_lerobot_dataset


def _to_np(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def collect_episodes_with_policy(
    model,
    env_id: str,
    obj_set: str,
    num_envs: int,
    num_rounds: int,
    max_episode_steps: int,
    action_chunk: int,
    seed_base: int,
    sim_freq: int = 500,
    control_freq: int = 5,
) -> list[EpisodeRecord]:
    from rlinf.envs.sim.maniskill import import_all_tasks
    from rlinf.envs.sim.maniskill.utils import allow_pci_render_backend

    import_all_tasks()
    allow_pci_render_backend()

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
    records: list[EpisodeRecord] = []
    try:
        device = env.unwrapped.device
        for rd in range(num_rounds):
            seed = seed_base + rd * 100
            obs, info = env.reset(seed=seed)
            raw_inst = env.unwrapped.get_language_instruction()
            instructions = (
                list(raw_inst)
                if isinstance(raw_inst, (list, tuple))
                else [str(raw_inst)] * num_envs
            )

            imgs_buf: list[list[np.ndarray]] = [[] for _ in range(num_envs)]
            st_buf: list[list[np.ndarray]] = [[] for _ in range(num_envs)]
            act_buf: list[list[np.ndarray]] = [[] for _ in range(num_envs)]
            rew_buf: list[list[float]] = [[] for _ in range(num_envs)]
            done = np.zeros(num_envs, dtype=bool)
            success = np.zeros(num_envs, dtype=bool)

            step_idx = 0
            while step_idx < max_episode_steps and not np.all(done):
                rgb_t = obs["sensor_data"]["3rd_view_camera"]["rgb"].to(torch.uint8)
                qpos_t = env.unwrapped.agent.robot.get_qpos().to(
                    rgb_t.device, dtype=torch.float32
                )
                with torch.inference_mode():
                    chunk_t, _ = model.predict_action_batch(
                        env_obs={
                            "main_images": rgb_t,
                            "states": qpos_t,
                            "task_descriptions": instructions,
                        },
                        mode="eval",
                    )
                chunk_np = _to_np(chunk_t).astype(np.float32)
                n_exec = min(action_chunk, chunk_np.shape[1], max_episode_steps - step_idx)

                for k in range(n_exec):
                    rgb_cur = _to_np(obs["sensor_data"]["3rd_view_camera"]["rgb"]).astype(np.uint8)
                    qpos_cur = _to_np(env.unwrapped.agent.robot.get_qpos()).astype(np.float32)
                    act_k = chunk_np[:, k, :]
                    obs, rew, term, trunc, info = env.step(
                        torch.from_numpy(act_k).to(device=device, dtype=torch.float32)
                    )
                    rew_np = _to_np(rew).astype(np.float32)
                    term_np = _to_np(term).astype(bool)
                    trunc_np = _to_np(trunc).astype(bool)
                    succ_np = (
                        _to_np(info["success"]).astype(bool)
                        if "success" in info
                        else np.zeros(num_envs, dtype=bool)
                    )

                    for i in range(num_envs):
                        if not done[i]:
                            imgs_buf[i].append(rgb_cur[i])
                            st_buf[i].append(qpos_cur[i])
                            act_buf[i].append(act_k[i])
                            rew_buf[i].append(float(rew_np[i]))
                            if succ_np[i]:
                                success[i] = True
                            if term_np[i] or trunc_np[i]:
                                done[i] = True
                    step_idx += 1
                    if np.all(done):
                        break

            for i in range(num_envs):
                if not act_buf[i]:
                    continue
                records.append(
                    EpisodeRecord(
                        episode_id=f"{env_id}_s{seed}_e{i}",
                        task_prompt=instructions[i],
                        images=np.stack(imgs_buf[i], axis=0),
                        states=np.stack(st_buf[i], axis=0),
                        actions=np.stack(act_buf[i], axis=0),
                        success=bool(success[i]),
                        rewards=np.asarray(rew_buf[i], dtype=np.float32),
                        metadata={"env_id": env_id, "obj_set": obj_set, "seed": seed, "env_idx": i},
                    )
                )
            print(
                f"  Collected round {rd + 1}/{num_rounds} (seed={seed}): "
                f"batch_succ={int(success.sum())}/{num_envs}, total_raw={len(records)}"
            )
    finally:
        env.close()
    return records


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--dataset-name", default="put_on_plate_qc")
    ap.add_argument("--out-root", default=str(Path(__file__).resolve().parent.parent / "data"))
    ap.add_argument("--report-out", default=str(Path(__file__).resolve().parent.parent / "results" / "data_qc_report.json"))
    ap.add_argument("--env-id", default="PutOnPlateInScene25Main-v3")
    ap.add_argument("--obj-set", default="train")
    ap.add_argument("--num-envs", type=int, default=32)
    ap.add_argument("--num-rounds", type=int, default=6)
    ap.add_argument("--max-episode-steps", type=int, default=80)
    ap.add_argument("--action-chunk", type=int, default=5)
    ap.add_argument("--num-steps", type=int, default=4)
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--no-qc-filter", action="store_true", help="Also allow raw/unfiltered export for ablation")
    ap.add_argument("--also-export-raw", action="store_true", help="Export paired unfiltered dataset from the exact same rollouts for ablation")
    ap.add_argument("--write-videos", action="store_true")
    ap.add_argument("--save-npz-cache", action="store_true")
    args = ap.parse_args()

    from importlib import import_module

    eval_mod = import_module("02_eval_suite")
    print(f"Loading teacher policy from {args.model_path}...")
    model = eval_mod.load_pi05_eval_model(
        model_path=args.model_path,
        precision="bf16",
        num_steps=args.num_steps,
        action_chunk=args.action_chunk,
    )

    t0 = time.perf_counter()
    raw_eps = collect_episodes_with_policy(
        model=model,
        env_id=args.env_id,
        obj_set=args.obj_set,
        num_envs=args.num_envs,
        num_rounds=args.num_rounds,
        max_episode_steps=args.max_episode_steps,
        action_chunk=args.action_chunk,
        seed_base=args.seed_base,
    )
    collect_s = time.perf_counter() - t0

    qc_cfg = QCConfig(
        require_success=not args.no_qc_filter,
        min_length=5,
        max_length=args.max_episode_steps,
        max_action_abs=5.0,
        max_action_jerk=2.5,
        max_consecutive_frozen_frames=12,
        min_sharpness_var=1.0,
        max_stuck_action_ratio=0.70,
        deduplicate=not args.no_qc_filter,
    )
    kept_eps, qc_report = filter_episodes(raw_eps, qc_cfg)
    print(
        f"QC complete: raw={qc_report['total_episodes']}, kept={qc_report['accepted_episodes']}, "
        f"reasons={qc_report['rejection_reason_counts']}"
    )

    out_dir = Path(args.out_root) / args.dataset_name
    if not kept_eps:
        raise RuntimeError("Zero episodes passed QC! Adjust teacher/env/QC thresholds.")

    manifest = export_lerobot_v21(
        kept_eps,
        output_dir=out_dir,
        fps=5,
        robot_type="widowx_bridge",
        camera_key="observation.images.top",
        write_videos=args.write_videos,
    )
    val = validate_lerobot_dataset(out_dir, require_videos=args.write_videos)
    print(f"LeRobot validation: {val}")
    assert val["valid"], f"LeRobot validation failed: {val['errors']}"

    if args.save_npz_cache:
        cache_dir = out_dir / "npz_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        for idx, ep in enumerate(kept_eps):
            np.savez_compressed(
                cache_dir / f"ep_{idx:05d}.npz",
                images=ep.images,
                states=ep.states,
                actions=ep.actions,
                rewards=ep.rewards if ep.rewards is not None else np.zeros(ep.length, np.float32),
                prompt=np.array(ep.task_prompt),
                success=np.array(ep.success),
            )

    if args.also_export_raw:
        raw_dir = Path(args.out_root) / f"{args.dataset_name}_raw_unfiltered"
        export_lerobot_v21(
            raw_eps,
            output_dir=raw_dir,
            fps=5,
            robot_type="widowx_bridge",
            camera_key="observation.images.top",
            write_videos=False,
        )
        raw_cache = raw_dir / "npz_cache"
        raw_cache.mkdir(parents=True, exist_ok=True)
        for idx, ep in enumerate(raw_eps):
            np.savez_compressed(
                raw_cache / f"ep_{idx:05d}.npz",
                images=ep.images,
                states=ep.states,
                actions=ep.actions,
                rewards=ep.rewards if ep.rewards is not None else np.zeros(ep.length, np.float32),
                prompt=np.array(ep.task_prompt),
                success=np.array(ep.success),
            )
        print(f"Exported paired unfiltered dataset ({len(raw_eps)} eps) to {raw_dir}")

    summary = {
        "dataset_name": args.dataset_name,
        "dataset_dir": str(out_dir),
        "teacher_model": args.model_path,
        "env_id": args.env_id,
        "obj_set": args.obj_set,
        "collect_wall_s": round(collect_s, 2),
        "raw_success_rate": float(np.mean([e.success for e in raw_eps])) if raw_eps else 0.0,
        "qc_summary": {k: v for k, v in qc_report.items() if k != "verdicts"},
        "manifest": manifest,
        "validation": val,
    }
    rp = Path(args.report_out)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved report to {rp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
