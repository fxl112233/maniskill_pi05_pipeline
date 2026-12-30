#!/usr/bin/env python3
"""Async Policy Server benchmark: Latency/Precision Pareto, Chunking Ablation, Fault-Injection Stress Test.

Connects to a running 05_policy_server.py via binary MsgPack WebSocket (true client-server decoupling!)
and drives ManiSkill3 PutOnPlateInScene25Main-v3 with standardized AsyncActionChunker & FaultInjector.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from embodied_pipeline.async_chunker import AsyncActionChunker
from embodied_pipeline.fault_injection import DEFAULT_FAULT_SUITE, FaultConfig, FaultInjector
from embodied_pipeline.protocol import decode_infer_response, encode_infer_request


def _to_np(x: Any) -> np.ndarray:
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


async def run_ws_rollouts(
    ws_url: str,
    env_id: str,
    obj_set: str,
    num_episodes: int,
    max_steps: int,
    replan_horizon: int,
    temporal_ensemble: bool,
    fault_cfg: FaultConfig,
    num_steps_override: int | None = None,
    seed_base: int = 0,
    record_video_path: Path | None = None,
) -> dict[str, Any]:
    from rlinf.envs.sim.maniskill import import_all_tasks
    from rlinf.envs.sim.maniskill.utils import allow_pci_render_backend

    import_all_tasks()
    allow_pci_render_backend()

    env = gym.make(
        env_id,
        num_envs=1,
        obs_mode="rgb+segmentation",
        control_mode="arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos",
        sim_backend="gpu",
        sim_config={"sim_freq": 500, "control_freq": 5},
        max_episode_steps=max_steps,
        sensor_configs={"shader_pack": "default"},
        render_mode="all",
        obj_set=obj_set,
    )
    successes: list[bool] = []
    infer_ms_all: list[float] = []
    rtt_ms_all: list[float] = []
    underruns = 0
    dropped = 0
    frames: list[np.ndarray] = []

    try:
        async with websockets.connect(ws_url, max_size=32 * 1024 * 1024) as ws:
            for ep_idx in range(num_episodes):
                obs, _ = env.reset(seed=seed_base + ep_idx)
                raw_inst = env.unwrapped.get_language_instruction()
                prompt = str(raw_inst[0] if isinstance(raw_inst, (list, tuple)) else raw_inst)
                chunker = AsyncActionChunker(
                    action_dim=7,
                    replan_horizon=replan_horizon,
                    temporal_ensemble=temporal_ensemble,
                    ensemble_coeff=0.45,
                )
                inj = FaultInjector(FaultConfig(**{**fault_cfg.__dict__, "seed": seed_base + ep_idx}))
                ep_succ = False

                for t in range(max_steps):
                    rgb_raw = _to_np(obs["sensor_data"]["3rd_view_camera"]["rgb"][0]).astype(np.uint8)
                    state_raw = _to_np(env.unwrapped.agent.robot.get_qpos()[0]).astype(np.float32)
                    rgb_in = inj.corrupt_rgb(rgb_raw)

                    if record_video_path is not None and ep_idx == 0:
                        # Side-by-side raw vs corrupted if fault != clean
                        if fault_cfg.name != "clean":
                            frames.append(np.concatenate([rgb_raw, rgb_in], axis=1))
                        else:
                            frames.append(rgb_raw)

                    if chunker.needs_replan(t):
                        t0 = time.perf_counter()
                        req = encode_infer_request(
                            rgb_in,
                            state_raw,
                            prompt,
                            request_id=f"{ep_idx}-{t}-{uuid.uuid4().hex[:6]}",
                            num_steps=num_steps_override,
                            seed=seed_base + ep_idx,
                            client_ts_ms=t0 * 1000.0,
                        )
                        await ws.send(req)
                        raw_res = await ws.recv()
                        rtt_ms = (time.perf_counter() - t0) * 1000.0
                        res = decode_infer_response(raw_res)
                        if res["error"]:
                            raise RuntimeError(f"Policy Server error: {res['error']}")
                        infer_ms_all.append(res["infer_ms"])
                        rtt_ms_all.append(rtt_ms)
                        chunker.push_chunk(t, res["actions"], inference_latency_ms=res["infer_ms"])

                    act, meta = chunker.get_action(t)
                    if meta["underrun"]:
                        underruns += 1
                    act_exec = inj.corrupt_action(act)
                    obs, reward, term, trunc, info = env.step(
                        torch.from_numpy(act_exec[None, :]).to(env.unwrapped.device, dtype=torch.float32)
                    )
                    if "success" in info and bool(_to_np(info["success"])[0]):
                        ep_succ = True
                    if bool(_to_np(term)[0]) or bool(_to_np(trunc)[0]):
                        break

                successes.append(ep_succ)
                dropped += inj.dropped_frames
    finally:
        env.close()

    if record_video_path is not None and frames:
        record_video_path.parent.mkdir(parents=True, exist_ok=True)
        w = imageio.get_writer(
            str(record_video_path), fps=5, codec="libx264", pixelformat="yuv420p", macro_block_size=1
        )
        for fr in frames:
            w.append_data(fr)
        w.close()

    inf_a = np.asarray(infer_ms_all, dtype=np.float64)
    rtt_a = np.asarray(rtt_ms_all, dtype=np.float64)
    return {
        "fault_name": fault_cfg.name,
        "replan_horizon": replan_horizon,
        "temporal_ensemble": temporal_ensemble,
        "num_steps": num_steps_override,
        "num_episodes": num_episodes,
        "success_count": int(sum(successes)),
        "success_rate": float(np.mean(successes)) if successes else 0.0,
        "mean_infer_ms": round(float(inf_a.mean()), 2) if inf_a.size else 0.0,
        "p50_ms": round(float(np.percentile(inf_a, 50)), 2) if inf_a.size else 0.0,
        "p95_ms": round(float(np.percentile(inf_a, 95)), 2) if inf_a.size else 0.0,
        "p99_ms": round(float(np.percentile(inf_a, 99)), 2) if inf_a.size else 0.0,
        "mean_rtt_ms": round(float(rtt_a.mean()), 2) if rtt_a.size else 0.0,
        "underruns": underruns,
        "dropped_frames": dropped,
    }


def _fetch_metrics(http_base: str) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(f"{http_base}/metrics", timeout=5) as r:
            return json.loads(r.read())
    except Exception:
        return {}


async def main_async(args) -> int:
    ws_url = f"ws://{args.host}:{args.port}/ws/infer"
    http_base = f"http://{args.host}:{args.port}"
    res_dir = Path(args.out_dir)
    media_dir = Path(args.media_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    media_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "pareto":
        steps_list = [int(s) for s in args.steps_list.split(",") if s.strip()]
        runs = []
        for k in steps_list:
            rec = await run_ws_rollouts(
                ws_url, args.env_id, args.obj_set,
                num_episodes=args.num_episodes, max_steps=args.max_steps,
                replan_horizon=5, temporal_ensemble=False,
                fault_cfg=FaultConfig(name="clean"),
                num_steps_override=k,
            )
            m = _fetch_metrics(http_base)
            rec["config_name"] = f"{args.tag}_steps{k}"
            rec["peak_vram_gb"] = float(m.get("peak_vram_gb", 0.0))
            runs.append(rec)
            print(f"  [pareto] {rec['config_name']}: P50={rec['p50_ms']}ms P95={rec['p95_ms']}ms P99={rec['p99_ms']}ms SR={100*rec['success_rate']:.1f}%")
        out_p = res_dir / "latency_pareto.json"
        existing = json.loads(out_p.read_text(encoding="utf-8")) if out_p.is_file() else {"runs": []}
        names = {r["config_name"] for r in runs}
        existing["runs"] = [r for r in existing["runs"] if r["config_name"] not in names] + runs
        out_p.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    elif args.mode == "faults":
        runs = []
        for fc in DEFAULT_FAULT_SUITE:
            vpath = media_dir / f"fault_{fc.name}.mp4" if fc.name in ("clean", "combined_harsh", "occlusion_20pct") else None
            rec = await run_ws_rollouts(
                ws_url, args.env_id, args.obj_set,
                num_episodes=args.num_episodes, max_steps=args.max_steps,
                replan_horizon=5, temporal_ensemble=False,
                fault_cfg=fc, record_video_path=vpath,
            )
            runs.append(rec)
            print(f"  [fault] {fc.name}: SR={100*rec['success_rate']:.1f}% ({rec['success_count']}/{rec['num_episodes']}) infer={rec['mean_infer_ms']}ms")
        (res_dir / "fault_stress.json").write_text(
            json.dumps({"server_tag": args.tag, "runs": runs, "server_metrics": _fetch_metrics(http_base)}, indent=2),
            encoding="utf-8",
        )

    elif args.mode == "chunking":
        configs = [
            ("open_loop_h5", 5, False, FaultConfig(name="clean")),
            ("open_loop_h2", 2, False, FaultConfig(name="clean")),
            ("temporal_ens_h2", 2, True, FaultConfig(name="clean")),
            ("open_loop_h5_delay1", 5, False, FaultConfig(name="obs_delay_1", obs_delay_steps=1)),
            ("temporal_ens_h2_delay1", 2, True, FaultConfig(name="obs_delay_1", obs_delay_steps=1)),
        ]
        runs = []
        for cname, h, te, fc in configs:
            rec = await run_ws_rollouts(
                ws_url, args.env_id, args.obj_set,
                num_episodes=args.num_episodes, max_steps=args.max_steps,
                replan_horizon=h, temporal_ensemble=te, fault_cfg=fc,
            )
            rec["config_name"] = cname
            runs.append(rec)
            print(f"  [chunk] {cname}: SR={100*rec['success_rate']:.1f}% rtt={rec['mean_rtt_ms']}ms underruns={rec['underruns']}")
        (res_dir / "chunking_ablation.json").write_text(json.dumps({"runs": runs}, indent=2), encoding="utf-8")

    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["pareto", "faults", "chunking"])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--tag", default="bf16")
    ap.add_argument("--env-id", default="PutOnPlateInScene25Main-v3")
    ap.add_argument("--obj-set", default="train")
    ap.add_argument("--num-episodes", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=80)
    ap.add_argument("--steps-list", default="10,5,4,2,1")
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "results"))
    ap.add_argument("--media-dir", default=str(Path(__file__).resolve().parent.parent / "media"))
    args = ap.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
