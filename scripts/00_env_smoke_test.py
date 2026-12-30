#!/usr/bin/env python3
"""GPU, Vulkan/EGL headless rendering, and ManiSkill3 smoke test."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image


def extract_rgb(obs) -> np.ndarray:
    """Extract first-env uint8 (H, W, 3) RGB frame from ManiSkill3 obs dict."""
    if isinstance(obs, dict) and "sensor_data" in obs:
        sd = obs["sensor_data"]
        cam = sd["3rd_view_camera"] if "3rd_view_camera" in sd else next(iter(sd.values()))
        rgb = cam["rgb"]
    elif isinstance(obs, dict) and "rgb" in obs:
        rgb = obs["rgb"]
    else:
        raise KeyError(f"Unsupported obs keys: {list(obs.keys()) if isinstance(obs, dict) else type(obs)}")
    if isinstance(rgb, torch.Tensor):
        rgb = rgb.detach().cpu().numpy()
    if rgb.ndim == 4:
        rgb = rgb[0]
    if rgb.shape[-1] == 4:
        rgb = rgb[..., :3]
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb * 255.0 if rgb.max() <= 1.0 else rgb, 0, 255).astype(np.uint8)
    return rgb


def main() -> int:
    out_root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    media_dir = out_root / "media"
    results_dir = out_root / "results"
    media_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_vram_total_gb": (
            round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            if torch.cuda.is_available()
            else 0.0
        ),
        "bf16_supported": bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
    }

    # Register RLinf ManiSkill custom tasks (PutOnPlateInScene25*)
    from rlinf.envs.sim.maniskill import import_all_tasks
    from rlinf.envs.sim.maniskill.utils import allow_pci_render_backend

    import_all_tasks()
    allow_pci_render_backend()

    env_id = "PutOnPlateInScene25Main-v3"
    t0 = time.perf_counter()
    env = gym.make(
        env_id,
        num_envs=8,
        obs_mode="rgb+segmentation",
        control_mode="arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos",
        sim_backend="gpu",
        sim_config={"sim_freq": 500, "control_freq": 5},
        max_episode_steps=40,
        sensor_configs={"shader_pack": "default"},
        render_mode="all",
        obj_set="train",
    )
    obs, info = env.reset(seed=0)
    init_s = time.perf_counter() - t0
    report["env_id"] = env_id
    report["env_init_s"] = round(init_s, 3)

    # Probe instruction helper if available
    try:
        lang = env.unwrapped.get_language_instruction()
        report["sample_instruction"] = str(lang[0] if isinstance(lang, (list, tuple)) else lang)
    except Exception as exc:
        report["sample_instruction_err"] = str(exc)

    frames = [extract_rgb(obs)]
    t_step = time.perf_counter()
    num_steps = 25
    rng = np.random.default_rng(0)
    for _ in range(num_steps):
        act = torch.from_numpy(
            rng.uniform(-0.15, 0.15, size=(8, 7)).astype(np.float32)
        ).to(env.unwrapped.device)
        act[:, -1] = 1.0
        obs, reward, term, trunc, info = env.step(act)
        frames.append(extract_rgb(obs))
    step_s = time.perf_counter() - t_step

    env.close()

    arr = np.stack(frames, axis=0)
    mean_px = float(arr.mean())
    std_px = float(arr.std())
    assert std_px > 5.0, f"Rendered frames look blank/uniform! std={std_px:.2f}"

    mp4_path = media_dir / "smoke_put_on_plate.mp4"
    writer = imageio.get_writer(
        str(mp4_path), fps=5, codec="libx264", pixelformat="yuv420p", macro_block_size=1
    )
    for fr in frames:
        writer.append_data(fr)
    writer.close()

    png_path = media_dir / "smoke_keyframe.png"
    Image.fromarray(frames[0]).save(png_path)

    report.update(
        {
            "num_envs": 8,
            "steps": num_steps,
            "step_wall_s": round(step_s, 3),
            "env_steps_per_sec": round((8 * num_steps) / max(step_s, 1e-6), 2),
            "frame_shape": list(frames[0].shape),
            "pixel_mean": round(mean_px, 2),
            "pixel_std": round(std_px, 2),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3)
            if torch.cuda.is_available()
            else 0.0,
            "mp4_path": str(mp4_path),
            "mp4_bytes": mp4_path.stat().st_size,
            "keyframe_path": str(png_path),
            "status": "PASS",
        }
    )

    out_json = results_dir / "env_smoke_test.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
