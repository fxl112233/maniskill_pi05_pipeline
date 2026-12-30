#!/usr/bin/env python3
"""Controlled Pi0.5 SFT strategy comparison on a single 48GB RTX 4090 GPU.

Compares three real training regimes on identical curated LeRobot/NPZ episodes:
  1. lora_r16           : custom LoRA injected into Q/K/V/O + MLP (exact merge on save!)
  2. action_expert_only : freeze vision tower & PaliGemma VLM, train Gemma-300M expert + projections
  3. full_ft            : all parameters trainable (bf16 + gradient checkpointing on 48GB card)

Also supports running a Data-Centric ablation (`--tag raw_vs_qc`) by passing two dataset dirs.
Logs real trainable params, peak VRAM (GB), samples/sec, loss curve, wall time, and saves a
standard RLinf-compatible model.safetensors checkpoint for downstream ID/OOD eval.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from omegaconf import OmegaConf
from safetensors.torch import save_file as save_safetensors

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from embodied_pipeline.lora import count_parameters, inject_lora, merge_and_unload_lora


def load_training_windows(
    dataset_dir: Path,
    action_horizon: int = 8,
    max_episodes: int = 0,
) -> list[dict[str, Any]]:
    """Load curated (image, state, prompt, action_chunk) samples from our npz_cache."""
    cache_dir = dataset_dir / "npz_cache"
    if not cache_dir.is_dir():
        raise FileNotFoundError(
            f"Missing {cache_dir}; run 01_collect_and_curate.py with --save-npz-cache"
        )
    files = sorted(cache_dir.glob("ep_*.npz"))
    if max_episodes > 0:
        files = files[:max_episodes]
    samples: list[dict[str, Any]] = []
    for f in files:
        d = np.load(f, allow_pickle=False)
        imgs = d["images"]
        states = d["states"].astype(np.float32)
        actions = d["actions"].astype(np.float32)
        prompt = str(d["prompt"].item()) if d["prompt"].ndim == 0 else str(d["prompt"][0])
        T = len(actions)
        for t in range(T):
            chunk = np.zeros((action_horizon, actions.shape[-1]), dtype=np.float32)
            valid = min(action_horizon, T - t)
            chunk[:valid] = actions[t : t + valid]
            if valid < action_horizon:
                chunk[valid:] = actions[-1]
            samples.append(
                {
                    "image": imgs[t],
                    "state": states[t],
                    "actions": chunk,
                    "prompt": prompt,
                }
            )
    return samples


def configure_strategy(model: torch.nn.Module, strategy: str, lora_rank: int = 16) -> dict[str, Any]:
    if strategy == "full_ft":
        for p in model.parameters():
            p.requires_grad = True
        info = {"mode": "full_ft"}
    elif strategy == "action_expert_only":
        for p in model.parameters():
            p.requires_grad = True
        if hasattr(model, "_vlm_modules"):
            for mod in model._vlm_modules(include_action_expert=False):
                for p in mod.parameters():
                    p.requires_grad = False
        else:
            raise RuntimeError("Expected model._vlm_modules helper on RLinf Pi0")
        info = {"mode": "action_expert_only"}
    elif strategy == "lora_r16":
        replaced = inject_lora(
            model,
            target_suffixes=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "gating_proj", "linear"),
            rank=lora_rank,
            alpha=float(lora_rank),
            dropout=0.0,
            name_filter="llm.layers.",
            freeze_base=True,
        )
        # Keep action input/output/time projections trainable as well
        for name, p in model.named_parameters():
            if any(k in name for k in ("action_in_proj", "action_out_proj", "action_time_mlp", "time_mlp")):
                p.requires_grad = True
        info = {"mode": "lora", "rank": lora_rank, "wrapped_layers": len(replaced)}
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    counts = count_parameters(model)
    info.update(counts)
    return info


def _resize_with_pad_uint8(img: np.ndarray, target_h: int = 224, target_w: int = 224) -> np.ndarray:
    """Aspect-ratio preserving resize with symmetric zero padding (matches OpenPI)."""
    from PIL import Image

    h, w = img.shape[:2]
    scale = min(target_w / float(w), target_h / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = np.asarray(Image.fromarray(img).resize((new_w, new_h), Image.BILINEAR), dtype=np.uint8)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    y0 = (target_h - new_h) // 2
    x0 = (target_w - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def build_batch(
    batch_items: list[dict[str, Any]],
    tokenizer,
    norm_stats: dict[str, Any],
    device: str,
    model_action_dim: int = 32,
    max_token_len: int = 200,
):
    from rlinf.models.embodiment.openpi.modules import model as _model

    imgs = []
    zeros_imgs = []
    img_masks_true = []
    img_masks_false = []
    states = []
    actions = []
    tok_list = []
    tok_masks = []

    a_q01 = np.asarray(norm_stats["norm_stats"]["actions"]["q01"], dtype=np.float32)
    a_q99 = np.asarray(norm_stats["norm_stats"]["actions"]["q99"], dtype=np.float32)
    a_span = np.maximum(a_q99 - a_q01, 1e-6)
    s_q01 = np.asarray(norm_stats["norm_stats"]["state"]["q01"], dtype=np.float32)
    s_q99 = np.asarray(norm_stats["norm_stats"]["state"]["q99"], dtype=np.float32)
    s_span = np.maximum(s_q99 - s_q01, 1e-6)

    for it in batch_items:
        padded = _resize_with_pad_uint8(it["image"], 224, 224)
        arr = padded.astype(np.float32) / 255.0 * 2.0 - 1.0
        imgs.append(arr.transpose(2, 0, 1))
        zeros_imgs.append(np.full((3, 224, 224), -1.0, dtype=np.float32))
        img_masks_true.append(True)
        img_masks_false.append(False)

        s_raw = it["state"]
        s_len = min(len(s_raw), len(s_q01), model_action_dim)
        s_norm = (s_raw[:s_len] - s_q01[:s_len]) / s_span[:s_len] * 2.0 - 1.0
        st = np.zeros(model_action_dim, dtype=np.float32)
        st[:s_len] = s_norm
        states.append(st)

        # Quantile-normalize actions to [-1, 1] then pad to 32-D
        ac_raw = it["actions"]
        ac_len = min(ac_raw.shape[-1], len(a_q01))
        ac_norm = (ac_raw[:, :ac_len] - a_q01[:ac_len]) / a_span[:ac_len] * 2.0 - 1.0
        ac_pad = np.zeros((ac_raw.shape[0], model_action_dim), dtype=np.float32)
        ac_pad[:, :ac_len] = ac_norm
        actions.append(ac_pad)

        tok, mask = tokenizer.tokenize(it["prompt"])
        tok_list.append(tok[:max_token_len])
        tok_masks.append(mask[:max_token_len])

    base_t = torch.from_numpy(np.stack(imgs)).to(device=device, dtype=torch.bfloat16)
    zero_t = torch.from_numpy(np.stack(zeros_imgs)).to(device=device, dtype=torch.bfloat16)
    mask_t = torch.tensor(img_masks_true, device=device, dtype=torch.bool)
    mask_f = torch.tensor(img_masks_false, device=device, dtype=torch.bool)
    obs = _model.Observation(
        images={
            "base_0_rgb": base_t,
            "left_wrist_0_rgb": zero_t,
            "right_wrist_0_rgb": zero_t,
        },
        image_masks={
            "base_0_rgb": mask_t,
            "left_wrist_0_rgb": mask_f,
            "right_wrist_0_rgb": mask_f,
        },
        state=torch.from_numpy(np.stack(states)).to(device=device, dtype=torch.float32),
        tokenized_prompt=torch.from_numpy(np.stack(tok_list)).to(device=device, dtype=torch.long),
        tokenized_prompt_mask=torch.from_numpy(np.stack(tok_masks)).to(device=device, dtype=torch.bool),
    )
    act_t = torch.from_numpy(np.stack(actions)).to(device=device, dtype=torch.float32)
    return obs, act_t


def save_merged_checkpoint(model: torch.nn.Module, strategy: str, out_dir: Path, ref_model_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    if strategy == "lora_r16":
        merge_and_unload_lora(model)
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_safetensors(sd, str(out_dir / "model.safetensors"))
    # Copy norm_stats metadata so RLinf Pi0Eval finds assets automatically
    for rel in ("physical-intelligence/maniskill/norm_stats.json", "assets"):
        src = ref_model_dir / rel
        dst = out_dir / rel
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        elif src.is_dir() and not dst.exists():
            shutil.copytree(src, dst)
    return out_dir


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--strategy", required=True, choices=["lora_r16", "action_expert_only", "full_ft"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--summary-json", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--max-episodes", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-ckpt", action="store_true")
    args = ap.parse_args()

    from rlinf.models.embodiment.openpi import get_model
    from rlinf.models.embodiment.openpi.transforms.tokenizer import PaligemmaTokenizer

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda:0"

    ds_dir = Path(args.dataset_dir)
    samples = load_training_windows(ds_dir, action_horizon=8, max_episodes=args.max_episodes)
    norm_stats = json.loads((ds_dir / "norm_stats.json").read_text(encoding="utf-8"))
    # Prefer checkpoint norm_stats when continual fine-tuning from RLinf SFT checkpoint
    ckpt_ns = Path(args.base_model) / "physical-intelligence" / "maniskill" / "norm_stats.json"
    if ckpt_ns.is_file():
        norm_stats = json.loads(ckpt_ns.read_text(encoding="utf-8"))

    print(f"[{args.tag or args.strategy}] Loaded {len(samples)} windows from {ds_dir}")

    cfg = OmegaConf.create(
        {
            "model_path": str(args.base_model),
            "model_type": "openpi",
            "precision": "bf16",
            "pi05": True,
            "is_lora": False,
            "num_action_chunks": 5,
            "action_dim": 7,
            "use_proprio": True,
            "num_steps": 4,
            "add_value_head": False,
            "openpi": {
                "task": "sft",
                "embed_dtype": "bf16",
                "action_horizon": 8,
                "action_chunk": 5,
                "action_env_dim": 7,
                "num_steps": 4,
                "model_action_dim": 32,
                "paligemma_variant": "gemma_2b",
                "action_expert_variant": "gemma_300m",
                "max_token_len": 200,
                "discrete_state_input": False,
                "torch_compile": False,
            },
        }
    )
    model = get_model(cfg)
    model.to(device=device)

    # Enable gradient checkpointing when supported
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable()
        except Exception as exc:
            print(f"Note: gradient_checkpointing_enable skipped: {exc}")

    param_info = configure_strategy(model, args.strategy, lora_rank=args.lora_rank)
    print(f"[{args.tag or args.strategy}] Params: {param_info}")
    assert param_info["trainable"] > 0, "Zero trainable parameters!"

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-4)
    tokenizer = PaligemmaTokenizer(max_len=200)

    rng = np.random.default_rng(args.seed)
    losses: list[float] = []
    step_times: list[float] = []

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model.train()

    t_start = time.perf_counter()
    for step in range(1, args.steps + 1):
        idx = rng.integers(0, len(samples), size=args.batch_size)
        batch_items = [samples[int(i)] for i in idx]
        obs, act_t = build_batch(batch_items, tokenizer, norm_stats, device=device)

        # Cosine LR decay with 10% warmup
        warmup = max(1, int(0.1 * args.steps))
        if step <= warmup:
            lr_mult = step / warmup
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in optimizer.param_groups:
            g["lr"] = args.lr * lr_mult

        torch.cuda.synchronize()
        ts = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            per_elem = model.compute_loss(obs, act_t, train=True)
            loss_scalar = per_elem.mean()
        loss_scalar.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - ts

        losses.append(float(loss_scalar.detach().item()))
        if step > 2:  # exclude warmup JIT overhead from steady-state throughput
            step_times.append(dt)

        if step == 1 or step % 20 == 0 or step == args.steps:
            print(
                f"  step {step:03d}/{args.steps} loss={losses[-1]:.4f} "
                f"dt={dt*1000:.1f}ms peak_vram={torch.cuda.max_memory_allocated(device)/1024**3:.2f}GB"
            )

    wall_s = time.perf_counter() - t_start
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    mean_dt = float(np.mean(step_times)) if step_times else wall_s / args.steps
    samples_per_sec = args.batch_size / max(mean_dt, 1e-6)

    ckpt_saved = None
    if args.save_ckpt:
        ckpt_saved = str(
            save_merged_checkpoint(model, args.strategy, Path(args.out_dir), Path(args.base_model))
        )
        print(f"Saved merged checkpoint to {ckpt_saved}")

    rec = {
        "strategy": args.tag or args.strategy,
        "base_strategy": args.strategy,
        "dataset_dir": str(ds_dir),
        "num_windows": len(samples),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "trainable_params_m": round(param_info["trainable"] / 1e6, 2),
        "total_params_m": round(param_info["total"] / 1e6, 2),
        "trainable_pct": round(param_info["trainable_pct"], 3),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "mean_step_ms": round(mean_dt * 1000.0, 2),
        "samples_per_sec": round(samples_per_sec, 2),
        "wall_s": round(wall_s, 2),
        "init_loss": round(float(np.mean(losses[:5])), 4),
        "final_loss": round(float(np.mean(losses[-10:])), 4),
        "loss_curve": [round(x, 5) for x in losses],
        "ckpt_dir": ckpt_saved,
        "param_info": param_info,
    }

    sp = Path(args.summary_json)
    sp.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else {"runs": []}
    existing["runs"] = [r for r in existing["runs"] if r["strategy"] != rec["strategy"]]
    existing["runs"].append(rec)
    sp.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Updated {sp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
