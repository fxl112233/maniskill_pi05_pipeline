"""Compact episode recording and deterministic regression replay utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def save_episode_bundle(
    out_dir: str | Path,
    episode_id: str,
    task_id: str,
    prompt: str,
    seed: int,
    actions: np.ndarray,
    rewards: np.ndarray,
    states: np.ndarray,
    outcome: str,
    success: bool,
    step_latencies_ms: list[float] | None = None,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Save compact NPZ + JSON metadata for deterministic regression replay."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    npz_path = out / f"{episode_id}.npz"
    json_path = out / f"{episode_id}.json"

    np.savez_compressed(
        npz_path,
        actions=np.asarray(actions, dtype=np.float32),
        rewards=np.asarray(rewards, dtype=np.float32),
        states=np.asarray(states, dtype=np.float32),
        step_latencies_ms=np.asarray(
            step_latencies_ms if step_latencies_ms is not None else [], dtype=np.float32
        ),
    )
    record = {
        "episode_id": episode_id,
        "task_id": task_id,
        "prompt": prompt,
        "seed": int(seed),
        "length": int(len(actions)),
        "success": bool(success),
        "outcome": outcome,
        "total_reward": float(np.sum(rewards)) if len(rewards) else 0.0,
        "mean_latency_ms": (
            float(np.mean(step_latencies_ms)) if step_latencies_ms else None
        ),
        "npz_file": npz_path.name,
        "meta": meta or {},
    }
    json_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return npz_path


def load_episode_bundle(json_path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    jp = Path(json_path)
    meta = json.loads(jp.read_text(encoding="utf-8"))
    npz_path = jp.parent / meta["npz_file"]
    data = dict(np.load(npz_path))
    return meta, data


def compare_replay_arrays(
    recorded: dict[str, np.ndarray],
    replayed_states: np.ndarray,
    replayed_rewards: np.ndarray,
    replayed_success: bool,
    recorded_success: bool,
    state_tol: float = 1e-3,
    reward_tol: float = 1e-2,
) -> dict[str, Any]:
    """Compare a replayed rollout against the stored ground-truth bundle."""
    rec_s = np.asarray(recorded["states"], dtype=np.float32)
    rep_s = np.asarray(replayed_states, dtype=np.float32)
    rec_r = np.asarray(recorded["rewards"], dtype=np.float32)
    rep_r = np.asarray(replayed_rewards, dtype=np.float32)

    n = min(len(rec_s), len(rep_s))
    max_state_err = float(np.max(np.abs(rec_s[:n] - rep_s[:n]))) if n > 0 else 0.0
    mean_state_err = float(np.mean(np.abs(rec_s[:n] - rep_s[:n]))) if n > 0 else 0.0
    nr = min(len(rec_r), len(rep_r))
    max_reward_err = float(np.max(np.abs(rec_r[:nr] - rep_r[:nr]))) if nr > 0 else 0.0

    passed = (
        len(rec_s) == len(rep_s)
        and bool(replayed_success) == bool(recorded_success)
        and max_state_err <= state_tol
        and max_reward_err <= reward_tol
    )
    return {
        "passed": passed,
        "recorded_len": int(len(rec_s)),
        "replayed_len": int(len(rep_s)),
        "recorded_success": bool(recorded_success),
        "replayed_success": bool(replayed_success),
        "max_state_abs_err": max_state_err,
        "mean_state_abs_err": mean_state_err,
        "max_reward_abs_err": max_reward_err,
        "state_tol": state_tol,
        "reward_tol": reward_tol,
    }
