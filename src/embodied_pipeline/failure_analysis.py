"""Automatic Bad-Case failure taxonomy for manipulation episodes."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np


def classify_episode_outcome(
    success: bool,
    step_infos: list[dict[str, Any]],
    actions: np.ndarray | None = None,
    max_steps: int = 80,
) -> str:
    """Classify an episode into a concrete operational outcome bucket.

    Buckets:
      - success: task completed cleanly
      - drop_or_slip: object was grasped/lifted at some point but not placed at end
      - wrong_target_or_misplace: object stayed near target or wrong object placed
      - grasp_miss: robot moved but never achieved grasp/lift
      - stall_or_oscillation: minimal net motion or high-frequency oscillation
      - timeout_in_progress: approached goal near end without finishing
      - unknown_failure: fallback when simulator info lacks diagnostic flags
    """
    if success:
        return "success"

    if not step_infos:
        return "unknown_failure"

    ever_grasped = False
    ever_wrong = False
    ever_on_plate = False
    ever_near = False
    max_reward = float("-inf")
    last_reward = float("-inf")

    for info in step_infos:
        if _flag(info, "is_src_obj_grasped") or _flag(info, "grasped") or _flag(info, "is_grasped"):
            ever_grasped = True
        if _flag(info, "moved_wrong_obj") or _flag(info, "wrong_obj_on_plate"):
            ever_wrong = True
        if _flag(info, "src_on_target") or _flag(info, "on_plate"):
            ever_on_plate = True
        if _flag(info, "is_obj_near_target") or _flag(info, "near_target"):
            ever_near = True
        if "reward" in info and info["reward"] is not None:
            try:
                r = float(info["reward"])
                max_reward = max(max_reward, r)
                last_reward = r
            except (TypeError, ValueError):
                pass

    if ever_wrong:
        return "wrong_target_or_misplace"

    # High-level heuristic from action smoothness / stalling
    if actions is not None and len(actions) >= 4:
        arr = np.asarray(actions, dtype=np.float32)
        arm = arr[:, :-1] if arr.shape[1] > 1 else arr
        mean_norm = float(np.mean(np.linalg.norm(arm, axis=-1)))
        if mean_norm < 0.01:
            return "stall_or_oscillation"
        vel = np.diff(arm, axis=0)
        # Rapid sign flips across consecutive steps indicate jitter/oscillation
        if vel.shape[0] >= 3:
            dots = np.sum(arm[1:] * arm[:-1], axis=-1)
            denom = np.linalg.norm(arm[1:], axis=-1) * np.linalg.norm(arm[:-1], axis=-1) + 1e-8
            cos = dots / denom
            if float(np.mean(cos < -0.5)) > 0.45:
                return "stall_or_oscillation"

    if ever_grasped and not ever_on_plate:
        if max_reward > last_reward + 0.15:
            return "drop_or_slip"
        if ever_near or len(step_infos) >= max_steps:
            return "timeout_in_progress"
        return "drop_or_slip"

    if ever_grasped and ever_on_plate:
        return "timeout_in_progress"

    if not ever_grasped:
        return "grasp_miss"

    return "unknown_failure"


def _flag(info: dict[str, Any], key: str) -> bool:
    v = info.get(key)
    if v is None:
        return False
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    try:
        return bool(float(v) > 0.5)
    except (TypeError, ValueError):
        return False


def summarize_outcomes(outcomes: list[str]) -> dict[str, Any]:
    counts = Counter(outcomes)
    total = len(outcomes)
    return {
        "total": total,
        "success_count": counts.get("success", 0),
        "success_rate": (counts.get("success", 0) / total) if total else 0.0,
        "counts": dict(counts.most_common()),
        "fractions": {k: (v / total) for k, v in counts.most_common()} if total else {},
    }
