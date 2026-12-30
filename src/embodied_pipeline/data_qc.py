"""Automated data quality-control (QC) and deduplication for robot episodes.

Targets real-world embodied data curation pain points:
- NaN / Inf in states or actions
- Too-short / timeout / failed episodes
- Frozen video frames (camera stall)
- Blurry frames (Laplacian-like variance proxy via numpy finite differences)
- Action jerk / spike anomalies (sudden delta spikes indicating teleop glitches or IK snaps)
- Stuck / zero-progress episodes
- Content-hashed episode deduplication (SHA-256 over quantized actions + states)
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class EpisodeRecord:
    """In-memory representation of a single robot demonstration episode."""

    episode_id: str
    task_prompt: str
    images: np.ndarray  # (T, H, W, 3) uint8
    states: np.ndarray  # (T, D_s) float32
    actions: np.ndarray  # (T, D_a) float32
    success: bool
    rewards: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return int(self.actions.shape[0])


@dataclass
class QCConfig:
    require_success: bool = True
    min_length: int = 5
    max_length: int = 80
    max_action_abs: float = 5.0
    max_action_jerk: float = 2.5
    max_consecutive_frozen_frames: int = 10
    min_frame_diff_eps: float = 0.05
    min_sharpness_var: float = 1.0
    max_stuck_action_ratio: float = 0.65
    stuck_action_norm_eps: float = 1e-3
    deduplicate: bool = True


@dataclass
class QCVerdict:
    episode_id: str
    accepted: bool
    reasons: list[str]
    fingerprint: str
    metrics: dict[str, float]


def episode_fingerprint(ep: EpisodeRecord) -> str:
    """Compute a deterministic SHA-256 fingerprint for deduplication."""
    h = hashlib.sha256()
    h.update(ep.task_prompt.encode("utf-8"))
    q_actions = np.round(np.asarray(ep.actions, dtype=np.float32), 3)
    q_states = np.round(np.asarray(ep.states, dtype=np.float32), 3)
    h.update(q_actions.tobytes())
    h.update(q_states.tobytes())
    if ep.images.shape[0] > 0:
        h.update(ep.images[0, ::8, ::8].tobytes())
        h.update(ep.images[-1, ::8, ::8].tobytes())
    return h.hexdigest()[:24]


def _max_consecutive_frozen(images: np.ndarray, eps: float) -> int:
    if images.shape[0] < 2:
        return 0
    # Downsample for fast QC
    sub = images[:, ::4, ::4, :].astype(np.float32)
    diffs = np.mean(np.abs(sub[1:] - sub[:-1]), axis=(1, 2, 3))
    max_run = 0
    cur = 0
    for d in diffs:
        if d < eps:
            cur += 1
            if cur > max_run:
                max_run = cur
        else:
            cur = 0
    return int(max_run)


def _mean_sharpness_proxy(images: np.ndarray) -> float:
    """Fast numpy discrete Laplacian variance proxy for image sharpness."""
    if images.shape[0] == 0:
        return 0.0
    sample_idx = np.linspace(0, images.shape[0] - 1, min(8, images.shape[0]), dtype=int)
    gray = images[sample_idx].astype(np.float32).mean(axis=-1)
    if gray.shape[1] < 4 or gray.shape[2] < 4:
        return 0.0
    lap = (
        gray[:, :-2, 1:-1]
        + gray[:, 2:, 1:-1]
        + gray[:, 1:-1, :-2]
        + gray[:, 1:-1, 2:]
        - 4.0 * gray[:, 1:-1, 1:-1]
    )
    return float(np.var(lap, axis=(1, 2)).mean())


def evaluate_episode(
    ep: EpisodeRecord,
    cfg: QCConfig,
    seen_fingerprints: set[str] | None = None,
) -> QCVerdict:
    """Evaluate one episode against all configured QC rules."""
    reasons: list[str] = []
    actions = np.asarray(ep.actions, dtype=np.float32)
    states = np.asarray(ep.states, dtype=np.float32)
    images = np.asarray(ep.images)

    T = int(actions.shape[0])
    if states.shape[0] != T or images.shape[0] != T:
        reasons.append("length_mismatch")

    if not np.all(np.isfinite(actions)) or not np.all(np.isfinite(states)):
        reasons.append("non_finite_values")

    if cfg.require_success and not ep.success:
        reasons.append("unsuccessful_episode")

    if T < cfg.min_length:
        reasons.append("too_short")
    if T > cfg.max_length:
        reasons.append("timeout_too_long")

    max_abs = float(np.max(np.abs(actions))) if T > 0 and np.all(np.isfinite(actions)) else float("inf")
    if max_abs > cfg.max_action_abs:
        reasons.append("action_out_of_bounds")

    max_jerk = 0.0
    if T >= 3 and np.all(np.isfinite(actions)):
        # Exclude gripper dim (last col) if binary gripper toggles cause large jump
        arm = actions[:, :-1] if actions.shape[1] > 1 else actions
        vel = np.diff(arm, axis=0)
        acc = np.diff(vel, axis=0)
        max_jerk = float(np.max(np.abs(acc)))
        if max_jerk > cfg.max_action_jerk:
            reasons.append("action_jerk_spike")

    stuck_ratio = 0.0
    if T > 0 and np.all(np.isfinite(actions)):
        norms = np.linalg.norm(actions, axis=-1)
        stuck_ratio = float(np.mean(norms < cfg.stuck_action_norm_eps))
        if stuck_ratio > cfg.max_stuck_action_ratio:
            reasons.append("stuck_no_motion")

    max_frozen = _max_consecutive_frozen(images, cfg.min_frame_diff_eps) if T > 1 else 0
    if max_frozen > cfg.max_consecutive_frozen_frames:
        reasons.append("frozen_video_frames")

    sharpness = _mean_sharpness_proxy(images) if T > 0 else 0.0
    if sharpness < cfg.min_sharpness_var:
        reasons.append("low_sharpness_blur")

    fp = episode_fingerprint(ep) if "non_finite_values" not in reasons else f"invalid_{ep.episode_id}"
    if cfg.deduplicate and seen_fingerprints is not None:
        if fp in seen_fingerprints:
            reasons.append("duplicate_episode")
        elif not reasons:
            seen_fingerprints.add(fp)

    metrics = {
        "length": float(T),
        "max_action_abs": max_abs if np.isfinite(max_abs) else -1.0,
        "max_action_jerk": max_jerk,
        "stuck_action_ratio": stuck_ratio,
        "max_frozen_run": float(max_frozen),
        "sharpness_var": sharpness,
        "success": 1.0 if ep.success else 0.0,
    }
    return QCVerdict(
        episode_id=ep.episode_id,
        accepted=len(reasons) == 0,
        reasons=reasons,
        fingerprint=fp,
        metrics=metrics,
    )


def filter_episodes(
    episodes: list[EpisodeRecord],
    cfg: QCConfig | None = None,
) -> tuple[list[EpisodeRecord], dict[str, Any]]:
    """Run batch QC filtering and produce a structured summary report."""
    qc_cfg = cfg or QCConfig()
    seen: set[str] = set()
    accepted: list[EpisodeRecord] = []
    verdicts: list[QCVerdict] = []
    reason_counts: Counter[str] = Counter()

    for ep in episodes:
        v = evaluate_episode(ep, qc_cfg, seen_fingerprints=seen)
        verdicts.append(v)
        if v.accepted:
            accepted.append(ep)
        else:
            for r in v.reasons:
                reason_counts[r] += 1

    total = len(episodes)
    kept = len(accepted)
    report = {
        "total_episodes": total,
        "accepted_episodes": kept,
        "rejected_episodes": total - kept,
        "acceptance_rate": (kept / total) if total else 0.0,
        "total_frames_raw": int(sum(e.length for e in episodes)),
        "total_frames_kept": int(sum(e.length for e in accepted)),
        "rejection_reason_counts": dict(reason_counts.most_common()),
        "qc_config": qc_cfg.__dict__,
        "accepted_fingerprints": [v.fingerprint for v in verdicts if v.accepted],
        "verdicts": [
            {
                "episode_id": v.episode_id,
                "accepted": v.accepted,
                "reasons": v.reasons,
                "fingerprint": v.fingerprint,
                "metrics": v.metrics,
            }
            for v in verdicts
        ],
    }
    return accepted, report
