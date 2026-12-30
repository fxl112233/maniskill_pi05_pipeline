"""Async Action Chunking buffer with optional Temporal Ensembling.

Decouples high-rate robot control ticks from variable-latency VLA inference:
- Supports standard open-loop chunk execution (replan every H steps)
- Supports async overlapping chunk fusion (exponential temporal ensembling)
- Tracks staleness (steps elapsed since chunk was inferred) and underruns
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class ChunkEntry:
    start_step: int
    actions: np.ndarray  # (K, D) float32
    inference_latency_ms: float = 0.0
    created_at_s: float = 0.0


class AsyncActionChunker:
    """Manages queued action chunks and temporal ensembling across replans."""

    def __init__(
        self,
        action_dim: int,
        replan_horizon: int = 5,
        temporal_ensemble: bool = False,
        ensemble_coeff: float = 0.5,
        max_staleness_steps: int = 12,
    ) -> None:
        if replan_horizon < 1:
            raise ValueError("replan_horizon must be >= 1")
        self.action_dim = int(action_dim)
        self.replan_horizon = int(replan_horizon)
        self.temporal_ensemble = bool(temporal_ensemble)
        self.ensemble_coeff = float(ensemble_coeff)
        self.max_staleness_steps = int(max_staleness_steps)

        self._chunks: deque[ChunkEntry] = deque(maxlen=16)
        self._last_action = np.zeros(self.action_dim, dtype=np.float32)
        self._steps_since_last_push = 0
        self.underrun_count = 0
        self.push_count = 0
        self.pop_count = 0

    def reset(self) -> None:
        self._chunks.clear()
        self._last_action = np.zeros(self.action_dim, dtype=np.float32)
        self._steps_since_last_push = 0
        self.underrun_count = 0
        self.push_count = 0
        self.pop_count = 0

    def push_chunk(
        self,
        start_step: int,
        actions: np.ndarray,
        inference_latency_ms: float = 0.0,
        created_at_s: float = 0.0,
    ) -> None:
        arr = np.asarray(actions, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.action_dim:
            raise ValueError(
                f"Expected chunk shape (K, {self.action_dim}), got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Action chunk contains NaN/Inf")
        if not self.temporal_ensemble:
            self._chunks.clear()
        self._chunks.append(
            ChunkEntry(
                start_step=int(start_step),
                actions=arr.copy(),
                inference_latency_ms=float(inference_latency_ms),
                created_at_s=float(created_at_s),
            )
        )
        self._steps_since_last_push = 0
        self.push_count += 1

    def needs_replan(self, current_step: int) -> bool:
        if not self._chunks:
            return True
        newest = self._chunks[-1]
        elapsed = current_step - newest.start_step
        return elapsed >= self.replan_horizon or elapsed >= newest.actions.shape[0]

    def get_action(self, current_step: int) -> tuple[np.ndarray, dict]:
        """Return the action for current_step plus diagnostic metadata."""
        self.pop_count += 1
        candidates: list[tuple[int, np.ndarray]] = []
        for ch in self._chunks:
            offset = current_step - ch.start_step
            if 0 <= offset < ch.actions.shape[0]:
                candidates.append((ch.start_step, ch.actions[offset]))

        if not candidates:
            # Safe hold-zero/decay fallback on underrun (e.g., severe network stall)
            self.underrun_count += 1
            self._steps_since_last_push += 1
            hold = np.zeros(self.action_dim, dtype=np.float32)
            # Keep last gripper state if dim >= 1
            hold[-1] = self._last_action[-1]
            return hold, {"underrun": True, "num_candidates": 0, "staleness": self._steps_since_last_push}

        newest_start = candidates[-1][0]
        staleness = current_step - newest_start
        if staleness > self.max_staleness_steps:
            self.underrun_count += 1
            hold = np.zeros(self.action_dim, dtype=np.float32)
            hold[-1] = self._last_action[-1]
            return hold, {"underrun": True, "num_candidates": len(candidates), "staleness": staleness}

        if not self.temporal_ensemble or len(candidates) == 1:
            action = candidates[-1][1].copy()
        else:
            # Exponentially weight fresher predictions higher: w_i = exp(-c * age)
            ages = np.array([current_step - s for s, _ in candidates], dtype=np.float64)
            weights = np.exp(-self.ensemble_coeff * ages)
            weights /= np.sum(weights)
            stacked = np.stack([a for _, a in candidates], axis=0)
            action = np.sum(stacked * weights[:, None], axis=0).astype(np.float32)

        self._last_action = action.copy()
        self._steps_since_last_push = staleness
        return action, {
            "underrun": False,
            "num_candidates": len(candidates),
            "staleness": staleness,
        }
