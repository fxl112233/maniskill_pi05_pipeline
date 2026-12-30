"""Standardized robot/environment adapter interfaces.

Mirrors production SDK abstraction patterns (e.g., LeRobot Robot ABC):
every simulator or hardware backend exposes the same lifecycle and I/O contract
(connect / reset / get_observation / send_action / close) plus explicit state
and safety flags (emergency stop, alarm, latency metadata).
"""

from __future__ import annotations

import abc
import enum
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np


class RobotStatus(str, enum.Enum):
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    RECOVERING = "RECOVERING"
    ESTOP = "ESTOP"
    ALARM = "ALARM"
    DISCONNECTED = "DISCONNECTED"


@dataclass
class Observation:
    """Standardized multimodal robot observation."""

    rgb: np.ndarray  # (H, W, 3) uint8
    state: np.ndarray  # (D_s,) float32
    prompt: str
    timestamp_s: float
    step_idx: int
    wrist_rgb: np.ndarray | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.rgb.ndim != 3 or self.rgb.shape[-1] != 3:
            raise ValueError(f"Expected rgb shape (H, W, 3), got {self.rgb.shape}")
        if self.rgb.dtype != np.uint8:
            raise ValueError(f"Expected rgb dtype uint8, got {self.rgb.dtype}")
        if self.state.ndim != 1:
            raise ValueError(f"Expected 1D state, got shape {self.state.shape}")
        if not np.all(np.isfinite(self.state)):
            raise ValueError("Observation state contains NaN or Inf")
        if self.wrist_rgb is not None and (
            self.wrist_rgb.ndim != 3 or self.wrist_rgb.shape[-1] != 3
        ):
            raise ValueError(
                f"Expected wrist_rgb shape (H, W, 3), got {self.wrist_rgb.shape}"
            )


@dataclass
class StepResult:
    """Standardized transition feedback after send_action()."""

    observation: Observation
    reward: float
    terminated: bool
    truncated: bool
    success: bool
    info: dict[str, Any] = field(default_factory=dict)


class RobotAdapter(abc.ABC):
    """Abstract base interface for simulation or physical robot backends."""

    def __init__(self, action_dim: int, control_freq_hz: float = 5.0) -> None:
        self.action_dim = int(action_dim)
        self.control_freq_hz = float(control_freq_hz)
        self.status: RobotStatus = RobotStatus.DISCONNECTED
        self.alarm_reason: str | None = None
        self._connected: bool = False
        self._last_step_t: float | None = None

    @property
    def connected(self) -> bool:
        return self._connected

    @abc.abstractmethod
    def connect(self) -> None:
        """Establish connection / initialize backend resources."""

    @abc.abstractmethod
    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> Observation:
        """Reset episode and return initial validated observation."""

    @abc.abstractmethod
    def get_observation(self) -> Observation:
        """Read current sensor observation without advancing physics."""

    @abc.abstractmethod
    def send_action(self, action: np.ndarray) -> StepResult:
        """Validate, clip/safety-check, and dispatch one action step."""

    def trigger_estop(self, reason: str = "manual_estop") -> None:
        self.status = RobotStatus.ESTOP
        self.alarm_reason = reason

    def clear_estop(self) -> None:
        if self.status in (RobotStatus.ESTOP, RobotStatus.ALARM):
            self.status = RobotStatus.IDLE if self._connected else RobotStatus.DISCONNECTED
            self.alarm_reason = None

    def _validate_action(self, action: np.ndarray) -> np.ndarray:
        if not self._connected:
            raise RuntimeError("Adapter is not connected. Call connect() first.")
        if self.status == RobotStatus.ESTOP:
            raise RuntimeError(f"Action rejected: ESTOP active ({self.alarm_reason})")
        arr = np.asarray(action, dtype=np.float32).reshape(-1)
        if arr.shape[0] != self.action_dim:
            raise ValueError(
                f"Action dim mismatch: expected {self.action_dim}, got {arr.shape[0]}"
            )
        if not np.all(np.isfinite(arr)):
            self.status = RobotStatus.ALARM
            self.alarm_reason = "non_finite_action"
            raise ValueError("Action contains NaN or Inf; entering ALARM state.")
        return arr

    @abc.abstractmethod
    def close(self) -> None:
        """Release backend resources safely."""

    def __enter__(self) -> RobotAdapter:
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class MockRobotAdapter(RobotAdapter):
    """Deterministic in-memory robot adapter for unit tests and protocol CI."""

    def __init__(
        self,
        action_dim: int = 7,
        state_dim: int = 8,
        img_shape: tuple[int, int, int] = (256, 256, 3),
        max_steps: int = 20,
        prompt: str = "put the carrot on the plate",
    ) -> None:
        super().__init__(action_dim=action_dim)
        self.state_dim = state_dim
        self.img_shape = img_shape
        self.max_steps = max_steps
        self.prompt = prompt
        self._step = 0
        self._state = np.zeros(state_dim, dtype=np.float32)
        self._rng = np.random.default_rng(0)
        self.sent_actions: list[np.ndarray] = []

    def connect(self) -> None:
        self._connected = True
        self.status = RobotStatus.IDLE

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> Observation:
        if not self._connected:
            raise RuntimeError("Call connect() before reset().")
        self._rng = np.random.default_rng(0 if seed is None else seed)
        self._step = 0
        self._state = np.zeros(self.state_dim, dtype=np.float32)
        self.sent_actions.clear()
        self.status = RobotStatus.RUNNING
        return self.get_observation()

    def get_observation(self) -> Observation:
        rgb = np.full(
            self.img_shape,
            fill_value=(self._step * 11) % 256,
            dtype=np.uint8,
        )
        obs = Observation(
            rgb=rgb,
            state=self._state.copy(),
            prompt=self.prompt,
            timestamp_s=time.monotonic(),
            step_idx=self._step,
        )
        obs.validate()
        return obs

    def send_action(self, action: np.ndarray) -> StepResult:
        arr = self._validate_action(action)
        self.sent_actions.append(arr.copy())
        self._step += 1
        n = min(self.state_dim, self.action_dim)
        self._state[:n] = np.clip(self._state[:n] + arr[:n] * 0.1, -1.0, 1.0)
        success = bool(self._step >= self.max_steps // 2 and np.linalg.norm(arr) > 0.01)
        truncated = bool(self._step >= self.max_steps and not success)
        terminated = success
        if terminated or truncated:
            self.status = RobotStatus.IDLE
        obs = self.get_observation()
        return StepResult(
            observation=obs,
            reward=1.0 if success else 0.0,
            terminated=terminated,
            truncated=truncated,
            success=success,
            info={"mock": True, "step": self._step},
        )

    def close(self) -> None:
        self._connected = False
        self.status = RobotStatus.DISCONNECTED
