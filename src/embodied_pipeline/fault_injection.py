"""Hardware fault-injection wrappers for Sim-to-Real robustness stress testing.

Simulates common real-robot deployment glitches without needing physical arms:
- Camera frame latency / staleness (ring buffer delay of K steps)
- Random frame drop (re-using last valid frame)
- Optical Gaussian blur / sensor noise
- Dynamic partial occlusion patch (simulating arm/bystander occlusion)
- Actuator command delay & Gaussian motor jitter
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class FaultConfig:
    name: str = "clean"
    obs_delay_steps: int = 0
    frame_drop_prob: float = 0.0
    rgb_noise_std: float = 0.0
    blur_kernel: int = 0  # 0 disables; odd int >= 3 enables box/gaussian-like blur
    occlusion_ratio: float = 0.0  # square patch side fraction of min(H, W)
    action_delay_steps: int = 0
    action_noise_std: float = 0.0
    seed: int = 42


def _apply_box_blur(img: np.ndarray, k: int) -> np.ndarray:
    """Fast pure-numpy separable box blur (no cv2 dependency required)."""
    if k < 3:
        return img
    if k % 2 == 0:
        k += 1
    pad = k // 2
    x = img.astype(np.float32)
    # Horizontal pass
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    cs = np.cumsum(xp, axis=1)
    cs = np.pad(cs, ((0, 0), (1, 0), (0, 0)), mode="constant")
    hx = (cs[:, k:, :] - cs[:, :-k, :]) / float(k)
    # Vertical pass
    yp = np.pad(hx, ((pad, pad), (0, 0), (0, 0)), mode="edge")
    cy = np.cumsum(yp, axis=0)
    cy = np.pad(cy, ((1, 0), (0, 0), (0, 0)), mode="constant")
    out = (cy[k:, :, :] - cy[:-k, :, :]) / float(k)
    return np.clip(out, 0, 255).astype(np.uint8)


class FaultInjector:
    """Stateful observation + action fault injector."""

    def __init__(self, cfg: FaultConfig) -> None:
        self.cfg = cfg
        self._rng = np.random.default_rng(cfg.seed)
        self._obs_buf: deque[np.ndarray] = deque(maxlen=max(1, cfg.obs_delay_steps + 1))
        self._act_buf: deque[np.ndarray] = deque(maxlen=max(1, cfg.action_delay_steps + 1))
        self._last_delivered_rgb: np.ndarray | None = None
        self.dropped_frames = 0
        self.total_obs = 0

    def reset(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(self.cfg.seed if seed is None else seed)
        self._obs_buf.clear()
        self._act_buf.clear()
        self._last_delivered_rgb = None
        self.dropped_frames = 0
        self.total_obs = 0

    def corrupt_rgb(self, rgb: np.ndarray) -> np.ndarray:
        """Apply delay, drop, blur, noise, and occlusion faults to an RGB frame."""
        self.total_obs += 1
        frame = np.asarray(rgb, dtype=np.uint8).copy()

        # Delay buffer (return oldest frame once buffer fills)
        if self.cfg.obs_delay_steps > 0:
            self._obs_buf.append(frame)
            if len(self._obs_buf) > self.cfg.obs_delay_steps:
                frame = self._obs_buf[0].copy()
            else:
                frame = self._obs_buf[0].copy()

        # Random frame drop (reuse last delivered frame)
        if (
            self.cfg.frame_drop_prob > 0.0
            and self._last_delivered_rgb is not None
            and self._rng.random() < self.cfg.frame_drop_prob
        ):
            self.dropped_frames += 1
            return self._last_delivered_rgb.copy()

        if self.cfg.blur_kernel >= 3:
            frame = _apply_box_blur(frame, self.cfg.blur_kernel)

        if self.cfg.rgb_noise_std > 0.0:
            noise = self._rng.normal(0.0, self.cfg.rgb_noise_std, size=frame.shape)
            frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        if self.cfg.occlusion_ratio > 0.0:
            h, w, _ = frame.shape
            side = max(4, int(min(h, w) * min(self.cfg.occlusion_ratio, 0.8)))
            y0 = int(self._rng.integers(0, max(1, h - side + 1)))
            x0 = int(self._rng.integers(0, max(1, w - side + 1)))
            frame[y0 : y0 + side, x0 : x0 + side, :] = 0

        self._last_delivered_rgb = frame.copy()
        return frame

    def corrupt_action(self, action: np.ndarray) -> np.ndarray:
        """Apply actuator lag and Gaussian motor noise (preserving gripper sign)."""
        arr = np.asarray(action, dtype=np.float32).copy()
        if self.cfg.action_delay_steps > 0:
            self._act_buf.append(arr)
            if len(self._act_buf) > self.cfg.action_delay_steps:
                arr = self._act_buf[0].copy()
            else:
                # Hold zero arm delta while command pipe fills
                delayed = np.zeros_like(arr)
                delayed[-1] = arr[-1]
                arr = delayed

        if self.cfg.action_noise_std > 0.0:
            arm_noise = self._rng.normal(
                0.0, self.cfg.action_noise_std, size=max(0, arr.shape[0] - 1)
            ).astype(np.float32)
            if arr.shape[0] > 1:
                arr[:-1] = np.clip(arr[:-1] + arm_noise, -1.0, 1.0)
        return arr


DEFAULT_FAULT_SUITE: list[FaultConfig] = [
    FaultConfig(name="clean"),
    FaultConfig(name="obs_delay_1", obs_delay_steps=1),
    FaultConfig(name="obs_delay_2", obs_delay_steps=2),
    FaultConfig(name="frame_drop_20pct", frame_drop_prob=0.20),
    FaultConfig(name="blur_k5", blur_kernel=5),
    FaultConfig(name="rgb_noise_15", rgb_noise_std=15.0),
    FaultConfig(name="occlusion_20pct", occlusion_ratio=0.20),
    FaultConfig(name="action_delay_1", action_delay_steps=1),
    FaultConfig(name="action_noise_0.08", action_noise_std=0.08),
    FaultConfig(
        name="combined_harsh",
        obs_delay_steps=1,
        frame_drop_prob=0.10,
        rgb_noise_std=8.0,
        occlusion_ratio=0.12,
        action_noise_std=0.04,
    ),
]
