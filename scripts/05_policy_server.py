#!/usr/bin/env python3
"""Decoupled Async Policy Server (FastAPI + Binary MsgPack WebSocket).

Exposes:
  GET  /health   -> liveness, model path, precision, device, active steps
  GET  /metrics  -> live P50/P95/P99 latency, throughput, peak VRAM, error count
  WS   /ws/infer -> binary MsgPack request/response matching embodied_pipeline.protocol

Supports `--mock` mode for instant CI testing without a GPU/checkpoint.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from embodied_pipeline.protocol import (
    decode_infer_request,
    encode_infer_response,
)


class MockPolicyEngine:
    def __init__(self, action_chunk: int = 5, action_dim: int = 7, num_steps: int = 4) -> None:
        self.action_chunk = action_chunk
        self.action_dim = action_dim
        self.default_num_steps = num_steps
        self.model_path = "mock://deterministic"
        self.precision = "fp32"
        self.device = "cpu"
        self.compiled = False

    def infer(self, rgb: np.ndarray, state: np.ndarray, prompt: str, num_steps: int | None = None, seed: int = 0) -> tuple[np.ndarray, float, int]:
        t0 = time.perf_counter()
        k = int(num_steps or self.default_num_steps)
        mean_val = float(rgb.mean()) / 255.0 - 0.5
        chunk = np.zeros((self.action_chunk, self.action_dim), dtype=np.float32)
        chunk[:, 0] = mean_val * 0.1
        chunk[:, -1] = 1.0
        ms = (time.perf_counter() - t0) * 1000.0
        return chunk, ms, k


class RLinfPi05Engine:
    """Wraps RLinf's native PyTorch Pi0Eval model for low-latency serving."""

    def __init__(
        self,
        model_path: str,
        config_name: str = "pi05_maniskill",
        precision: str = "bf16",
        action_chunk: int = 5,
        action_horizon: int = 8,
        action_dim: int = 7,
        num_steps: int = 4,
        torch_compile: bool = False,
        device: str = "cuda:0",
    ) -> None:
        import torch
        from omegaconf import OmegaConf
        from rlinf.models.embodiment.openpi import get_model

        self.torch = torch
        self.model_path = str(model_path)
        self.precision = precision
        self.default_num_steps = int(num_steps)
        self.device = device
        self.compiled = bool(torch_compile)

        cfg = OmegaConf.create(
            {
                "model_path": str(model_path),
                "model_type": "openpi",
                "precision": precision,
                "pi05": True,
                "is_lora": False,
                "num_action_chunks": int(action_chunk),
                "action_dim": int(action_dim),
                "use_proprio": True,
                "num_steps": int(num_steps),
                "add_value_head": False,
                "openpi": {
                    "task": "eval",
                    "config_name": config_name,
                    "num_images_in_input": 1,
                    "action_horizon": int(action_horizon),
                    "action_chunk": int(action_chunk),
                    "action_env_dim": int(action_dim),
                    "num_steps": int(num_steps),
                    "model_action_dim": 32,
                    "paligemma_variant": "gemma_2b",
                    "action_expert_variant": "gemma_300m",
                    "max_token_len": 200,
                    "discrete_state_input": False,
                    "torch_compile": bool(torch_compile),
                    "sample_compile": bool(torch_compile),
                },
            }
        )
        self.model = get_model(cfg)
        self.model.to(device=device)
        self.model.eval()
        self._warmed = False

    def infer(
        self,
        rgb: np.ndarray,
        state: np.ndarray,
        prompt: str,
        num_steps: int | None = None,
        seed: int = 0,
    ) -> tuple[np.ndarray, float, int]:
        torch = self.torch
        steps = int(num_steps or self.default_num_steps)
        prev_steps = self.model.num_steps
        self.model.num_steps = steps
        try:
            env_obs = {
                "main_images": torch.from_numpy(rgb).unsqueeze(0).to(self.device),
                "states": torch.from_numpy(state.astype(np.float32)).unsqueeze(0).to(self.device),
                "task_descriptions": [prompt],
            }
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                actions, _ = self.model.predict_action_batch(env_obs=env_obs, mode="eval")
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0
            if isinstance(actions, torch.Tensor):
                arr = actions[0].detach().float().cpu().numpy()
            else:
                arr = np.asarray(actions[0], dtype=np.float32)
            return arr, ms, steps
        finally:
            self.model.num_steps = prev_steps


def create_app(engine: Any) -> FastAPI:
    app = FastAPI(title="Embodied Policy Server (Pi0.5)", version="0.1.0")
    latencies: deque[float] = deque(maxlen=2000)
    stats = {"requests": 0, "errors": 0, "start_time": time.time()}

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model_path": engine.model_path,
            "precision": engine.precision,
            "device": engine.device,
            "compiled": engine.compiled,
            "default_num_steps": engine.default_num_steps,
        }

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        arr = np.array(latencies, dtype=np.float64) if latencies else np.array([])
        uptime = max(time.time() - stats["start_time"], 1e-6)
        vram_gb = 0.0
        try:
            import torch

            if torch.cuda.is_available():
                vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        except Exception:
            pass
        return {
            "requests": stats["requests"],
            "errors": stats["errors"],
            "uptime_s": round(uptime, 2),
            "rps": round(stats["requests"] / uptime, 3),
            "p50_ms": round(float(np.percentile(arr, 50)), 2) if arr.size else None,
            "p95_ms": round(float(np.percentile(arr, 95)), 2) if arr.size else None,
            "p99_ms": round(float(np.percentile(arr, 99)), 2) if arr.size else None,
            "mean_ms": round(float(np.mean(arr)), 2) if arr.size else None,
            "peak_vram_gb": vram_gb,
        }

    @app.websocket("/ws/infer")
    async def ws_infer(ws: WebSocket) -> None:
        await ws.accept()
        try:
            while True:
                raw = await ws.receive_bytes()
                try:
                    req = decode_infer_request(raw)
                    actions, infer_ms, steps_used = engine.infer(
                        rgb=req["rgb"],
                        state=req["state"],
                        prompt=req["prompt"],
                        num_steps=req["num_steps"],
                        seed=req["seed"],
                    )
                    stats["requests"] += 1
                    latencies.append(infer_ms)
                    await ws.send_bytes(
                        encode_infer_response(
                            req["request_id"], actions, infer_ms, steps_used
                        )
                    )
                except Exception as exc:
                    stats["errors"] += 1
                    await ws.send_bytes(
                        encode_infer_response(
                            "error", np.zeros((1, 1), dtype=np.float32), 0.0, 0, error=str(exc)
                        )
                    )
        except WebSocketDisconnect:
            return

    return app


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--model-path", default="")
    ap.add_argument("--config-name", default="pi05_maniskill")
    ap.add_argument("--precision", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--num-steps", type=int, default=4)
    ap.add_argument("--action-chunk", type=int, default=5)
    ap.add_argument("--action-horizon", type=int, default=8)
    ap.add_argument("--action-dim", type=int, default=7)
    ap.add_argument("--torch-compile", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    if args.mock:
        engine: Any = MockPolicyEngine(
            action_chunk=args.action_chunk, action_dim=args.action_dim, num_steps=args.num_steps
        )
    else:
        if not args.model_path:
            raise ValueError("--model-path is required unless --mock is specified")
        engine = RLinfPi05Engine(
            model_path=args.model_path,
            config_name=args.config_name,
            precision=args.precision,
            action_chunk=args.action_chunk,
            action_horizon=args.action_horizon,
            action_dim=args.action_dim,
            num_steps=args.num_steps,
            torch_compile=args.torch_compile,
            device=args.device,
        )

    app = create_app(engine)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
