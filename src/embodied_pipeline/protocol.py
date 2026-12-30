"""Binary wire protocol (MsgPack) for decoupled Policy Server <-> Robot Client."""

from __future__ import annotations

from typing import Any

import msgpack
import numpy as np


def encode_infer_request(
    rgb: np.ndarray,
    state: np.ndarray,
    prompt: str,
    request_id: str,
    num_steps: int | None = None,
    seed: int = 0,
    client_ts_ms: float = 0.0,
) -> bytes:
    """Serialize an observation inference request cleanly via MsgPack."""
    img = np.asarray(rgb, dtype=np.uint8)
    st = np.asarray(state, dtype=np.float32)
    payload: dict[str, Any] = {
        "op": "infer",
        "request_id": request_id,
        "rgb_shape": list(img.shape),
        "rgb_bytes": img.tobytes(),
        "state_shape": list(st.shape),
        "state_bytes": st.tobytes(),
        "prompt": str(prompt),
        "num_steps": int(num_steps) if num_steps is not None else None,
        "seed": int(seed),
        "client_ts_ms": float(client_ts_ms),
    }
    return msgpack.packb(payload, use_bin_type=True)


def decode_infer_request(raw: bytes) -> dict[str, Any]:
    """Deserialize and validate an inference request."""
    data = msgpack.unpackb(raw, raw=False)
    if data.get("op") != "infer":
        raise ValueError(f"Unsupported op: {data.get('op')!r}")
    rgb = np.frombuffer(data["rgb_bytes"], dtype=np.uint8).reshape(data["rgb_shape"]).copy()
    state = np.frombuffer(data["state_bytes"], dtype=np.float32).reshape(data["state_shape"]).copy()
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError(f"Invalid rgb shape: {rgb.shape}")
    if not np.all(np.isfinite(state)):
        raise ValueError("Request state contains NaN/Inf")
    return {
        "request_id": str(data["request_id"]),
        "rgb": rgb,
        "state": state,
        "prompt": str(data["prompt"]),
        "num_steps": data.get("num_steps"),
        "seed": int(data.get("seed", 0)),
        "client_ts_ms": float(data.get("client_ts_ms", 0.0)),
    }


def encode_infer_response(
    request_id: str,
    actions: np.ndarray,
    infer_ms: float,
    num_steps_used: int,
    error: str | None = None,
) -> bytes:
    """Serialize action chunk response."""
    arr = np.asarray(actions, dtype=np.float32)
    payload: dict[str, Any] = {
        "request_id": request_id,
        "actions_shape": list(arr.shape),
        "actions_bytes": arr.tobytes(),
        "infer_ms": float(infer_ms),
        "num_steps_used": int(num_steps_used),
        "error": error,
    }
    return msgpack.packb(payload, use_bin_type=True)


def decode_infer_response(raw: bytes) -> dict[str, Any]:
    """Deserialize and validate action chunk response."""
    data = msgpack.unpackb(raw, raw=False)
    if data.get("error"):
        return {
            "request_id": str(data["request_id"]),
            "actions": None,
            "infer_ms": float(data.get("infer_ms", 0.0)),
            "num_steps_used": int(data.get("num_steps_used", 0)),
            "error": str(data["error"]),
        }
    actions = (
        np.frombuffer(data["actions_bytes"], dtype=np.float32)
        .reshape(data["actions_shape"])
        .copy()
    )
    if not np.all(np.isfinite(actions)):
        raise ValueError("Response actions contain NaN/Inf")
    return {
        "request_id": str(data["request_id"]),
        "actions": actions,
        "infer_ms": float(data["infer_ms"]),
        "num_steps_used": int(data["num_steps_used"]),
        "error": None,
    }
