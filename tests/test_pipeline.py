"""Comprehensive pytest suite for embodied_pipeline core engineering modules."""

from __future__ import annotations

import numpy as np
import pytest

from embodied_pipeline.adapter import MockRobotAdapter, RobotStatus
from embodied_pipeline.async_chunker import AsyncActionChunker
from embodied_pipeline.data_qc import EpisodeRecord, QCConfig, filter_episodes
from embodied_pipeline.failure_analysis import classify_episode_outcome, summarize_outcomes
from embodied_pipeline.fault_injection import FaultConfig, FaultInjector
from embodied_pipeline.lerobot_export import export_lerobot_v21, validate_lerobot_dataset
from embodied_pipeline.protocol import (
    decode_infer_request,
    decode_infer_response,
    encode_infer_request,
    encode_infer_response,
)
from embodied_pipeline.trajectory_store import (
    compare_replay_arrays,
    load_episode_bundle,
    save_episode_bundle,
)


def _make_textured_video(T: int, seed: int, h: int = 32, w: int = 32) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(20, 220, size=(h, w, 3), dtype=np.uint8)
    frames = []
    for t in range(T):
        shifted = np.roll(base, shift=t * 2, axis=1)
        frames.append(shifted)
    return np.stack(frames, axis=0)


def _make_episode(ep_id: str, seed: int = 0, T: int = 12, success: bool = True) -> EpisodeRecord:
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, T, dtype=np.float32)[:, None]
    actions = np.concatenate(
        [np.sin(t * 2.0 + rng.uniform(-0.1, 0.1, (1, 6))), np.ones((T, 1), dtype=np.float32)],
        axis=1,
    ).astype(np.float32) * 0.25
    states = np.cumsum(actions, axis=0).astype(np.float32)
    imgs = _make_textured_video(T, seed=seed)
    rewards = np.zeros(T, dtype=np.float32)
    if success:
        rewards[-1] = 1.0
    return EpisodeRecord(
        episode_id=ep_id,
        task_prompt="put the carrot on the plate",
        images=imgs,
        states=states,
        actions=actions,
        success=success,
        rewards=rewards,
    )


def test_adapter_lifecycle_and_safety() -> None:
    adapter = MockRobotAdapter(action_dim=7, state_dim=8, max_steps=10)
    with pytest.raises(RuntimeError):
        adapter.send_action(np.zeros(7))

    adapter.connect()
    assert adapter.status == RobotStatus.IDLE
    obs = adapter.reset(seed=7)
    assert obs.rgb.shape == (256, 256, 3)

    # ESTOP blocks actions
    adapter.trigger_estop("test")
    with pytest.raises(RuntimeError):
        adapter.send_action(np.zeros(7))
    adapter.clear_estop()

    # NaN triggers ALARM
    bad = np.zeros(7, dtype=np.float32)
    bad[0] = np.nan
    with pytest.raises(ValueError):
        adapter.send_action(bad)
    assert adapter.status == RobotStatus.ALARM
    adapter.clear_estop()

    # Valid rollout reaches success
    res = None
    for _ in range(10):
        res = adapter.send_action(np.ones(7, dtype=np.float32) * 0.2)
        if res.terminated or res.truncated:
            break
    assert res is not None and res.success
    adapter.close()
    assert adapter.status == RobotStatus.DISCONNECTED


def test_data_qc_filters_anomalies_and_duplicates() -> None:
    good = _make_episode("good_1", seed=1)
    dup = _make_episode("dup_1", seed=1)  # identical content -> duplicate
    fail = _make_episode("fail_1", seed=2, success=False)
    short = _make_episode("short_1", seed=3, T=2)

    nan_ep = _make_episode("nan_1", seed=4)
    nan_ep.actions[3, 0] = np.nan

    jerk_ep = _make_episode("jerk_1", seed=5)
    jerk_ep.actions[5, 0] = 4.0
    jerk_ep.actions[6, 0] = -4.0

    frozen_ep = _make_episode("frozen_1", seed=6, T=15)
    frozen_ep.images[:] = frozen_ep.images[0]

    blur_ep = _make_episode("blur_1", seed=7)
    blur_ep.images[:] = 128

    accepted, report = filter_episodes(
        [good, dup, fail, short, nan_ep, jerk_ep, frozen_ep, blur_ep],
        QCConfig(max_consecutive_frozen_frames=5),
    )
    assert [e.episode_id for e in accepted] == ["good_1"]
    counts = report["rejection_reason_counts"]
    assert counts["duplicate_episode"] == 1
    assert counts["unsuccessful_episode"] == 1
    assert counts["too_short"] == 1
    assert counts["non_finite_values"] == 1
    assert counts["action_jerk_spike"] == 1
    assert counts["frozen_video_frames"] >= 1
    assert counts["low_sharpness_blur"] == 1


def test_lerobot_export_and_validator(tmp_path) -> None:
    eps = [_make_episode("ep0", seed=10), _make_episode("ep1", seed=11)]
    out_dir = tmp_path / "lerobot_ds"
    manifest = export_lerobot_v21(eps, out_dir, fps=5, write_videos=False)
    assert manifest["total_episodes"] == 2
    assert manifest["total_frames"] == 24
    assert manifest["has_q01_q99"] is True

    check = validate_lerobot_dataset(out_dir, require_videos=False)
    assert check["valid"], check["errors"]

    # Corrupt norm_stats and ensure validator catches it
    ns = out_dir / "norm_stats.json"
    ns.write_text(ns.read_text().replace('"q99"', '"missing_q99"'))
    bad_check = validate_lerobot_dataset(out_dir, require_videos=False)
    assert not bad_check["valid"]
    assert any("missing_norm_stat" in e for e in bad_check["errors"])


def test_async_chunker_ensemble_and_underrun() -> None:
    ch = AsyncActionChunker(action_dim=3, replan_horizon=2, temporal_ensemble=True, ensemble_coeff=0.5)
    assert ch.needs_replan(0)
    a0, meta0 = ch.get_action(0)
    assert meta0["underrun"] is True
    assert np.allclose(a0, 0.0)

    ch.push_chunk(0, np.ones((4, 3), dtype=np.float32) * 1.0)
    a_t0, meta_t0 = ch.get_action(0)
    assert not meta_t0["underrun"]
    assert np.allclose(a_t0, 1.0)

    # Overlapping newer chunk -> weighted blend closer to 3.0 than 1.0
    ch.push_chunk(1, np.ones((4, 3), dtype=np.float32) * 3.0)
    a_t1, meta_t1 = ch.get_action(1)
    assert meta_t1["num_candidates"] == 2
    assert 2.0 < a_t1[0] < 3.0


def test_fault_injection_effects() -> None:
    img = _make_textured_video(1, seed=99, h=64, w=64)[0]
    inj = FaultInjector(
        FaultConfig(
            name="stress",
            obs_delay_steps=2,
            blur_kernel=5,
            occlusion_ratio=0.25,
            action_delay_steps=1,
            action_noise_std=0.05,
        )
    )
    out0 = inj.corrupt_rgb(img)
    assert out0.shape == img.shape and out0.dtype == np.uint8
    assert np.any(out0 == 0)  # occlusion patch applied
    act0 = inj.corrupt_action(np.array([0.5, 0.5, -1.0], dtype=np.float32))
    assert abs(float(act0[0])) < 0.25 and act0[-1] == -1.0  # first step delayed around 0 (+noise), gripper kept
    act1 = inj.corrupt_action(np.array([0.2, 0.2, 1.0], dtype=np.float32))
    assert 0.2 < act1[0] < 0.8  # delayed action 0.5 arrives with small noise


def test_protocol_roundtrip() -> None:
    rgb = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    state = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    req_raw = encode_infer_request(rgb, state, "pick carrot", "req-1", num_steps=4, seed=123)
    req = decode_infer_request(req_raw)
    assert req["request_id"] == "req-1"
    assert req["prompt"] == "pick carrot"
    assert np.array_equal(req["rgb"], rgb)
    assert np.allclose(req["state"], state)

    actions = np.ones((5, 7), dtype=np.float32) * 0.42
    res_raw = encode_infer_response("req-1", actions, infer_ms=18.5, num_steps_used=4)
    res = decode_infer_response(res_raw)
    assert res["error"] is None
    assert np.allclose(res["actions"], actions)
    assert res["num_steps_used"] == 4


def test_trajectory_store_and_failure_taxonomy(tmp_path) -> None:
    acts = np.ones((6, 7), dtype=np.float32) * 0.1
    rews = np.array([0, 0, 0, 0, 0, 1], dtype=np.float32)
    sts = np.zeros((6, 8), dtype=np.float32)
    save_episode_bundle(tmp_path, "ep0", "PutOnPlate", "put carrot", 42, acts, rews, sts, "success", True)
    meta, arrs = load_episode_bundle(tmp_path / "ep0.json")
    cmp_ok = compare_replay_arrays(arrs, sts, rews, True, meta["success"])
    assert cmp_ok["passed"]
    cmp_bad = compare_replay_arrays(arrs, sts + 0.1, rews, True, meta["success"])
    assert not cmp_bad["passed"]

    assert classify_episode_outcome(True, []) == "success"
    assert classify_episode_outcome(False, [{"is_src_obj_grasped": False, "reward": 0.0}]) == "grasp_miss"
    assert classify_episode_outcome(False, [{"is_src_obj_grasped": True, "reward": 0.5}, {"is_src_obj_grasped": False, "reward": 0.0}]) == "drop_or_slip"
    assert classify_episode_outcome(False, [{"moved_wrong_obj": True}]) == "wrong_target_or_misplace"
    s = summarize_outcomes(["success", "success", "grasp_miss", "drop_or_slip"])
    assert pytest.approx(s["success_rate"]) == 0.5


def test_lora_inject_train_and_exact_merge() -> None:
    torch = pytest.importorskip("torch")
    nn = torch.nn
    from embodied_pipeline.lora import count_parameters, inject_lora, merge_and_unload_lora

    class TinyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(16, 16, bias=False)
            self.down_proj = nn.Linear(16, 16, bias=True)

        def forward(self, x):
            return self.down_proj(torch.relu(self.q_proj(x)))

    model = TinyBlock()
    x = torch.randn(4, 16)
    y0 = model(x).detach()
    replaced = inject_lora(model, target_suffixes=("q_proj", "down_proj"), rank=4, alpha=8.0)
    assert len(replaced) == 2
    # Initially lora_b == 0 -> exact identity
    assert torch.allclose(model(x), y0, atol=1e-6)
    stats = count_parameters(model)
    assert stats["trainable"] == 2 * (4 * 16 + 16 * 4)

    # One gradient step changes output
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    loss = model(x).pow(2).mean()
    loss.backward()
    opt.step()
    y_lora = model(x).detach()
    assert not torch.allclose(y_lora, y0)

    # Merge preserves output exactly
    n_merged = merge_and_unload_lora(model)
    assert n_merged == 2
    y_merged = model(x).detach()
    assert torch.allclose(y_merged, y_lora, atol=1e-5)
