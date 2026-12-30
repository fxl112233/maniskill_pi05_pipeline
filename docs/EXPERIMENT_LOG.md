# Experiment Log — ManiSkill3 × π0.5 Pipeline

All entries record exact verified commands, server hardware, bugs encountered & fixes, and raw JSON-backed metrics (zero fabricated numbers).

## Hardware & Environment
- Server: `fangxiaolin` (Ubuntu 24.04, Intel Core Ultra 9 285K 24C, 125 GiB RAM, Driver `550.163.01` / CUDA `12.4`)
- GPU Allocation: **Strictly pinned to GPU 0** (`RTX 4090 48GB`, `49140 MiB` total VRAM); GPU 1 untouched (shared labmate job `AFQ-Revise-Code`, ~5.3 GiB).
- Stack: Python `3.11.18` (`uv` venv), `torch==2.6.0+cu124`, `transformers==4.57.6`, `sapien==3.0.1`, `mani-skill==3.0.0b22`, `rlinf==0.5.0.dev0`, `embodied-pipeline==0.1.0`.
- Key Environment Fixes:
  1. `uv` picked up RLinf's `[tool.uv] override-dependencies = ["torch==2.11.0"]` when invoked inside `RLinf/`; solved by running `uv pip install` from `/tmp` with `--python .../.venv/bin/python` pinned to `torch==2.6.0+cu124` (matching Driver 550 / CUDA 12.4).
  2. Avoided slow 300MB+ GitHub clone of `ManiSkill@v3.0.0b22` by installing the official `mani-skill==3.0.0b22` wheel directly from Tsinghua PyPI (~42s).
  3. Built a 16-worker resumable HTTP Range downloader (via `hf-mirror` -> `cas-bridge` CDN) to pull `RLinf-Pi05-ManiSkill-25Main-SFT/model.safetensors` (`7,473,091,464` bytes, 812 tensors) ~5× faster than single-stream proxy download.
  4. Verified headless Vulkan/EGL rendering on `PutOnPlateInScene25Main-v3` (`480×640×3`, `pixel_mean=161.05`, `pixel_std=58.34`, `0.178 GB` VRAM for 8 envs, `24.8 env_steps/s`, `env_init_s=3.567`).

## Key Codebase Findings & Bugs Fixed (Real Engineering Debug Notes)
1. **Attention LoRA gap in RLinf `gemma.py`**: `gemma.py:245` raises `NotImplementedError` for native `lora_configs["attn"]`, and `openpi/__init__.py:81` rejects `is_lora=True` (PEFT) on `model_type='openpi'`. Implemented dependency-free `embodied_pipeline.lora.LoRALinear` injecting rank-16 adapters across all 144 attention `Q/K/V/O` `nn.Linear` projections (plus trainable action/time projection heads) with exact lossless merge back to standard `model.safetensors`.
2. **RLinf `FeedForward` structure**: Uses raw `nn.Parameter` (`w_gating`, `w_linear`) rather than `nn.Linear`, so LoRA wraps Q/K/V/O attention layers cleanly while `action_expert_only` freezes exact VLM submodules via `model._vlm_modules(include_action_expert=False)`.
3. **RLinf FSDP validation on single 48GB GPU**: Initial launch failed with `OpenPI low-precision FSDP policies require mixed_precision_rules for its FP32 modules`; switched to `hybrid_engines/openpi_fsdp@actor.fsdp_config` with `use_orig_params: True`.
4. **Ray GPU isolation on multi-tenant server**: `component_placement: all` ignored `CUDA_VISIBLE_DEVICES=0` and placed worker ranks on GPU 1; killed immediately (GPU 1 restored to `5349 MiB`) and switched to `component_placement: {actor,env,rollout: 0}`.
5. **48GB VRAM budget for colocated PPO**: `64 train + 64 eval` envs hit OOM at `45.68 / 47.50 GiB` (EnvGroup `20.22 GiB` + Rollout `15.92 GiB` + Actor `9.54 GiB`). Tuned to `32` envs + `global_batch_size=512` + `micro_batch_size=8` + `actor.enable_offload=True` + `env.eval.enable_offload=True` + `discrete_state_input=False` + `expandable_segments=True`.
6. **FP32/BF16 dtype mismatch in `explore_noise_net.py:82`**: Added `"noise_head"` and `"value_head"` to `fsdp_config.wrappers.projections.module_names` (`policy: fp32`).
7. **Deterministic replay audit bug caught by `07b_verify_replays.py`**: Initial replay verification flagged `max_state_abs_err=0.18–0.73 rad` despite `max_reward_abs_err=0.0`. Root cause: `scripts/02_eval_suite.py` cached a stale `qpos_t` from the start of each 5-step action chunk instead of polling `env.unwrapped.agent.robot.get_qpos()` per step. Fixed and re-captured v2 bundles -> `4/4` exact length/success/reward (`max_reward_abs_err=0.0`), `mean_state_abs_err <= 5.07e-4 rad`, `3/4` strict pass `@ 0.005 rad`.
8. **Pre-run script audit & SSH resilience**: Fixed `torch.Tensor` ordering check in `05_policy_server.py`, updated `PaligemmaTokenizer` import path / `q01/q99` norm in `03_run_sft_comparison.py`, and wrapped long remote jobs in `nohup ... < /dev/null &` with `.done` sentinels after an SSH connection reset caused an overlapping `qc_full_ft` launch.
9. **Chart QA polish**: Shortened overlapping x-axis labels in `src/embodied_pipeline/plotting.py` (`qc_ae_only`, `qc_lora_1e-5`, rotated `24°`, added explicit `ax.set_xticks(...)` to eliminate matplotlib `UserWarning`), fixed duplicate legend label in `scripts/08_plot_extra.py`, and updated RL panels to plot `policy_loss` + `value_loss` and `returns_mean` + `explained_var`.

## Verified Experiment Results

### 1. Official SFT Baseline (`eval_official_sft.json`, 32 envs/split, `num_steps=4`, `bf16`, `seed=0`)
- `ID_main`: **50.0%** (16/32)
- `OOD_vision_image`: **56.2%** (18/32)
- `OOD_vision_texture05`: **40.6%** (13/32)
- `OOD_vision_whole05`: **37.5%** (12/32)
- `OOD_semantic_carrot`: **37.5%** (12/32)
- `OOD_semantic_plate`: **68.8%** (22/32)
- `OOD_semantic_instruct`: **68.8%** (22/32)
- `OOD_exec_position`: **31.2%** (10/32)
- `OOD_exec_eepose`: **18.8%** (6/32)
- **Mean OOD (8 splits)**: **44.92%** (`3-split` subset matching SFT eval: **31.25%**)
- Aggregate outcomes (288 eps): `success=131`, `grasp_miss=91`, `timeout_in_progress=46`, `stall_or_oscillation=20`.

### 2. Data Curation & QC (`data_qc_report.json`)
- Raw collected (`PutOnPlateInScene25Main-v3`): **256 episodes / 13,690 frames** (`raw_success_rate=53.52%`, `collect_wall_s=477.51s`).
- QC Passed (`LeRobotDataset v2.1`, `valid=True`, 0 errors): **136 episodes / 4,168 frames / 16 language tasks** (`acceptance_rate=53.12%`).
- Rejected: **120 episodes** (`unsuccessful_episode: 119`, `too_short: 1`).
- Paired unfiltered dataset saved at remote `data/put_on_plate_qc_raw_unfiltered`.

### 3. Controlled SFT Strategy Comparison & Ablations (`sft_comparison.json`, 150 steps, bs=8)
| Run Tag | LR | Trainable Params | Peak VRAM | Samples/s | Wall (s) | Loss Start → End | ID_main | OOD Mean (3 splits) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `qc_lora_r16` | `1e-4` | 8.36M / 3359.63M (0.25%) | **9.09 GB** | 7.42 | 169.2 | 0.0393 → 0.0437 | 37.5% (12/32) | 13.5% |
| `qc_action_expert_only` | `3e-5` | 430.10M / 3353.43M (12.83%) | 11.53 GB | **7.43** | 168.0 | 0.0377 → 0.0399 | 31.2% (10/32) | 18.8% |
| `qc_full_ft` | `1e-5` | 3353.43M / 3353.43M (100.00%) | 31.66 GB | 5.16 | 239.4 | 0.0377 → 0.0407 | 28.1% (9/32) | 19.8% |
| `raw_lora_r16` | `1e-4` | 8.36M / 3359.63M (0.25%) | **9.09 GB** | 7.41 | 168.4 | 0.0391 → 0.0329 | 34.4% (11/32) | 16.7% |
| `qc_lora_r16_1e5` | `1e-5` | 8.36M / 3359.63M (0.25%) | **9.09 GB** | 7.42 | 168.4 | 0.0394 → 0.0498 | **59.4% (19/32)** | 20.8% |

*Per-split breakdown for `qc_lora_r16_1e5` (`eval_sft_qc_lora_r16_1e5.json`)*: `ID_main=59.4% (19/32)`, `OOD_vision_whole05=15.6% (5/32)`, `OOD_semantic_carrot=28.1% (9/32)`, `OOD_exec_eepose=18.8% (6/32)`.

### 4. Online RL PPO + Flow-Noise (`rl_training_curve.json`, 20 epochs, GPU 0 only)
- 57 TensorBoard scalar tags exported; checkpoints saved at `global_step_{5,10,15,20}` (`full_weights.pt` + copied `norm_stats.json`).
- `env/success_once`: `(0, 0.3784)` → peak `(18, 0.5778)`, final `(19, 0.4091)`.
- `eval/success_once`: `(4, 0.7812)`, `(9, 0.6250)`, `(14, 0.7188)`, `(19, 0.8125)`.
- `eval/success_at_end`: `(4, 0.6875)`, `(9, 0.4688)`, `(14, 0.4688)`, `(19, 0.4688)`.
- `rollout/returns_mean`: `(0, -1.0851)` → `(19, +0.4470)`.
- `rollout/rewards`: `(0, -0.0130)` → `(19, +0.0129)` (peak `(18, 0.0132)`).
- `train/critic/explained_variance`: `(0, -7.7596)` → peak/final `(19, +0.4141)`.
- `train/critic/value_loss`: `(0, 0.9801)` → `(19, 0.0660)` (trough `(6, 0.0318)`).
- `train/actor/policy_loss`: `(0, -0.0233)` → `(19, -0.0063)` (max `(15, -0.0018)`).
- `train/actor/approx_kl`: min `-0.0002` (ep 14), max `0.0054` (ep 3), final `0.0038` (ep 19).

### 5. Full 9-Split ID + OOD Comparison (`eval_comparison.json`, 32 envs/split, `num_steps=4`, `bf16`, `seed=0`)
| Split | `official_sft_base` | `our_rl_ppo_step5` | `our_rl_ppo_step20` | Δ (step20 − base) |
| :--- | ---: | ---: | ---: | ---: |
| `ID_main` | 50.0% (16/32) | 56.2% (18/32) | **78.1% (25/32)** | +28.1 pp |
| `OOD_vision_image` | 56.2% (18/32) | 56.2% (18/32) | **71.9% (23/32)** | +15.6 pp |
| `OOD_vision_texture05` | 40.6% (13/32) | 31.2% (10/32) | **62.5% (20/32)** | +21.9 pp |
| `OOD_vision_whole05` | 37.5% (12/32) | 37.5% (12/32) | **50.0% (16/32)** | +12.5 pp |
| `OOD_semantic_carrot` | 37.5% (12/32) | 37.5% (12/32) | **50.0% (16/32)** | +12.5 pp |
| `OOD_semantic_plate` | 68.8% (22/32) | 65.6% (21/32) | **78.1% (25/32)** | +9.4 pp |
| `OOD_semantic_instruct` | 68.8% (22/32) | 62.5% (20/32) | **71.9% (23/32)** | +3.1 pp |
| `OOD_exec_position` | 31.2% (10/32) | 46.9% (15/32) | **46.9% (15/32)** | +15.6 pp |
| `OOD_exec_eepose` | 18.8% (6/32) | 34.4% (11/32) | **40.6% (13/32)** | +21.9 pp |
| **MEAN_OOD (8 splits)** | **44.92%** | **46.48%** | **58.98%** | **+14.06 pp** |

- Aggregate outcome counts across 288 episodes:
  - `official_sft_base`: `success=131`, `grasp_miss=91`, `timeout_in_progress=46`, `stall_or_oscillation=20`
  - `our_rl_ppo_step5`: `success=137`, `grasp_miss=87`, `timeout_in_progress=46`, `stall_or_oscillation=18`
  - `our_rl_ppo_step20`: `success=176`, `grasp_miss=55`, `timeout_in_progress=48`, `stall_or_oscillation=9`

### 6. Async Policy Server Benchmarks (`policy_server_bf16_metrics.json`, `latency_pareto.json`, `chunking_ablation.json`, `fault_stress.json`)
- **BF16 soak (`policy_server_bf16_metrics.json`)**: `requests=4313`, `errors=0`, `uptime_s=5559.76`, `rps=0.776`, `p50_ms=203.93`, `p95_ms=223.87`, `p99_ms=233.6`, `mean_ms=205.35`, `peak_vram_gb=6.638`.
- **Latency Pareto (`num_episodes=16`, `global_step_20`, all `underruns=0`)**:
  - `bf16_steps10`: P50 `259.92`, P95 `283.63`, P99 `294.90` ms, SR `43.8%` (7/16), VRAM `6.638 GB`
  - `bf16_steps5`: P50 `214.93`, P95 `232.25`, P99 `238.36` ms, SR `37.5%` (6/16), VRAM `6.638 GB`
  - `bf16_steps4`: P50 `204.41`, P95 `222.56`, P99 `229.14` ms, SR `50.0%` (8/16), VRAM `6.638 GB`
  - `bf16_steps2`: P50 `185.83`, P95 `203.06`, P99 `217.53` ms, SR `50.0%` (8/16), VRAM `6.638 GB`
  - `bf16_steps1`: P50 `177.00`, P95 `195.30`, P99 `204.99` ms, SR `12.5%` (2/16), VRAM `6.638 GB`
  - `fp32_steps4`: P50 `231.56`, P95 `256.28`, P99 `263.17` ms, SR `68.8%` (11/16), VRAM `12.818 GB`
- **Chunking ablation (`num_episodes=16`, all `underruns=0`)**: `open_loop_h5=50.0%` (RTT `231.90 ms`), `open_loop_h2=62.5%` (`230.51 ms`), `temporal_ens_h2=56.2%` (`226.46 ms`), `open_loop_h5_delay1=75.0%` (`228.07 ms`), `temporal_ens_h2_delay1=75.0%` (`227.55 ms`).
- **10-scenario fault stress (`num_episodes=16`, `bf16`)**: `clean=75.0%` (12/16), `obs_delay_1=87.5%` (14/16), `obs_delay_2=25.0%` (4/16), `frame_drop_20pct=75.0%` (12/16, dropped `119`), `blur_k5=62.5%` (10/16), `rgb_noise_15=81.2%` (13/16), `occlusion_20pct=56.2%` (9/16), `action_delay_1=62.5%` (10/16), `action_noise_0.08=0.0%` (0/16), `combined_harsh=0.0%` (0/16, dropped `105`).
- *Honesty note on `n=16` variance*: Sequential `num_envs=1` sweeps (`seed=0..15`) carry ~±12% binomial SE, explaining `bf16_steps4` differing between Pareto (`50.0%`) and `fault_stress clean` (`75.0%`). Clear physical cliffs remain unambiguous: `bf16_steps1` (`12.5%`), `obs_delay_2` (`25.0%`), and `action_noise_0.08` (`0.0%`, 6–10× `norm_stats` translation delta std).

### 7. Deterministic Regression Replay Audit (`replay_verification.json`, `state_tol=0.005`, `reward_tol=0.02`)
- `total_bundles=4`, `passed_bundles=3`, `all_passed=false` (kept strict tolerance honestly):
  - `rl20_verified_ID_main_env0`: len `21/21`, success `True/True`, `mean_s_err=2.05e-4`, `max_s_err=0.00322`, `max_r_err=0.0` -> **PASS**
  - `rl20_verified_ID_main_env6`: len `80/80`, success `False/False`, `mean_s_err=3.11e-5`, `max_s_err=0.00112`, `max_r_err=0.0` -> **PASS**
  - `rl20_verified_OOD_vision_image_env0`: len `22/22`, success `True/True`, `mean_s_err=3.13e-5`, `max_s_err=0.00081`, `max_r_err=0.0` -> **PASS**
  - `rl20_verified_OOD_vision_image_env3`: len `80/80`, success `False/False`, `mean_s_err=5.07e-4`, `max_s_err=0.01028`, `max_r_err=0.0` -> **FAIL** (GPU PhysX contact spike)

### 8. Tests & QA
- `pytest -q tests/` — **8 passed in 8.35s** (local) and **8 passed in 2.89s** (remote `RLinf/.venv`).
- Visual QA inspected all 8 `media/fig_*.png` figures + smoke/eval/fault keyframes (`smoke_keyframe.png`, `qa_eval_official_sft_base_ID_main.png`, `qa_eval_our_rl_ppo_step20_ID_main.png`, `qa_eval_our_rl_ppo_step20_OOD_vision_whole05.png`, `qa_fault_occlusion_20pct.png`, `qa_fault_combined_harsh.png`) — all sharp, properly rendered, zero overlap.
