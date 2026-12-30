# ManiSkill3 × π0.5 具身策略全栈工程管线 (`maniskill_pi05_pipeline`)

面向具身智能**工程落地 / 数据治理 / 仿真评测 / 策略部署**方向的端到端开源作品集项目：在单张 **48GB RTX 4090**（魔改显存）上基于 **ManiSkill3 + RLinf v0.5** 打通 **Data QC (`LeRobotDataset v2.1`) → 受控 SFT 策略对比（LoRA / Action-Expert / Full FT 3.35B）→ 在线 RL 精调（PPO + Flow-Noise）→ 9-Split ID/OOD 评测 → 异步 Policy Server (`FastAPI + Binary MsgPack WebSocket`) → 延迟-成功率 Pareto / 分块消融 / 10 场景硬件故障注入压测 → 确定性轨迹回归回放审计** 完整闭环。

> 所有数值均来自 `results/*.json` 原始实验记录，无估算或美化；失败/退化/方差与真实 Debug 过程如实披露。

## 核心亮点与量化结果一览

- **单卡 48GB 解锁 3.35B `π0.5` 全参微调与单卡共置 PPO**：`qc_full_ft`（3353.43M 全参）峰值显存 `31.66 GB`（24GB 消费卡会 OOM）；`RLinf` PPO + Flow-Noise 20 epoch 单卡共置运行（严格绑定 `GPU 0`，多租户 `GPU 1` 零占用）。
- **Online RL 全面超越官方 SFT Baseline（9/9 Split 全胜，零 OOD 遗忘）**：在 `PutOnPlateInScene25` 9 个评估切分（每切分 32 envs，共 288 episodes）上：
  - `ID_main`：`50.0%` (16/32) → **`78.1%` (25/32)** (**+28.1 pp**)
  - `MEAN_OOD` (8 splits)：`44.9%` (`44.92%`) → **`59.0%` (`58.98%`)** (**+14.1 pp**)
  - 故障归因（288 eps 汇总）：`grasp_miss` 从 `91` 降至 **`55` (-39.6%)**，`stall_or_oscillation` 从 `20` 降至 **`9` (-55.0%)**。
- **异步 Policy Server 长稳压测**：`FastAPI + MsgPack WebSocket` 持续服务 **4,313 次请求、0 错误**（运行时长 `5,559.76 s` ≈ 92.7 min，`P50 = 203.93 ms`、`P95 = 223.87 ms`、`P99 = 233.60 ms`，`bf16` 峰值显存 `6.638 GB`）。
- **确定性回归回放捕获真实数据记录 Bug**：自研 `07b_verify_replays.py` 审计工具抓出 `02_eval_suite.py` 在 5 步 action chunk 中缓存过期 `qpos_t` 的缺陷；修复后 4/4 bundle 实现 **长度/成败/奖励误差 `0.0` 全精确复现**（`mean_state_abs_err` ≤ `5.07e-4 rad`，`3/4` 通过严格 `0.005 rad` 阈值，1 例 GPU PhysX 接触毛刺 `0.0103 rad` 如实保留）。

## 系统架构

```mermaid
flowchart LR
    A["ManiSkill3 GPU 仿真\nPutOnPlateInScene25Main-v3"] --> B["01_collect_and_curate.py\nTeacher 采样 + QC 清洗 + SHA-256 去重"]
    B --> C["LeRobotDataset v2.1\n136 eps / 4,168 frames / q01-q99 norm_stats"]
    C --> D["03_run_sft_comparison.py\nLoRA r=16 / Action-Expert / Full FT 3.35B"]
    A --> E["04_run_rl_finetune.py\nRLinf PPO + Flow-Noise (20 epochs, GPU 0)"]
    E --> F["02_eval_suite.py\n9-Split ID+OOD 评测 + 自动 Bad-Case 归因"]
    D --> F
    E --> G["05_policy_server.py\nFastAPI + Binary MsgPack WebSocket"]
    G --> H["06_benchmark_and_faults.py\nPareto / 分块消融 / 10 场景故障注入压测"]
    F --> I["07b_verify_replays.py & 07_replay_and_report.py\n确定性回归回放审计 + HTML 报告"]
    H --> I
```

## 目录结构

```text
maniskill_pi05_pipeline/
├── configs/
│   ├── eval_suite.yaml                # 9-Split ID/OOD 评测切分定义
│   └── rl_maniskill_pi05_48gb.yaml    # 单卡 48GB RLinf PPO + Flow-Noise 配置
├── src/embodied_pipeline/
│   ├── adapter.py                     # 环境观测/动作适配封装
│   ├── data_qc.py                     # 轨迹清洗、模糊/卡死/抖动检测与 SHA-256 指纹去重
│   ├── lerobot_export.py              # LeRobotDataset v2.1 导出与 Schema 校验器
│   ├── lora.py                        # 零外部依赖 Q/K/V/O LoRA 注入与无损合并
│   ├── failure_analysis.py            # 自动 Bad-Case 归因分类器
│   ├── protocol.py                    # 二进制 MsgPack WebSocket 协议定义
│   ├── async_chunker.py               # 异步动作分块缓冲与时间集成 (Temporal Ensembling)
│   ├── fault_injection.py             # 延迟/丢帧/模糊/噪声/遮挡/动作扰动注入器
│   ├── trajectory_store.py            # 确定性回归回放 Bundle 存取与逐帧校验
│   └── plotting.py                    # strictly JSON-backed 可视化绘图库
├── scripts/
│   ├── 00_env_smoke_test.py           # GPU + EGL 无头渲染冒烟测试
│   ├── 01_collect_and_curate.py       # 采样、清洗、导出配对 QC/Raw 数据集
│   ├── 02_eval_suite.py               # 9-Split ID/OOD 并行评测与回放录制
│   ├── 03_run_sft_comparison.py       # 5 组受控 SFT 策略与消融实验
│   ├── 04_run_rl_finetune.py          # RLinf PPO + Flow-Noise 启动与指标提取
│   ├── 05_policy_server.py            # FastAPI + MsgPack WebSocket 推理服务
│   ├── 06_benchmark_and_faults.py     # Pareto / 分块消融 / 故障注入压测客户端
│   ├── 07b_verify_replays.py          # 独立进程确定性回归回放校验
│   ├── 07_replay_and_report.py        # 汇总图表与独立 report.html 生成
│   ├── 08_plot_extra.py               # RL 曲线、QC 消融与分块消融附加图
│   └── run_all.sh                     # 端到端基础流程编排脚本
├── tests/test_pipeline.py             # 8 个核心模块单测与集成测试 (pytest)
├── docs/EXPERIMENT_LOG.md             # 完整实验台账与真实 Debug 记录
├── media/                             # 实验图表 (fig_*.png)、QA 关键帧与 rollout MP4
└── results/                           # 全部原始 JSON 结果与独立 report.html
```

## 实验环境与复现

- **硬件与系统**：Ubuntu 24.04、Intel Core Ultra 9 285K (24C)、125 GiB RAM、Driver `550.163.01` / CUDA `12.4`、单张 `RTX 4090 (47.5 GB)`（通过 `CUDA_VISIBLE_DEVICES=0` 与 `cluster.component_placement: {actor,env,rollout: 0}` 严格锁定 GPU 0）。
- **核心依赖**：Python `3.11.18`、`torch==2.6.0+cu124`、`transformers==4.57.6`、`sapien==3.0.1`、`mani-skill==3.0.0b22`、`rlinf==0.5.0.dev0`、`embodied-pipeline==0.1.0`。
- **基座模型**：`RLinf/RLinf-Pi05-ManiSkill-25Main-SFT`（`model.safetensors`，7,473,091,464 B，812 tensors + `q01/q99` `norm_stats.json`）。

```bash
# 0. 环境冒烟测试与单元测试
bash scripts/run_all.sh

# 1. 数据采集与 QC 清洗 (导出 LeRobotDataset v2.1 配对 QC / Raw 数据集)
python scripts/01_collect_and_curate.py

# 2. 受控 SFT 对比与消融 (LoRA / Action-Expert / Full FT / Data-Centric / LR)
python scripts/03_run_sft_comparison.py

# 3. 在线 RL 后训练 (RLinf PPO + Flow-Noise, 单卡 48GB)
python scripts/04_run_rl_finetune.py --config configs/rl_maniskill_pi05_48gb.yaml

# 4. 异步策略服务与压测
python scripts/05_policy_server.py --model-path <ckpt_dir> --port 18089 --precision bf16
python scripts/06_benchmark_and_faults.py --ws-url ws://127.0.0.1:18089/ws/infer

# 5. 确定性回放审计与 HTML 报告生成
python scripts/07b_verify_replays.py
python scripts/07_replay_and_report.py .
python scripts/08_plot_extra.py .
```

## 实验结果（全部源自 `results/*.json`）

### 1. 环境冒烟测试 (`results/env_smoke_test.json`)
- 任务 `PutOnPlateInScene25Main-v3`，8 个并行环境 × 25 步无头 EGL 渲染：初始化 `3.567 s`，吞吐 `24.8 env_steps/s`，帧尺寸 `[480, 640, 3]`，像素统计 `mean=161.05, std=58.34`，峰值显存 `0.178 GB`。

### 2. 数据治理与 QC 管线 (`results/data_qc_report.json`)
- 在 `PutOnPlateInScene25Main-v3` 采集 **256 条原始轨迹**（`13,690` 帧，原始成功率 `53.5%`，耗时 `477.51 s`）。
- 经过 `data_qc.py`（成功率过滤、长度/动作幅值/Jerk/冻结帧/模糊方差/卡死比例检测、SHA-256 指纹去重）后：保留 **`136` 条轨迹 / `4,168` 帧 / `16` 条语言指令**（接收率 `53.1%`），剔除 `120` 条（`unsuccessful_episode: 119`、`too_short: 1`）。
- 导出 `LeRobotDataset v2.1` 并通过 Schema 校验器检查（`valid: true, errors: []`），同时保存配对 `put_on_plate_qc_raw_unfiltered` 供 Data-Centric 消融。

![Data QC 与 LoRA 消融](media/fig_data_qc_ablation.png)

### 3. 受控 SFT 策略对比与消融 (`results/sft_comparison.json`, 150 steps, bs=8)

| 策略 / 实验名 | 学习率 | 可训练参数 | 峰值显存 | 吞吐 (samples/s) | 耗时 (s) | Loss 起→终 | `ID_main` | 3-Split OOD 均值 |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `official_sft_base` (参考) | — | — | — | — | — | — | 50.0% (16/32) | 31.25% |
| `qc_lora_r16` | `1e-4` | 8.36M / 3359.63M (0.25%) | **9.09 GB** | 7.42 | 169.2 | 0.0393 → 0.0437 | 37.5% (12/32) | 13.5% |
| `qc_action_expert_only` | `3e-5` | 430.10M / 3353.43M (12.83%) | 11.53 GB | **7.43** | 168.0 | 0.0377 → 0.0399 | 31.2% (10/32) | 18.8% |
| `qc_full_ft` | `1e-5` | 3353.43M / 3353.43M (100.00%) | 31.66 GB | 5.16 | 239.4 | 0.0377 → 0.0407 | 28.1% (9/32) | 19.8% |
| `raw_lora_r16` | `1e-4` | 8.36M / 3359.63M (0.25%) | **9.09 GB** | 7.41 | 168.4 | 0.0391 → 0.0329 | 34.4% (11/32) | 16.7% |
| `qc_lora_r16_1e5` | `1e-5` | 8.36M / 3359.63M (0.25%) | **9.09 GB** | 7.42 | 168.4 | 0.0394 → 0.0498 | **59.4% (19/32)** | 20.8% |

> **关键发现**：在已经收敛的 `π0.5` SFT 模型上继续做激进 SFT（`1e-4`）会破坏原有轨迹稳定性；QC 清洗 + 温和学习率 `qc_lora_r16_1e5` 将 `ID_main` 提升至 `59.4%`（+9.4 pp），但 3-split OOD 均值仍从基线 `31.25%` 降至 `20.8%`——直接印证了**离线继续 SFT 的 OOD 遗忘困境**，从而引出下一阶段 **Online RL（PPO + Flow-Noise）**。

![SFT 显存与吞吐效率对比](media/fig_sft_efficiency.png)

### 4. 在线 RL 后训练（PPO + Flow-Noise，20 Epochs）与 9-Split ID/OOD 对比

训练指标（`results/rl_training_curve.json`，57 个标量 tag，单卡 GPU 0 共置 32 train envs + 32 eval envs）：
- `env/success_once`：`0.3784` (ep 0) → 峰值 **`0.5778`** (ep 18)，末轮 `0.4091` (ep 19)
- `eval/success_once`：step 5 `0.7812` → step 10 `0.6250` → step 15 `0.7188` → step 20 **`0.8125`**
- `rollout/returns_mean`：`-1.0851` → **`+0.4470`**；`rollout/rewards`：`-0.0130` → **`+0.0129`**
- `train/critic/explained_variance`：`-7.7596` → **`+0.4141`**（ep 19 达到峰值）；`train/critic/value_loss`：`0.9801` → **`0.0660`**（最低 `0.0318` ep 6）
- `train/actor/approx_kl`：全周期稳定在 `-0.0002` ~ `0.0054` 之间。

![RL 训练曲线](media/fig_rl_curve.png)

9-Split ID + OOD 闭环评测对比（`results/eval_comparison.json`，每切分 `32` envs，`num_steps=4`，`bf16`，`seed=0`）：

| 评测切分 | `official_sft_base` | `our_rl_ppo_step5` | **`our_rl_ppo_step20`** | 相比 Baseline |
| :--- | ---: | ---: | ---: | ---: |
| `ID_main` | 50.0% (16/32) | 56.2% (18/32) | **78.1% (25/32)** | **+28.1 pp** |
| `OOD_vision_image` | 56.2% (18/32) | 56.2% (18/32) | **71.9% (23/32)** | +15.6 pp |
| `OOD_vision_texture05` | 40.6% (13/32) | 31.2% (10/32) | **62.5% (20/32)** | +21.9 pp |
| `OOD_vision_whole05` | 37.5% (12/32) | 37.5% (12/32) | **50.0% (16/32)** | +12.5 pp |
| `OOD_semantic_carrot` | 37.5% (12/32) | 37.5% (12/32) | **50.0% (16/32)** | +12.5 pp |
| `OOD_semantic_plate` | 68.8% (22/32) | 65.6% (21/32) | **78.1% (25/32)** | +9.4 pp |
| `OOD_semantic_instruct` | 68.8% (22/32) | 62.5% (20/32) | **71.9% (23/32)** | +3.1 pp |
| `OOD_exec_position` | 31.2% (10/32) | 46.9% (15/32) | **46.9% (15/32)** | +15.6 pp |
| `OOD_exec_eepose` | 18.8% (6/32) | 34.4% (11/32) | **40.6% (13/32)** | +21.9 pp |
| **MEAN_OOD (8 splits)** | **44.92%** | **46.48%** | **58.98%** | **+14.06 pp** |

跨 9 切分（288 eps）自动故障归因汇总：
- `official_sft_base`：`success=131`, `grasp_miss=91`, `timeout_in_progress=46`, `stall_or_oscillation=20`
- `our_rl_ppo_step5`：`success=137`, `grasp_miss=87`, `timeout_in_progress=46`, `stall_or_oscillation=18`
- `our_rl_ppo_step20`：**`success=176`**, **`grasp_miss=55`**, `timeout_in_progress=48`, **`stall_or_oscillation=9`**

![ID vs OOD 成功率对比](media/fig_eval_id_ood.png)
![故障归因分布](media/fig_failure_breakdown.png)

### 5. 异步 Policy Server 压测：Pareto、分块消融与 10 场景故障注入

**延迟-成功率 Pareto**（`results/latency_pareto.json`，`global_step_20`，`num_episodes=16`，`underruns=0`）：

| 配置 | Flow Steps | P50 (ms) | P95 (ms) | P99 (ms) | RTT 均值 (ms) | 成功率 | 峰值显存 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16_steps10` | 10 | 259.92 | 283.63 | 294.90 | 286.92 | 43.8% (7/16) | 6.638 GB |
| `bf16_steps5` | 5 | 214.93 | 232.25 | 238.36 | 238.49 | 37.5% (6/16) | 6.638 GB |
| `bf16_steps4` | 4 | 204.41 | 222.56 | 229.14 | 228.56 | 50.0% (8/16) | 6.638 GB |
| `bf16_steps2` | 2 | 185.83 | 203.06 | 217.53 | 210.55 | 50.0% (8/16) | 6.638 GB |
| `bf16_steps1` | 1 | 177.00 | 195.30 | 204.99 | 201.50 | 12.5% (2/16) | 6.638 GB |
| `fp32_steps4` | 4 | 231.56 | 256.28 | 263.17 | 258.22 | **68.8% (11/16)** | 12.818 GB |

*耗时分解*：线性拟合约为 `T(k) ≈ 168 + 9.2·k ms`——VLM 前缀编码占固定开销（~168 ms），每步 Flow Matching 去噪仅 ~9–10 ms；`steps=1` 崩溃至 `12.5%`，`steps=2–4` 为延迟/成功率甜点。

**分块策略消融**（`results/chunking_ablation.json`，`num_episodes=16`，全部 `underruns=0`）：
- `open_loop_h5`：`50.0%` (8/16)，RTT `231.90 ms`
- `open_loop_h2`：`62.5%` (10/16)，RTT `230.51 ms`
- `temporal_ens_h2`：`56.2%` (9/16)，RTT `226.46 ms`
- `open_loop_h5_delay1`：`75.0%` (12/16)，RTT `228.07 ms`
- `temporal_ens_h2_delay1`：`75.0%` (12/16)，RTT `227.55 ms`

**10 场景硬件故障注入压测**（`results/fault_stress.json`，`bf16`，每场景 `16` eps）：

| 故障场景 | 成功率 | P50 / P95 (ms) | 丢帧数 | 物理/系统解读 |
| :--- | ---: | :---: | ---: | :--- |
| `clean` | 75.0% (12/16) | 204.54 / 224.90 | 0 | 基准 |
| `obs_delay_1` | 87.5% (14/16) | 206.36 / 229.66 | 0 | 1 帧观测延迟尚可容忍（小样本波动） |
| `obs_delay_2` | **25.0% (4/16)** | 204.34 / 223.23 | 0 | 2 帧延迟（~400ms）出现陡崖崩塌 |
| `frame_drop_20pct` | 75.0% (12/16) | 203.64 / 223.08 | 119 | 丢帧缓冲保持稳定，0 underrun |
| `blur_k5` | 62.5% (10/16) | 201.23 / 223.45 | 0 | 轻度运动模糊温和退化 |
| `rgb_noise_15` | 81.2% (13/16) | 200.64 / 221.37 | 0 | 对像素高斯噪声较鲁棒 |
| `occlusion_20pct` | 56.2% (9/16) | 201.52 / 218.25 | 0 | 局部矩形遮挡显著影响定位抓取 |
| `action_delay_1` | 62.5% (10/16) | 204.26 / 220.81 | 0 | 执行侧 1 步滞后带来 ~12.5pp 下降 |
| `action_noise_0.08` | **0.0% (0/16)** | 205.63 / 225.76 | 0 | 平移 delta 标准差仅 `0.0077–0.0125`，噪声达 6–10× 控制量级 |
| `combined_harsh` | **0.0% (0/16)** | 205.36 / 225.39 | 105 | 复合恶劣工况触发全面失效 |

![延迟-成功率 Pareto](media/fig_latency_pareto.png)
![分块消融](media/fig_chunking_ablation.png)
![硬件故障注入鲁棒性](media/fig_fault_robustness.png)

> **关于样本量方差的诚实说明**：`Policy Server` 串行测试采用 `num_envs=1` 顺序 seed (`0..15`, `n=16`)，单组标准误约 ±12%（如 `bf16_steps4` 在 Pareto 轮为 `50.0%`、在 `fault_stress` `clean` 轮为 `75.0%`，而并行 `num_envs=32` 的 `02_eval_suite.py` 为 `78.1%`）；因此 `obs_delay_1` (87.5%)、`rgb_noise_15` (81.2%) 高于 `clean` (75.0%) 属 `n=16` 统计波动，而 **`obs_delay_2` (25.0%)、`bf16_steps1` (12.5%)、`action_noise_0.08` (0.0%)** 为显著且具备物理机制解释的性能陡崖。

### 6. 确定性轨迹回归回放审计 (`results/replay_verification.json`)

| Episode Bundle | 录制/回放步数 | 成败一致 | `mean_state_abs_err` (rad) | `max_state_abs_err` (rad) | `max_reward_abs_err` | 严格阈值 (`0.005 rad`) |
| :--- | :---: | :---: | ---: | ---: | ---: | :---: |
| `rl20_verified_ID_main_env0` | 21 / 21 | `True == True` | `2.05e-4` | `0.00322` | `0.0` | PASS |
| `rl20_verified_ID_main_env6` | 80 / 80 | `False == False` | `3.11e-5` | `0.00112` | `0.0` | PASS |
| `rl20_verified_OOD_vision_image_env0` | 22 / 22 | `True == True` | `3.13e-5` | `0.00081` | `0.0` | PASS |
| `rl20_verified_OOD_vision_image_env3` | 80 / 80 | `False == False` | `5.07e-4` | `0.01028` | `0.0` | FAIL (PhysX 接触尖峰) |

*我们拒绝下调容差刷绿灯*：该工具在初版运行中直接抓出了 `02_eval_suite.py` 缓存过期 `qpos_t` 的真实 Bug（修复前 `max_state_abs_err` 达 `0.18–0.73 rad`）；修复后 4/4 奖励与成败 100% 精确一致，唯一超限为 GPU PhysX 接触 solver 非确定性尖峰。

## 可视化展示与 QA 关键帧

- 交互式汇总报告：[`results/report.html`](results/report.html)
- 关键视频（均经关键帧视觉 QA 确认渲染清晰、无黑屏/错位）：
  - [`media/eval_official_sft_base_ID_main.mp4`](media/eval_official_sft_base_ID_main.mp4)
  - [`media/eval_our_rl_ppo_step20_ID_main.mp4`](media/eval_our_rl_ppo_step20_ID_main.mp4)
  - [`media/eval_our_rl_ppo_step20_OOD_vision_whole05.mp4`](media/eval_our_rl_ppo_step20_OOD_vision_whole05.mp4)
  - [`media/eval_our_rl_ppo_step20_OOD_exec_eepose.mp4`](media/eval_our_rl_ppo_step20_OOD_exec_eepose.mp4)
  - [`media/fault_occlusion_20pct.mp4`](media/fault_occlusion_20pct.mp4) / [`media/fault_combined_harsh.mp4`](media/fault_combined_harsh.mp4)

![RL Step 20 ID_main 关键帧](media/qa_eval_our_rl_ppo_step20_ID_main.png)
![RL Step 20 OOD Vision Whole 关键帧](media/qa_eval_our_rl_ppo_step20_OOD_vision_whole05.png)
![20% 遮挡故障注入关键帧](media/qa_fault_occlusion_20pct.png)

## 真实工程 Debug 记录（详见 [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md)）

1. **绕开 RLinf `gemma.py` LoRA 未实现**：源码 `gemma.py:245` 抛出 `NotImplementedError`，且 `openpi/__init__.py:81` 拒绝 PEFT `is_lora=True`；自研零依赖 `embodied_pipeline.lora.LoRALinear` 覆盖全部 144 个 Q/K/V/O 投影并支持无损合并。
2. **多租户 GPU 严格隔离**：Ray 默认 `component_placement: all` 忽略 `CUDA_VISIBLE_DEVICES=0` 误占 GPU 1，立即终止并改用 `component_placement: {actor,env,rollout: 0}`。
3. **48GB 单卡共置 OOM 调优**：64 env 共置触顶 `45.68 / 47.50 GiB`，通过 `32` envs + `global_batch_size=512` + `micro_batch_size=8` + `actor/eval enable_offload` + `expandable_segments=True` 稳跑 20 epochs。
4. **FSDP 混合精度报错修复**：`explore_noise_net.py:82` 触发 `Float` vs `BFloat16` 类型冲突，将 `"noise_head"`、`"value_head"` 加入 `fsdp_config.wrappers.projections.module_names`（强制 `fp32`）。
5. **回归回放抓出 `qpos_t` 过期缺陷**：修复 `02_eval_suite.py` 每步重新读取 `robot.get_qpos()`，使奖励误差归零、状态平均误差降至 `1e-5 ~ 5e-4 rad`。

## 测试状态

```text
pytest -q tests/
........                                                                 [100%]
8 passed in 8.35s
```

## 简历 STAR 描述参考

> **ManiSkill3 × π0.5 具身策略数据治理、RL 精调与异步部署闭环**（独立项目）
> - **工程背景**：针对开源 VLA 策略在视觉/语义/位姿 OOD 下抓取失误率高、以及真机部署前缺少异步推理压测与故障审计工具链的问题，基于 ManiSkill3 + RLinf v0.5 在单卡 48GB RTX 4090 上搭建端到端闭环管线。
> - **核心工作**：(1) 实现带模糊/卡死/Jerk/SHA-256 去重的 Data QC 与 `LeRobotDataset v2.1` 校验导出（256→136 条 / 4,168 帧）；(2) 自研无损 `LoRALinear` 完成 `LoRA r=16` / `Action-Expert` / `Full FT 3.35B`（31.66 GB）受控对比及数据/LR 消融；(3) 调优单卡共置 FSDP（`noise_head`/`value_head` FP32 规则与 Ray 绑卡隔离）跑通 `PPO + Flow-Noise` 20 epoch 在线 RL；(4) 构建 `FastAPI + Binary MsgPack WebSocket` 异步 Policy Server、延迟 Pareto、10 场景故障注入与确定性回归回放审计器（抓出并修复 `qpos_t` 过期 Bug）。
> - **量化结果**：9-Split 评测全胜基线——`ID_main` **50.0% → 78.1% (+28.1 pp)**、`MEAN_OOD` **44.9% → 59.0% (+14.1 pp)**，`grasp_miss` 降 **39.6%**；服务压测 **4,313 请求 0 错误**（P50 `203.9 ms` / P95 `223.9 ms` / `6.64 GB`），定位 `obs_delay_2` 与 `action_noise_0.08` 失效边界，回归回放奖励误差 `0.0`（`3/4` 严检 @ `0.005 rad`）。

## 局限与后续计划

- 尚未接入真机机械臂；下一步 **Project 2** 可基于 `ROS 2 (C++) + MoveIt 2 / Gazebo + MCP` 补齐真实中间件控制与大模型任务编排能力。
- Policy Server 压测受限于单实例串行时间（`n=16`），后续可扩展多 worker 并行测评压低方差，并探索 TensorRT / `torch.compile` 压缩固定 VLM 前缀编码耗时（~168 ms）。
