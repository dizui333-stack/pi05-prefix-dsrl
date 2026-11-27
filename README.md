

https://github.com/user-attachments/assets/d6fef3b9-4e29-4290-9826-26c84ef248f7

# π₀.₅ Flow-Matching VLA Online RL Post-Training & Prefix-DSRL

> **基于单卡 RTX 4090 (48GB) 与 RLinf 框架的 $\pi_{0.5}$ (3.36B) 流匹配 VLA 在线强化学习实证研究与 `Prefix-DSRL` 算法/系统改造**  
> *Online RL Post-Training of Physical Intelligence's $\pi_{0.5}$ (3.36B) on `LIBERO-Spatial` (MuJoCo): Flow-SDE PPO vs. Vanilla DSRL vs. `Prefix-DSRL`*

---

## 1. Executive Summary

本项目基于开源分布式强化学习框架 [RLinf](https://github.com/RLinf/RLinf)，在 **单卡 48GB 显存约束**下系统研究了 3.36B 流匹配 VLA（$\pi_{0.5}$）在 **`LIBERO-Spatial` 10 任务混合套件**上的在线 RL 后训练，重点对比了两条范式路线：
1. **On-Policy 流匹配策略微调（Flow-SDE PPO）**：FSDP `no_shard` 冻结 2.6B PaliGemma VLM 主干，仅微调 300M Action Expert 与 `value_after_vlm` 价值头；仅需 **640 条在线轨迹**，100 条同口径评测成功率由 SFT 基线 **77.0% → 85.0%（+8.0%）**，`success_at_end` 由 **68.0% → 73.0%（+5.0%）**。
2. **Off-Policy 潜空间噪声引导（Vanilla DSRL vs. `Prefix-DSRL`）**：
   - 复现原版 DSRL（CoRL 2025）在 10 任务混合套件下退化至 **74.0% / 63.0%**，深入源码定位三重底层根因（多任务 POMDP 混淆、`bf16` ULP 下溢死锁、断点恢复 4.57 GiB OOM 与目标网络影子权重失步）；
   - 提出无需 Stage-1 重训的 **`Prefix-DSRL`**：直接复用冻结 $\pi_{0.5}$ 18 层 PaliGemma 双向 KV-Cache，设计视觉/语言解耦池化 + 零初始化 FiLM 条件瓶颈（全 FP32 更新，参数量由 `4.86M → 1.24M`），并以紧凑 `4096-D bf16` 潜变量替代双路 `256×256` 原图入库；
   - 结果：**Critic TD Loss 压降 92%（0.457 → 0.036）**、彻底解锁温度与熵收敛（$\alpha: 0.091 \to 0.0012$，$H: 21.84 \to -15.83$）、**Replay 采样提速 12.1×（7.32s → 0.60s）**，100 条评测较原版 DSRL 提升 **+5.0%（74.0% → 79.0%）**。

---

## 2. 100-Episode Same-Protocol Benchmark (`LIBERO-Spatial`)

所有方法均在严格一致的 **10 Tasks × 10 Trials = 100 Episodes** 确定性 ODE 评测协议下完成验证（原始日志见 [`results/eval100/`](results/eval100/)）：

![LIBERO-Spatial 100-Episode Benchmark](assets/benchmark_comparison.svg)

| Method | Online Trajs | `success_once` | `success_at_end` | `eval/reward` | Critic TD / V-Loss | Replay Sample Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **$\pi_{0.5}$ SFT Baseline** | `0` | `77.0%` | `68.0%` | `0.00794` | — | — |
| **Vanilla DSRL** (Step 50, prompt-blind `64×64` CNN) | `200` | `74.0% (-3.0%)` | `63.0% (-5.0%)` | `0.00757` | `0.457` | `7.315s` |
| **`Prefix-DSRL` (Ours, Step 40)** | `160` | `78.0% (+4.0% vs DSRL)` | **`69.0% (+6.0% vs DSRL)`** | `0.00794` | `0.053` | `0.798s` |
| **`Prefix-DSRL` (Ours, Step 80, converged)** | `320` | **`79.0% (+5.0% vs DSRL)`** | `59.0%` | **`0.00812`** | **`0.036 (-92%)`** | **`0.604s (12.1×)`** |
| **Flow-SDE PPO** (Step 40, 300M Action Expert) | `640` | **`85.0% (+8.0%)`** | **`73.0% (+5.0%)`** | **`0.00842`** | `0.038` (V-loss) | — |

---

## 3. Root-Cause Diagnosis & `Prefix-DSRL` Design

### 3.1 Why Vanilla DSRL Failed on Multi-Task `LIBERO-Spatial`

![Vanilla DSRL vs Prefix-DSRL Training Curves](assets/dsrl_vs_prefix_dsrl_curves.svg)

通过分析训练日志与排查 RLinf 底层源码，定位出原版 DSRL 在多任务场景下退化的**三重根因**：

1. **跨任务 POMDP 混淆（Task Aliasing）**：`embodied_types.py` 在构造轨迹样本时丢弃了语言指令（`task_descriptions`），且 `dsrl.py` 的轻量 `64×64` CNN 丢弃了腕部相机（`wrist_images`）。`LIBERO-Spatial` 的 10 个任务共享几乎相同的桌面布局但目标物体与放置位置不同，导致状态观测严重欠定义，Critic TD Loss 停滞在 **`0.457`**。
2. **`bfloat16` ULP 下溢死锁（Temperature & Entropy Freeze）**：`fsdp_sac_policy_worker.py` 中的 `EntropyTemperature` 沿用了模型默认精度 `bfloat16`。在 `log_alpha ≈ 0.54` 附近，`bf16`（7 位尾数）的半个 ULP 约为 $2^{-9} \approx 1.95\times 10^{-3}$，比 `lr = 3e-4` 对应的单步更新量大 **6.5×**，导致每次梯度更新均被舍入回原值，将 $\alpha$ 锁死于 **`1.000`**、策略熵停滞在均匀上限 **`21.84`**。
3. **断点续训显存峰值 OOM 与目标网络失步**：`fsdp_sac_policy_worker.py:load_checkpoint` 加载检查点时未设置 `map_location="cpu"`、`cpu_offload=True` 及 `clear_memory(sync=True)`，恢复训练时额外产生 **4.57 GiB** GPU 峰值显存（`35.39 GiB` vs 正常 `30.82 GiB`）引发 OOM，同时遗漏了 `_init_target_shadow()` 导致目标网络影子权重失步。

### 3.2 `Prefix-DSRL`: Architecture & Systems Co-Design

所有源码改造以标准补丁形式提供在 [`patches/prefix_dsrl.patch`](patches/prefix_dsrl.patch)（仅改动 4 个核心文件）：

- **零额外 VLM 前向开销复用 KV-Cache**：在 Rollout 中直接复用冻结 $\pi_{0.5}$ 18 层 PaliGemma 的双向 `prefix_out` 与 `kv_cache`，无需重新进行 Stage-1 预训练。
- **视觉/指令解耦池化 + 零初始化 FiLM 瓶颈（`CompactPrefixEncoder`）**：将 512 个视觉 token 与 ~20 个语言指令 token 分别池化（避免语言信号被大量视觉 token 淹没），经零初始化 FiLM 层调制后输入全 FP32 的 Actor/Multi-Q 头，可训练参数由 **`4.86M` 精简至 `1.24M`**。
- **全 FP32 数值保障**：强制 `EntropyTemperature`、Bellman 备份与 `CompactPrefixEncoder` 运行于 FP32（23 位尾数），彻底解除 ULP 下溢死锁。
- **潜变量入库与系统 Profiling**：Replay Buffer 以紧凑 `4096-D bf16` 前缀潜变量替代双路 `256×256` 原图，Replay 采样耗时由 **`7.315s → 0.604s`（12.1× 提速）**；进一步 Profiling 定位剩余单步耗时瓶颈位于 `CompactMultiQHead` 串行循环调用 10 个小 Q 头引发的核启动开销与 FSDP Hook 调度（后续可通过 `vmap` / batched `bmm` 向量化消除）。

---

## 4. Algorithmic Insights & Boundaries

1. **潜空间引导 vs. 速度场微调的上限差异**：即便完全修复了多任务表征与温度收敛，`Prefix-DSRL`（`79.0%`）仍低于微调 300M Action Expert 的 `Flow-SDE PPO`（`85.0%`）。原因在于冻结速度场 $v_\theta(x_t, t)$ 下的潜空间策略本质上是对预训练分布内的高收益模式进行重加权筛选，难以修正冻结速度场本身的系统性执行偏差。
2. **训练早停与长程保持评测的目标错配**：`Prefix-DSRL` 从 Step 40 续训至 Step 80 时，`success_once` 升至 `79.0%`、`eval/reward` 升至 `0.00812`，但 `success_at_end` 反而由 `69.0%` 降至 `59.0%`。原因在于训练配置开启了 `use_step_penalty: True` 且首次触发成功即早停，激励策略高速触发成功而忽视后续稳态保持；评测则采用 `ignore_terminations: True` 跑满 240 步。后续可通过“连续保持成功 $K$ 步才终止给奖”对齐训练与评测目标。

---

## 5. Demo Video

`Flow-SDE PPO (Step 40)` 在 `LIBERO-Spatial` 上的 4 环境并行评测演示视频位于 [`assets/pi05_ppo_step40_libero_spatial_demo.mp4`](assets/pi05_ppo_step40_libero_spatial_demo.mp4)（438 KB，对应评测日志见 [`results/demo_metrics.log`](results/demo_metrics.log)）。

---

## 6. Repository Structure & Reproduction

```text
pi05-prefix-dsrl/
├── README.md
├── LICENSE                                  # Apache-2.0
├── assets/
│   ├── benchmark_comparison.svg             # 100-episode benchmark summary chart
│   ├── dsrl_vs_prefix_dsrl_curves.svg       # Training dynamics parsed from raw metrics.log
│   └── pi05_ppo_step40_libero_spatial_demo.mp4
├── patches/
│   └── prefix_dsrl.patch                    # Clean git patch against upstream RLinf
├── scripts/
│   └── setup_prefix_dsrl.py                 # Patch installer, config generator & CUDA smoke test
├── configs/                                 # All 6 single-GPU 4090 training & eval100 Hydra YAMLs
│   ├── libero_spatial_ppo_pi05_4090.yaml
│   ├── libero_spatial_dsrl_pi05_4090.yaml
│   ├── libero_spatial_prefix_dsrl_pi05_4090.yaml
│   ├── libero_spatial_eval100_pi05_4090.yaml
│   ├── libero_spatial_eval100_dsrl_4090.yaml
│   └── libero_spatial_eval100_prefix_dsrl_4090.yaml
└── results/
    ├── demo_metrics.log
    ├── eval100/                             # Raw 100-episode logs & tfevents for all 5 checkpoints
    └── training_logs/                       # Full training metrics.log & TensorBoard tfevents
```

### Quick Start (Applying Patch on Upstream RLinf)

```bash
# 1. Clone upstream RLinf and apply the Prefix-DSRL patch
git clone https://github.com/RLinf/RLinf.git
cd RLinf
git apply /path/to/pi05-prefix-dsrl/patches/prefix_dsrl.patch

# 2. Copy single-GPU 48GB configs into RLinf
cp /path/to/pi05-prefix-dsrl/configs/*.yaml examples/embodiment/config/

# 3. Inspect training curves locally with TensorBoard
tensorboard --logdir /path/to/pi05-prefix-dsrl/results/training_logs
```

---

## Acknowledgements

Built on top of [RLinf](https://github.com/RLinf/RLinf), [OpenPI ($\pi_{0.5}$)](https://github.com/Physical-Intelligence/openpi), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), and [DSRL (CoRL 2025)](https://arxiv.org/abs/2506.15799).
