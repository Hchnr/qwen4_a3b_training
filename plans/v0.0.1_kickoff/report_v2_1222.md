# Qwen4-35B-A3B v0.0.1 进度报告 v2

2026-12-22 · GPU 实现已推送至 `hcr/v0.0.1-gpu` · [复跑入口](../../README.md)

## 实现进展

- **训练与数据**　真实 58 源图文 Action128 SFT，BF16，仅更新最后一个 block 和最终 mixer。每 rank 4 个数据 worker、8 个在途微批，读图和编码与训练重叠。完成 58 步逐源覆盖和 100 步独立加权训练。
- **分布式策略**　八卡实跑 Megatron DDP 的 EP8／EP4／EP2、Megatron 原生 ZeRO-3 的 EP8／EP4，以及 PyTorch FSDP2 的 EP1。原生 ZeRO-3 使用 `optim_grads_params` 和 `fsdp_dtensor`，EP8／EP4 的专家 DP 分别为 1／2。训练实测 TP、PP、CP、ETP 均为 1。 [原生 ZeRO-3 配置](../../configs/run/benchmark8_megatron_fsdp.toml)

| 功能 | 当前状态 |
|---|---|
| 激活重计算、CUDA Graph | 关闭。锁定的 Megatron Qwen4 图文配置拒绝开启。 |
| Compile | 未接入整模型 `torch.compile`。稀疏 QSA 内部编译 FlexAttention，独立实验完成最长 2,492 token 的一次更新。 |
| Packing、固定长度 padding | 均未接入。按样本实际长度运行，MBS=1，常规上限 2,048 token，性能对照实测 512–1,470 token。 |

## 八卡性能

单机 8 张 H100 80 GB，同一初始权重和固定三源图文输入。每组 20 步、24 条问答/步，输入逐项匹配 480 个微批。表取第 5–20 步，步时含取数和同步，保存另计。历史 0/0 行来自首轮，4/8 行来自同代码对照。 [首轮指标](/share-mixed/project/eai_pwm/home/hcr/tmp/qwen4-kickoff-v0.0.1/perf8-r1/performance.json) · [同代码对照](/share-mixed/project/eai_pwm/home/hcr/tmp/qwen4-kickoff-v0.0.1/native-fsdp-r1/native-performance.json)

| 策略 | Worker / 预取 | P50 秒/步 | 监督 token/s | 稳态峰值 GiB | MFU 估算 |
|---|---:|---:|---:|---:|---:|
| Megatron DDP + EP8 | 4 / 8 | 1.49 | 4,372 | 32.3 | 1.56% |
| Megatron ZeRO-3 + EP8 | 4 / 8 | 1.96 | 3,337 | 44.5 | 1.19% |
| Megatron ZeRO-3 + EP4 | 4 / 8 | 2.21 | 2,944 | 49.9 | 1.05% |
| Megatron DDP + EP4 | 0 / 0 | 4.28 | 1,528 | 43.6 | 0.55% |
| Megatron DDP + EP2 | 0 / 0 | 4.31 | 1,519 | 68.2 | 0.54% |
| PyTorch FSDP2 + EP1 | 0 / 0 | 3.78 | 1,732 | 42.1 | 0.62% |

**预取 A/B**　同代码 DDP + EP8 从 0/0 切到 4/8，P50 从 4.28 降至 1.49 秒，监督吞吐从 1,529 升至 4,386 token/s（**2.87×**），估算 MFU 从 0.55% 升至 1.57%。当前部分解冻负载下，DDP + EP8 显存最低、吞吐最高。原生 FSDP 为冻结参数保留 FP32 主权重，增加了本轮显存开销。 [预取对照](/share-mixed/project/eai_pwm/home/hcr/tmp/qwen4-kickoff-v0.0.1/native-fsdp-r1/prefetch-performance.json)

**MFU 口径**　每步实际处理 20,013 个语言序列位置和 23,360 个视觉 patch。根据权重形状、top-8 路由与共享专家、冻结前向和解冻层反向，估算全局主算子约 **185.27 TFLOP/步**。`MFU = 185.27 ÷ 稳态平均步时 ÷ (8 × 989.4)`，峰值单位为 BF16 TFLOP/s/卡。以同代码 DDP + EP8 为例，平均步时 `23.9546 ÷ 16 = 1.497 s`，得到 **1.56%**。 [H100 峰值规格](https://resources.nvidia.com/en-us-hopper-architecture)

## 正确性验证

- **数据与权重**　58 源覆盖 464 条问答，独立加权训练 100 步、2,400 条问答，无跳步或 NaN。初始权重往返中，1,435 个应映射张量逐字节匹配。训练后 23 个预期张量更新，其余 1,412 个保持一致。严格固定窗口仍有 75/7,424 个不可监督，同源补位后的 K=2 长度预算通过。 [首轮验收](/share-mixed/project/eai_pwm/home/hcr/tmp/qwen4-kickoff-v0.0.1/gpu-r1/summary.md)
- **断点**　Megatron DDP 第 20→30 步恢复对齐 240 个微批，逐步 CE 最大绝对差 0.000445，满足计划容差，逐位一致性未通过。ZeRO-3 两组完成保存，EP4 第 20 步回读对齐 8 份数据游标、30 项参数抽样和 32 次 PLE 查询，探针在下一次更新前退出。PyTorch FSDP2 已验证保存，恢复入口尚未接入。 [原生 ZeRO-3 回读](/share-mixed/project/eai_pwm/home/hcr/tmp/qwen4-kickoff-v0.0.1/native-fsdp-r1/zero3-ep4-readback.json)
- **放行门槛**　原生 Megatron FP32 logits 相对 L2 为 10.96%–19.35%，未达到 1% 门槛。重放 HF 专家 ID 后为 0.082%–0.137%。100 步权重在 58 条训练集生成诊断中有 14 条可解析，整段数值完全匹配为 0 条。当前训练结果用于工程验证。 [数值对照](/share-mixed/project/eai_pwm/home/hcr/tmp/qwen4-kickoff-v0.0.1/gpu-r1/parity-fp32-suite.json) · [生成诊断](/share-mixed/project/eai_pwm/home/hcr/tmp/qwen4-kickoff-v0.0.1/gpu-r1/eval-trained-all58/generation_summary_merged.json)
