# Qwen4-35B-A3B Action58 全参 SFT

## 已实现功能

| 功能 | 实现 |
|---|---|
| 全参 SFT | state、action 文本化，按答案 token 计算 CE。训练视觉塔、语言主干、专家、词嵌入、LM head 和 Engram。 |
| 分布式 | Megatron ZeRO-3 + EP8 按 DP8 分片普通权重和梯度。TP2 + EP8 用语言 SP2 和普通 DP4。两者都按 EP8 分配路由专家与 Engram 行，使用 CPU FP32 AdamW。 |
| Packing、padding | 按 token 预算顺序装入完整样本，各样本保留独立 THD 边界。尾部补齐位置不计入监督，数据游标支持断点续跑。 |
| 重计算、编译 | 语言与视觉逐 block 激活重计算。模型入口支持 `torch.compile`，预设默认 eager。CUDA Graph 待接入。 |
| 长包优化 | 按实际 THD 分段长度复用稠密 QSA。TE 融合交叉熵避免全词表 FP32 工作区。 |
| 取数 | 每 rank 4 个 worker，基线预取 8 条候选问答，ZeRO-3 长包预取 32 条。 |

## 测试条件

- 8 张 H100 SXM 80 GB，BF16，CPU AdamW，开启重计算，关闭检查点写入。每步全局 8 个 packed row。ZeRO-3 每 rank 1 个微批，TP2 每组累积 2 个微批。
- 长度对照使用同一 Bridge 初始权重和 3 个固定 Action58 数据源（27、30、52），单样本上限 2,048 token。8K 每组跑 12 步，统计第 5–12 步。长度复测跑 8 步，统计第 5–8 步。各次完整测试均零跳步、零 NaN。历史 4K 基线采用 58 源加权抽样，统计第 9–24 步。
- 有效 MFU = 主算子有效前反向 FLOP ÷（实测步时 × 8 × 989.4 TFLOP/s），分子按真实文本与视觉网格计算，排除 padding 和重计算。 [H100 规格](https://www.nvidia.com/en-us/data-center/h100/)

## 性能数据

| 策略 | Compile | 包长 | 有效 token/包（均值） | 最长样本 | P50 步时 | 有效 token/s | 监督 token/s | MFU | 峰值显存 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DDP + EP8（历史） | 开 | 4,096 | 1,870 | 1,476 | 10.97 s | 1,344 | 491 | 0.399% | 67.34 GiB |
| ZeRO-3 + EP8 | 关 | 8,192 | 8,006 | 1,470 | 15.13 s | 4,259 | 1,363 | **1.287%** | 61.53 GiB |
| ZeRO-3 + EP8 | 开 | 8,192 | 8,006 | 1,470 | 15.64 s | 4,094 | 1,310 | 1.237% | 60.40 GiB |
| TP2 + EP8 | 关 | 8,192 | 7,950 | 1,431 | 16.61 s | 3,812 | 1,325 | **1.140%** | 59.32 GiB |
| TP2 + EP8 | 开 | 8,192 | 7,950 | 1,431 | 16.74 s | 3,802 | 1,321 | 1.137% | 60.72 GiB |
| ZeRO-3 + EP8 | 关 | 12,288 | 11,769 | 1,470 | 18.39 s | 5,120 | 1,638 | **1.547%** | 69.05 GiB |
| TP2 + EP8 | 关 | 16,384 | 15,900 | 1,431 | 20.62 s | 6,187 | 2,150 | **1.850%** | 66.13 GiB |
| ZeRO-3 + EP8（长包优化） | 关 | 20,480 | 20,051 | 1,470 | 21.24 s | 7,493 | 2,401 | **2.264%** | 69.57 GiB |

ZeRO-3 从 8K 到 12K 的 MFU 相对提高 **20.2%**。两档最长样本均为 1,470 token，增加的是每包独立样本数。12K 的 rank 0 主机计时中，优化器阶段中位数 **7.27 秒**，其中 CPU AdamW 计算 **5.35 秒**，取数 **1.49 秒**。更大的包能摊薄每步更新成本。 [12K 阶段计时](../../../../tmp/qwen4-kickoff-v0.0.1/sequence-length.0Epj8Y/fsdp-12288/phase-summary.json)

TP2 从 8K 到 16K 的 MFU 相对提高 **62.3%**。16K 每步两次取数中位共 **4.67 秒**，优化器阶段 **6.96 秒**。ZeRO-3 的原生 16K 在首步交叉熵计算申请 **15.16 GiB** FP32 工作区时 OOM。 [TP2 阶段计时](../../../../tmp/qwen4-kickoff-v0.0.1/sequence-length.0Epj8Y/tp-16384/phase-summary.json) · [ZeRO-3 OOM 日志](../../../../tmp/qwen4-kickoff-v0.0.1/sequence-length.0Epj8Y/fsdp-16384/train.log)

融合 CE 通过了 TP1/TP2 的 loss 与梯度对照。ZeRO-3 的 22,528 已越过交叉熵，在 FLA 归一化反向调优时 OOM。20,480 完成全部 8 步，MFU 较 8K 提高 **75.9%**，rank 0 取数降到 **0.23 秒**，优化器阶段仍为 **7.68 秒**。 [20K 预设](../../configs/run/full_sft8_megatron_fsdp_ep_long.toml) · [20K 阶段计时](../../../../tmp/qwen4-kickoff-v0.0.1/sequence-length.0Epj8Y/fsdp-20480-max/phase-summary.json)

[历史 4K 数据](../../../../tmp/qwen4-kickoff-v0.0.1/full-sft8-mfu.yQXWvJ/weighted-mfu-steps-09-24.json) · [8K 基准与原始日志](../../../../tmp/qwen4-kickoff-v0.0.1/budget-strategies.7L1jBR) · [长度复测原始数据](../../../../tmp/qwen4-kickoff-v0.0.1/sequence-length.0Epj8Y) · [上一版完整报告](https://github.com/Hchnr/qwen4_a3b_training/blob/14998d4836413ddc9f7e222a0508bacea0b0e669/plans/v0.0.1_kickoff/report_v3_1223.md)
