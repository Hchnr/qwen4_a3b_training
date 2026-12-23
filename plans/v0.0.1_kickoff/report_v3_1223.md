# Qwen4-35B-A3B Action58 全参 SFT

## 已实现功能

| 功能 | 实现 |
|---|---|
| 全参 SFT | state、action 文本化，按答案 token 计算 CE。训练视觉塔、语言主干、专家、词嵌入、LM head 和 Engram。 |
| 分布式 | Megatron ZeRO-3 + EP8 按 DP8 分片普通权重和梯度。TP2/4/8 + EP8 分别用语言 SP2/4/8 和普通 DP4/2/1。两者都按 EP8 分配路由专家与 Engram 行，使用 CPU FP32 AdamW。 |
| Packing、padding | 按 token 预算装入完整样本，通过 THD `cu_seqlens` 做逐样本因果注意力。模型接收 `attention_mask=None`，尾部补齐位置不计入监督，数据游标支持断点续跑。 |
| 重计算、编译 | 语言与视觉逐 block 激活重计算。模型入口支持 `torch.compile`，预设默认 eager。CUDA Graph 待接入。 |
| 长包优化 | 包内最长单条样本在 2,051 token 以内时，跳过 QSA 选块，用变长稠密因果注意力按样本计算。TE 融合交叉熵省去整块 logits 的 FP32 临时副本。 |
| 取数 | 每 rank 4 个 worker，基线预取 8 条候选问答，ZeRO-3 / TP2 / TP4–8 长包分别预取 32 / 64 / 128 条。 |

## 测试条件

- 8 张 H100 SXM 80 GB，BF16，CPU AdamW，开启重计算，关闭检查点写入。每步全局 8 个 packed row。ZeRO-3 每 rank 1 个微批，TP2/4/8 每组分别累积 2/4/8 个微批。
- 长度对照使用同一 Bridge 初始权重，在 Action58 数据源 27、30、52 循环读取各流的首个窗口，单样本上限 2,048 token。8K 每组跑 12 步，统计第 5–12 步。上一轮长度复测跑 8 步，统计第 5–8 步。本轮 TP 通过档跑 5 步，统计第 3–5 步。各次完整测试均零跳步、零 NaN。历史 4K 基线采用 58 源加权抽样，统计第 9–24 步。
- 有效 MFU = 主算子有效前反向 FLOP ÷（实测步时 × 8 × 989.4 TFLOP/s），分子按真实文本与视觉网格计算，排除 padding 和重计算。 [H100 规格](https://www.nvidia.com/en-us/data-center/h100/)
- TP4、TP8 预设均通过原生配置验证。CPU 测试 136 通过、19 跳过。

## 性能数据

| 策略 | Compile | 包长 | 有效 token/包（均值） | 最长样本 | P50 步时 | 有效 token/s | 监督 token/s | MFU | 峰值已分配显存 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DDP + EP8（历史） | 开 | 4,096 | 1,870 | 1,476 | 10.97 s | 1,344 | 491 | 0.399% | 67.34 GiB |
| ZeRO-3 + EP8 | 关 | 8,192 | 8,006 | 1,470 | 15.13 s | 4,259 | 1,363 | **1.287%** | 61.53 GiB |
| ZeRO-3 + EP8 | 开 | 8,192 | 8,006 | 1,470 | 15.64 s | 4,094 | 1,310 | 1.237% | 60.40 GiB |
| TP2 + EP8 | 关 | 8,192 | 7,950 | 1,431 | 16.61 s | 3,812 | 1,325 | **1.140%** | 59.32 GiB |
| TP2 + EP8 | 开 | 8,192 | 7,950 | 1,431 | 16.74 s | 3,802 | 1,321 | 1.137% | 60.72 GiB |
| ZeRO-3 + EP8 | 关 | 12,288 | 11,769 | 1,470 | 18.39 s | 5,120 | 1,638 | **1.547%** | 69.05 GiB |
| TP2 + EP8 | 关 | 16,384 | 15,900 | 1,431 | 20.62 s | 6,187 | 2,150 | **1.850%** | 66.13 GiB |
| ZeRO-3 + EP8（长包优化） | 关 | 20,480 | 20,051 | 1,470 | 21.24 s | 7,493 | 2,401 | **2.264%** | 69.57 GiB |
| TP2 + EP8（长包优化） | 关 | 28,672 | 28,251 | 1,431 | 23.18 s | 9,777 | 3,397 | **2.924%** | 67.51 GiB |
| TP4 + EP8（长包优化） | 关 | 53,248 | 52,970 | 1,431 | 45.47 s | 9,158 | 3,207 | **2.739%** | 66.69 GiB |
| TP4 + EP8（长包优化） | 关 | 61,440 | 60,916 | 1,431 | 72.90 s | 7,292 | 2,554 | **2.181%** | 67.13 GiB |
| TP8 + EP8（长包优化） | 关 | 81,920 | 81,809 | 1,431 | 141.47 s | 4,626 | 1,623 | **1.384%** | 62.60 GiB |
| TP8 + EP8（长包优化） | 关 | 102,400 | 102,041 | 1,431 | 172.75 s | 4,686 | 1,644 | **1.402%** | 65.27 GiB |
| TP8 + EP8（长包优化） | 关 | 110,592 | 109,958 | 1,431 | 181.67 s | 4,860 | 1,705 | **1.454%** | 67.17 GiB |

- **MFU 最佳档为 TP2 的 28,672。** TP4 从 53,248 加长到 61,440 时，前反向中位耗时从 30.8 秒增至 58.1 秒。TP8 的 81,920 / 102,400 档，前反向分别用 129.9 / 160.6 秒，最慢 rank 的每步取数中位耗时分别为 **88.2 / 107.6 秒**。取数计入前反向区间。 [TP4 计时](../../../../tmp/qwen4-kickoff-v0.0.1/tp-length.qnVL12/tp4-61440/phase-summary.json) · [TP8 81,920 计时](../../../../tmp/qwen4-kickoff-v0.0.1/tp-length.qnVL12/tp8-81920/phase-summary.json) · [TP8 102,400 计时](../../../../tmp/qwen4-kickoff-v0.0.1/tp-length.qnVL12/tp8-102400/phase-summary.json)
- **包长确实影响 MFU。** 单独拉长包，ZeRO-3 从 8K 到 12K 的 MFU 相对提高 **20.2%**，TP2 从 8K 到 16K 提高 **62.3%**。单样本最长仍为 1,470 / 1,431 token，增益来自每次更新包含更多独立样本。
- **剩余开销。** 两组长包的 rank 0 优化器阶段仍分别占 **7.68 / 7.24 秒**。TP2 增加预取并启用长包优化后，取数从原生 16K 的 **4.67 秒**降到 **0.65 秒**。 [ZeRO-3 计时](../../../../tmp/qwen4-kickoff-v0.0.1/sequence-length.0Epj8Y/fsdp-20480-max/phase-summary.json) · [TP2 计时](../../../../tmp/qwen4-kickoff-v0.0.1/sequence-length.0Epj8Y/tp-28672-max/phase-summary.json)
- **ZeRO-3 和 TP2 包长边界。** 原生 CE 在 ZeRO-3 的 16K 档申请 15.16 GiB FP32 工作区时 OOM。启用通过 loss、梯度和掩码对照的融合 CE 后，ZeRO-3 的 **20,480** 和 TP2 的 **28,672** 均跑满 8 步并通过审计。**22,528 / 32,768** 在 FLA 反向调优时 OOM。ZeRO-3 开跑前每卡分配 **39.16 GiB**，低于 TP2 的 **47.06 GiB**。当前 ZeRO-3 配置为 TP1，每卡处理完整的本地包，TP2 则用 SP2 分摊部分序列激活。 [TE 数值对照](../../../../tmp/qwen4-kickoff-v0.0.1/sequence-length.0Epj8Y/te-tp1/contract.json) · [TP2 TE 数值对照](../../../../tmp/qwen4-kickoff-v0.0.1/sequence-length.0Epj8Y/te-tp2/contract.json) · [ZeRO-3 预设](../../configs/run/full_sft8_megatron_fsdp_ep_long.toml) · [TP2 预设](../../configs/run/full_sft8_tp_ep_long.toml)

- **TP4 包长边界。** **61,440** 跑满 5 步并通过监督与轨迹审计。65,536 在首步梯度同步时 NCCL 的 CUDA 分配失败，69,632 在 FLA 反向调优时 OOM。 [TP4 预设](../../configs/run/full_sft8_tp4_ep_long.toml) · [65,536 日志](../../../../tmp/qwen4-kickoff-v0.0.1/tp-length.qnVL12/tp4-65536/train.log) · [69,632 日志](../../../../tmp/qwen4-kickoff-v0.0.1/tp-length.qnVL12/tp4-69632/train.log)
- **TP8 包长边界。** **110,592** 是最高通过档，完成 5 步，重算交叉熵最大绝对误差低于 10⁻⁷。114,688 在首步梯度同步时 NCCL 的 CUDA 分配失败，122,880 在首步 cuDNN FusedAttention 反向申请 22.81 GiB 工作区时 OOM。非零学习率步骤的探针确认视觉塔、首尾语言层、专家、LM head 和 Engram 行有更新。 [TP8 预设](../../configs/run/full_sft8_tp8_ep_long.toml) · [110,592 审计](../../../../tmp/qwen4-kickoff-v0.0.1/tp-length.qnVL12/tp8-110592/trace-audit.json) · [114,688 日志](../../../../tmp/qwen4-kickoff-v0.0.1/tp-length.qnVL12/tp8-114688/train.log) · [122,880 日志](../../../../tmp/qwen4-kickoff-v0.0.1/tp-length.qnVL12/tp8-122880/train.log)
- **PP 容量估计。** 在 8 张卡上，TP4+PP2 对应 EP4。均分 40 层时，Engram 所在首级的 BF16 权重与 FP32 梯度约 **54.6 GiB/卡**，TP8+EP8 约 **41.0 GiB/卡**。调整层数可以平衡常驻显存，但 TP4 的单层激活和词表分片仍比 TP8 大，流水线阶段还需保留在途微批。因此该模型预期 TP8 能取得更大的包长。 [TP4 参数分片](../../../../tmp/qwen4-kickoff-v0.0.1/tp-length.qnVL12/meta-tp4/inventory.json) · [TP8 参数分片](../../../../tmp/qwen4-kickoff-v0.0.1/tp-length.qnVL12/meta-tp8/inventory.json) · [Megatron 并行策略](https://docs.nvidia.com/megatron/parallelism-guide)

### 有效 FLOP 分布

| 算子 | TP2，28,672（TFLOP/步） | TP8，81,920（TFLOP/步） | 占比约 |
|---|---:|---:|---:|
| MoE（路由专家、共享专家、router） | 1,564 | 4,530 | 29.2% |
| Gated DeltaNet | 1,457 | 4,219 | 27.2% |
| 视觉塔 | 718 | 2,088 | 13.5% |
| LM head | 690 | 1,997 | 12.9% |
| 残差 mixer 和 Engram 投影 | 493 | 1,427 | 9.2% |
| QSA（含 QKV 和输出投影） | 428 | 1,240 | 8.0% |

QSA 的 QK 和加权求和单独只占 **1.1%**。Packing 保留样本边界，注意力按各样本长度单独计数。TP8 81,920 的 padding 只占 0.14%。FLOP 占比衡量有用算术量，通信、访存和重计算的耗时由运行轨迹核算。 [TP2 算量明细](../../../../tmp/qwen4-kickoff-v0.0.1/sequence-length.0Epj8Y/tp-28672-max/mfu.json) · [TP8 算量明细](../../../../tmp/qwen4-kickoff-v0.0.1/tp-length.qnVL12/tp8-81920/mfu.json)

### GPU 时间线

- **Attention 后端。** 实测 Transformer Engine 选择 cuDNN 9.21 FusedAttention。语言 QSA 输入为 `thd_thd_thd`，最大分段 1,431 token，训练入口 `attention_mask=None`。长包性能档位的整模 `torch.compile` 均关闭。 [运行日志](../../../../tmp/qwen4-kickoff-v0.0.1/tp-length.qnVL12/nsys-tp2-28672/train.log) · [Transformer Engine 后端选择](https://docs.nvidia.com/deeplearning/transformer-engine/envvars.html)

| 策略、包长 | 原生步时 | NCCL 无计算重叠 | 计算 kernel 活跃 | 无 GPU 活动 | 优化器阶段 |
|---|---:|---:|---:|---:|---:|
| TP2 + EP8，28,672 | 23.08 s | 5.94 s | 4.48 s | 11.34 s | 7.51 s |
| TP8 + EP8，81,920 | 131.65 s | 73.00 s | 16.12 s | 40.54 s | 9.17 s |

Nsight 各采集第 3 步，表中的值取八卡中位数。TP2 的 NCCL 无计算重叠时间占步时约 **26%**，`SendRecv` 是累计耗时最大的 NCCL kernel，优化器阶段约占 **33%**。 [TP2 GPU 轨迹统计](../../../../tmp/qwen4-kickoff-v0.0.1/tp-length.qnVL12/nsys-tp2-28672/gpu-timeline.json) · [Nsight 指标口径](https://docs.nvidia.com/nsight-systems/AnalysisGuide/)

TP8 的 **55.1 秒** NCCL 无计算重叠时间与其他 rank 的取数重叠。rank 2 用 75.4 秒取数、1.8 秒校验，rank 4 用 13.5 秒取数、63.7 秒校验，两者合计均约 **77.2 秒**。TP rank 独立准备同一批次后做全局一致性校验，慢 rank 的取数使其他 rank 等在校验中。 [TP8 GPU 轨迹统计](../../../../tmp/qwen4-kickoff-v0.0.1/tp-length.qnVL12/nsys-tp8-81920/gpu-timeline.json)

[历史 4K 数据](../../../../tmp/qwen4-kickoff-v0.0.1/full-sft8-mfu.yQXWvJ/weighted-mfu-steps-09-24.json) · [8K 基准与原始日志](../../../../tmp/qwen4-kickoff-v0.0.1/budget-strategies.7L1jBR) · [长度复测原始数据](../../../../tmp/qwen4-kickoff-v0.0.1/sequence-length.0Epj8Y) · [TP4/TP8 原始数据](../../../../tmp/qwen4-kickoff-v0.0.1/tp-length.qnVL12) · [上一版完整报告](https://github.com/Hchnr/qwen4_a3b_training/blob/14998d4836413ddc9f7e222a0508bacea0b0e669/plans/v0.0.1_kickoff/report_v3_1223.md)
