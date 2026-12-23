# Qwen4-35B-A3B SFT 增量报告 v3

相对 [v2](report_v2_1222.md)，训练主配置已切换到全参 Action58 SFT。视觉塔、词嵌入、40 层语言主干及其专家、最终 mixer、LM head 和 Engram 表都参与 Action CE 训练，按权重形状统计约 **55.95B** 个可训练参数。Engram 仍按 EP 切行，每个拥有者接收其查表行的梯度。约 13.1M 个 QSA indexer 参数随模型加载，原生硬 top-k 索引在 `no_grad` 中生成，Action CE 对它们没有梯度。

## 原始基线性能与 MFU

**原始八张 H100 DDP+EP8 基线的有效 MFU 为 0.40%。** 按 58 源权重抽样跑完 24 步，从第 9–24 步取 16 步计时。该窗口有 256 条问答、19 个实际数据源，每步 8 行 × 4,096 位置。激活重计算、模型入口 compile、两条问答 packing、固定长度 padding、CPU AdamW 和每 rank 4 worker / 8 条候选问答预取均已启用。实测窗口关闭了检查点写入。 [计时配置](../../../../tmp/qwen4-kickoff-v0.0.1/full-sft8-mfu.yQXWvJ/config.toml) · [原生日志](../../../../tmp/qwen4-kickoff-v0.0.1/full-sft8-mfu.yQXWvJ/train.log)

| 平均步时 | P50 / P95 步时 | 有效 token/s | 监督 token/s | padding 占比 | 峰值显存（已分配） |
|---:|---:|---:|---:|---:|---:|
| 11.13 s | 10.97 / 12.30 s | 1,344 | 491 | 54.35% | 67.34 GiB/卡 |

`MFU = 5,623.00 TFLOP ÷ (178.04 s × 8 × 989.4 TFLOP/s) = 0.399%`。分子按真实语言序列、图像 patch 网格和模块形状估算主算子的全参前反向 FLOP，包含 top-8 路由专家、共享专家、GDN/QSA、视觉塔与 LM head。分母用实测步时，计入取数、padding、重计算、通信和 CPU 优化器。计入 padding 位置的模型算术估算为 **0.81%**。计时窗口记录的 Dynamo 重编译次数为 0，仅取第 13–24 步时有效 MFU 为 **0.42%**。v2 的 **1.56%–1.57%** 对应末层解冻、不同批量和输入分布。 [逐步计时](../../../../tmp/qwen4-kickoff-v0.0.1/full-sft8-mfu.yQXWvJ/step-metrics.json) · [第 9–24 步核算](../../../../tmp/qwen4-kickoff-v0.0.1/full-sft8-mfu.yQXWvJ/weighted-mfu-steps-09-24.json) · [第 13–24 步核算](../../../../tmp/qwen4-kickoff-v0.0.1/full-sft8-mfu.yQXWvJ/weighted-mfu-steps-13-24.json) · [H100 峰值规格](https://www.nvidia.com/en-us/data-center/h100/)

24 步共 384 条问答，覆盖加权样本中的 23 个源。逐 rank 监督 token 分母和全局 CE 审计通过。 [加权轨迹审计](../../../../tmp/qwen4-kickoff-v0.0.1/full-sft8-mfu.yQXWvJ/weighted-trace-audit.json)

## 原始基线分布式策略

原始基线使用 **Megatron DDP + 分布式 AdamW + EP8**。普通 DP=8，专家 DP=1，TP=PP=CP=ETP=1，`megatron_fsdp=false`。每卡独立处理一个装有两条问答的微批。下表是按实际权重形状计算的每卡静态存储，单位为 GiB。 [训练配置](../../configs/run/full_sft8.toml) · [逐 rank 形状与分组](../../../../tmp/qwen4-kickoff-v0.0.1/full-sft-meta-ep8.uc2oBv/optimizer-summary.json)

| 参数 | BF16 权重如何放置 | GPU 权重 | GPU FP32 梯度缓冲 | CPU FP32 主权重与 Adam 状态 |
|---|---|---:|---:|---:|
| 视觉塔、词嵌入、LM head、注意力、路由器、共享专家等 | 普通 DP 八卡各存一份 | 6.07 | 12.14 | 4.55，按普通 DP 切八份 |
| 路由专家 | EP8 每卡持有每个 MoE 层的 32 个完整专家 | 7.50 | 15.00 | 45.00，随专家归属 |
| Engram 表 | 按 EP 切行，每卡持有约 2,000 万行 | 4.77 | 9.54 | 28.61，随表行归属 |

普通参数的 FP32 梯度做 reduce-scatter，每卡的 CPU AdamW 更新所拥有的切片，再 all-gather BF16 权重供下一步使用。各卡持续持有普通参数副本与完整梯度缓冲。路由专家和 Engram 的前反向请求走 EP all-to-all，专家 DP=1。CPU 状态数字含 FP32 主权重和两个 Adam 矩，梯度传输缓冲另计。

### 原始基线的显存分析

4,096 位置且开启重计算的基线，首步前 PyTorch 已分配 **55.07 GiB/卡**，前两步峰值 **67.34 GiB/卡**。约 12.27 GiB 的峰值增量同时包含激活、算子工作区与通信缓冲。基线显存主要用于常驻权重和梯度。

同一 EP8 拓扑下，ZeRO-3 将普通参数的常驻权重和梯度切到 DP8，理论可省约 **15.9 GiB/卡**，实际峰值还要计入逐层参数 all-gather 的缓冲。专家 DP=1，路由专家和 Engram 仍占约 **36.8 GiB/卡** 的 GPU 权重与梯度。FP32 主权重和 Adam 矩若放到 GPU，连同分片权重和梯度的静态下界约 **117 GiB/卡**。v2 的 ZeRO-3 数据来自末层解冻。本轮全参实测见下方。 [Megatron FSDP 分片策略](https://docs.nvidia.com/megatron/megatron-fsdp#data-parallel-sharding-strategies)

TP 会切分算子与部分张量，并在层内引入通信。保持 TP=1 可保留八路普通 DP。若八卡采用 TP2 + EP4 + ETP1，每卡的路由专家和 Engram 行数都会翻倍，即使普通权重和梯度理想减半，基线口径的静态显存也约 **82.7 GiB/卡**。本轮 TP2 采用原生独立专家网格，保留 EP8。 [Megatron 并行策略](https://docs.nvidia.com/megatron-core/developer-guide/0.18.1/user-guide/parallelism-guide.html)

## 原始基线功能

| 功能 | 本轮实现 |
|---|---|
| 激活重计算 | 语言和视觉 transformer 均启用原生逐 block 重计算。CUDA Graph 延后。 |
| Compile | 模型入口启用 `torch.compile`/Inductor，保留参数对象与断点键。Engram all-to-all、视觉 storage 重绑、GDN 输入准备及 MoE 的跨流元数据拷贝在 eager 中执行。打包边界的 `searchsorted` 使用原生 ATen 算子。 |
| Packing | 将两条独立 Action58 问答放入一个原生 THD 微批。mRoPE、注意力和 Engram 使用独立序列边界，图像和移位标签保持原配对。每卡 MBS=1 指一条 packed row。 |
| 固定长度 padding | 独立开关。组合配置固定每行 4,096 个位置，补齐用独立的无监督序列段，每段不超过 2,048 个位置。日志分别记录真实 token、计算位置和 padding。关闭 padding 可用变长 packing。 |

## 验证状态

- 按目标 EP8 拓扑在 8 个 CPU/Gloo rank 上用 meta 张量构造原生模型。核对了 **55,951,527,280** 个可训练参数与优化器分组逐一对应，Engram 行分片全部进入专家参数组，语言和视觉的重计算及模型入口 compile 均已接线。 [逐 rank 结果](../../../../tmp/qwen4-kickoff-v0.0.1/full-sft-meta-ep8.uc2oBv/optimizer-summary.json)
- CPU 项目测试 **122 项通过、13 项跳过**，锁定的 Megatron 环境通过 **9 项**契约测试，覆盖逐目标 token 损失归约、激活重计算和 Inductor。两进程 Gloo 验证 Engram 重复 ID、空接收及不等长请求。查表、梯度和 AdamW 更新与未分片参考一致。独立试验恢复了 Engram 行分片与 AdamW 状态，第二次更新逐位一致。
- 真实 Action58 CPU 对照跑通 2 个固定长度 pack、共 4 条问答。图像与网格、逐 token 标签和掩码、原生 mRoPE 及 PLE 的位置与逐条输入一致。QSA 确认每段可走稠密注意力。数据游标恢复后的下一批轨迹一致。 [对照结果](../../../../tmp/qwen4-kickoff-v0.0.1/packing-cpu-r1/result-v2.json)
- 新增 pack 数值对照。真实 Action58 输入经缩小版原生 PLE 和两路 Engram 分片，参数梯度相对逐条运行的最大绝对误差为 **3.82e-6**。原生 GDN 在 CPU 核参考下，对应误差为 **1.32e-6**。两项对照的补齐位置输入梯度为零。固定源轨迹审计已能检查配置长度、pack 边界和监督分母。 [PLE/Engram 对照](../../../../tmp/qwen4-kickoff-v0.0.1/ple-packed-numeric.qn24vb/result.json) · [GDN 对照](../../../../tmp/qwen4-kickoff-v0.0.1/gdn-packed-cpu.CK3iUS/result.json)
- 单卡 H100 上，原生 Megatron GDN 的 Inductor 前向与反向和 eager 对齐。FLA 的 gated backward 使用 TileLang 0.1.16，保留镜像的 Torch/Triton 版本。按训练配置的 128×128 头维度对照独立 FP32 递推，两组打包输入的前向与五项梯度最大相对 L2 误差为 **0.38%**。 [编译对照](../../../../tmp/qwen4-kickoff-v0.0.1/gdn-compile-cuda.SRWnzp/tilelang.log) · [FP32 对照](../../../../tmp/qwen4-kickoff-v0.0.1/gdn-compile-cuda.SRWnzp/tilelang-reference.log)
- 单卡 H100 上分开触发 MoE 元数据拷贝与等待。六项 CPU 结果均与独立计数一致，拷贝前后的编译图输出和梯度与 eager 对齐。 [跨流对照](../../../../tmp/qwen4-kickoff-v0.0.1/moe-stream-cuda.hN4gh1/run.log)

## 八卡断点验收

八张 H100 用三个真实 Action58 数据源完成两次全参更新，并从第 2 步恢复后完成第 3 步。每步 16 条问答、32,768 个计算位置。

| 更新 | 步时 | 有效 token | 监督 token | 全局 CE |
|---|---:|---:|---:|---:|
| 1，含冷编译 | 166.56 s | 9,922 | 1,964 | 1.331275 |
| 2 | 14.40 s | 14,498 | 5,343 | 1.189186 |
| 3，重启后 | 308.39 s | 15,606 | 5,783 | 1.037874 |

八个 rank 每步均观测到语言和视觉 block 反向重放。两次启动均产生 AOT 图，第 3 步每 rank 生成 **154** 张。Engram FP32 主权重中分别有 **17,022**、**18,037** 和 **30,024** 个采样值带非零梯度且发生变化。词嵌入相比初始权重有 **398 行**发生变化，续训后前两步的轨迹哈希一致。第 2、3 步检查点均校验通过，每份约 **730 GiB**，含模型、AdamW 状态和八份数据游标，保存分别耗时 **185.21 秒**和 **186.59 秒**。 [八卡训练日志](../../../../tmp/qwen4-kickoff-v0.0.1/full-sft8-smoke.Yl1Mby/detached.5ohZtM/train.log) · [词嵌入对照](../../../../tmp/qwen4-kickoff-v0.0.1/full-sft8-smoke.Yl1Mby/embedding-check.K5sdYb/comparison.json) · [三步打包与监督审计](../../../../tmp/qwen4-kickoff-v0.0.1/full-sft8-smoke.Yl1Mby/detached.yZS7nt/action58-independent-audit.json)

独立断点验收的第 2 步有效 MFU 为 **0.30%**，监督吞吐为 **371 token/s**。续训读回检查点约 **330 秒**，数据迭代器准备约 **322 秒**。第 3 步步时另含首批 Parquet 等待和冷编译。 [逐步性能](../../../../tmp/qwen4-kickoff-v0.0.1/full-sft8-smoke.Yl1Mby/detached.yZS7nt/step-metrics.json) · [单步 FLOP 核算](../../../../tmp/qwen4-kickoff-v0.0.1/mfu-shapes.upANBQ/v3-useful-mfu.json)

主权重 CPU→GPU 回拷和恢复时的 GPU→CPU 梯度拷贝按 64 MiB 临时缓冲分块，单卡对照均逐位一致。八卡开启了反向后释放闲置显存缓存和 `expandable_segments`。续训验收通过了原检查点的严格快照校验，测试入口载入提交 `50399ae` 的双向分块拷贝。 [主权重回拷](../../../../tmp/qwen4-kickoff-v0.0.1/optimizer-copy-cuda.yZVyY5/retest.log) · [梯度拷贝](../../../../tmp/qwen4-kickoff-v0.0.1/optimizer-d2h-cuda.CWY2uS/run.log) · [续训日志](../../../../tmp/qwen4-kickoff-v0.0.1/full-sft8-smoke.Yl1Mby/detached.yZS7nt/resume.log)

## 按 token 预算打包

原始 DDP+EP8 基线固定每包两条问答，4,096 位置来自 2 × 2,048。新增 `pack_token_budget`，独立配置每个本地微批的总长度。编码完成后按原采样顺序放入尽可能多的完整样本，下一个放不下的样本保留到下一包。每条问答保留独立的 THD 边界与 2,048 token 上限，剩余位置补齐且无监督。断点记录已提交的样本游标。数据预取上限按候选问答计数。 [8,192 位置预算配置](../../configs/run/full_sft8_budget.toml)

真实数据 CPU 对照中，4,096 位置的八个包共装入 31 条问答，填充率 **88.54%**。另一组对照用 8,192 位置跑了两包，各装 9 条问答，填充率 **96.64%**。两组都验证了装箱边界与恢复后一致的批次轨迹。 [4,096 位置对照](../../../../tmp/qwen4-kickoff-v0.0.1/provider_cpu_greedy_4096.json) · [两档预算对照](../../../../tmp/qwen4-kickoff-v0.0.1/budget-pack-cpu.UuLtal/result.json)

### 八卡全参 SFT，8,192 位置

两种配置各用三个 Action58 源的固定窗口，保持每步 8 个 packed row、合计 65,536 个位置。激活重计算、固定长度补齐和 CPU AdamW 均开启，性能试验关闭写盘。普通 DP8 和 DP4 各自切分数据流，实际批次随拓扑变化。表中取 12 步的第 5–12 步，显存为全程各卡已分配峰值。 [ZeRO-3+EP8 配置](../../configs/run/full_sft8_megatron_fsdp_ep.toml) · [TP2+EP8 配置](../../configs/run/full_sft8_tp_ep.toml)

| 策略 | 模型入口 compile | P50 / P95 步时 | 有效 token/s | 监督 token/s | Padding | 有效 MFU | 峰值显存 |
|---|---|---:|---:|---:|---:|---:|---:|
| Megatron ZeRO-3 + EP8 | 关 | 15.13 / 15.35 s | 4,259 | 1,363 | 2.27% | **1.287%** | 61.53 GiB |
| Megatron ZeRO-3 + EP8 | 开 | 15.64 / 16.11 s | 4,094 | 1,310 | 2.27% | **1.237%** | 60.40 GiB |
| TP2 + EP8 | 关 | 16.61 / 17.13 s | 3,812 | 1,325 | 2.95% | **1.140%** | 59.32 GiB |
| TP2 + EP8 | 开 | 16.74 / 16.91 s | 3,802 | 1,321 | 2.95% | **1.137%** | 60.72 GiB |

- **Megatron ZeRO-3 + EP8** 用 TP1、普通 DP8、专家 DP1，每个 rank 每步处理一包。普通 BF16 权重和 FP32 梯度由 Megatron FSDP 按 DP8 分片，前反向按需聚合。路由专家和 Engram 按 EP8 分别持有完整本地专家和本地表行。主权重和 Adam 矩驻留 CPU。首步前 PyTorch 已分配 39.16 GiB/卡。 [原生日志](../../../../tmp/qwen4-kickoff-v0.0.1/budget-strategies.7L1jBR/fsdp2-ep8-8192-eager/train.log)
- **TP2 + EP8** 用普通 DP4、语言序列并行 SP2、专家 DP1，每个 TP 组处理相同的一包，每步累积两包。普通线性层按 TP2 切分，未作 TP 切分的普通参数在组内复制。普通 DP4 用分布式 AdamW 保有优化器分片。独立 EP8 网格把路由专家和 Engram 分给八卡，ETP1 保持本地专家完整。首步前 PyTorch 已分配 47.06 GiB/卡。 [原生日志](../../../../tmp/qwen4-kickoff-v0.0.1/budget-strategies.7L1jBR/tp2-ep8-8192-eager-clean/train.log)

在这组 eager 对照中，ZeRO-3 的有效 token 吞吐更高，首步前少分配 **7.90 GiB/卡**，全程峰值比 TP2 高 **2.21 GiB/卡**。TP2 的全程峰值出现在初始化阶段。两种策略都保留 EP8 归属，专家与 Engram 的 BF16 权重和 FP32 梯度合计约 **36.81 GiB/卡**。首步前的差值主要来自普通参数的放置。训练峰值还包含激活、逐层参数聚合和算子工作区。

ZeRO-3 计时窗每包 **9–14 条问答**，共完成 628 条。`MFU = 12,252.07 TFLOP ÷ (120.2942 s × 8 × 989.4 TFLOP/s) = 1.287%`，沿用原始基线的有效 FLOP 口径。12 步全程 0 跳步、0 NaN，监督 token 加权重算的每步 CE 最大绝对误差为 **7.16e-8**。采样到早晚层注意力、路由专家、视觉塔、最终 mixer、LM head 和 Engram 的梯度及参数更新。两 GPU 的原生 FSDP+EP 另验证了专家、Engram 归属和优化器更新。八卡计时试验未写入检查点。 [计时](../../../../tmp/qwen4-kickoff-v0.0.1/budget-strategies.7L1jBR/fsdp2-ep8-8192-eager/step-metrics.json) · [MFU](../../../../tmp/qwen4-kickoff-v0.0.1/budget-strategies.7L1jBR/fsdp2-ep8-8192-eager/mfu.json) · [CE 与装箱审计](../../../../tmp/qwen4-kickoff-v0.0.1/budget-strategies.7L1jBR/fsdp2-ep8-8192-eager/trace-audit.json) · [两卡原生校验](../../../../tmp/qwen4-kickoff-v0.0.1/budget-strategies.7L1jBR/fsdp2-ep2-contract.uWEzR4/run-v2.log)

ZeRO-3 的编译版同样跑满 12 步，0 跳步、0 NaN。输入与 eager 对齐，计时窗无 Dynamo 重编译日志。相同的 12,252.07 TFLOP 实测用时 125.1367 秒，MFU **1.237%**，比 eager 低 0.050 个百分点，峰值低 1.13 GiB。编译版采样到了输入嵌入的权重更新。 [原生日志](../../../../tmp/qwen4-kickoff-v0.0.1/budget-strategies.7L1jBR/fsdp2-ep8-8192-compile-clean/train.log) · [计时](../../../../tmp/qwen4-kickoff-v0.0.1/budget-strategies.7L1jBR/fsdp2-ep8-8192-compile-clean/step-metrics.json) · [MFU](../../../../tmp/qwen4-kickoff-v0.0.1/budget-strategies.7L1jBR/fsdp2-ep8-8192-compile-clean/mfu.json) · [CE 与装箱审计](../../../../tmp/qwen4-kickoff-v0.0.1/budget-strategies.7L1jBR/fsdp2-ep8-8192-compile-clean/trace-audit.json)

TP2 计时窗每包 **9 条问答**，共完成 576 条。`MFU = 12,043.44 TFLOP ÷ (133.4815 s × 8 × 989.4 TFLOP/s) = 1.140%`。12 步全程 0 跳步、0 NaN，逐包验证两条 TP lane 的输入一致。每个逻辑包只计一次，显存峰值涵盖八个 rank。监督 token 加权重算的每步 CE 最大绝对误差为 **9.54e-8**。早晚层注意力、专家、视觉塔、最终 mixer、LM head 和 Engram 都有采样权重更新。两种拓扑首步可配对的四个包，答案平均 CE 最大绝对差为 **0.01055**。 [计时](../../../../tmp/qwen4-kickoff-v0.0.1/budget-strategies.7L1jBR/tp2-ep8-8192-eager-clean/step-metrics.json) · [MFU](../../../../tmp/qwen4-kickoff-v0.0.1/budget-strategies.7L1jBR/tp2-ep8-8192-eager-clean/mfu.json) · [CE 与装箱审计](../../../../tmp/qwen4-kickoff-v0.0.1/budget-strategies.7L1jBR/tp2-ep8-8192-eager-clean/trace-audit.json) · [首步 CE 对照](../../../../tmp/qwen4-kickoff-v0.0.1/budget-strategies.7L1jBR/tp-fsdp-eager-clean-initial-loss-parity.json)

TP2 的编译版也完成 12 步，0 跳步、0 NaN。计时窗无 Dynamo 重编译日志。相同的 12,043.44 TFLOP 实测用时 133.8323 秒，MFU **1.137%**。 [原生日志](../../../../tmp/qwen4-kickoff-v0.0.1/budget-strategies.7L1jBR/tp2-ep8-8192-compile-clean/train.log) · [计时](../../../../tmp/qwen4-kickoff-v0.0.1/budget-strategies.7L1jBR/tp2-ep8-8192-compile-clean/step-metrics.json) · [MFU](../../../../tmp/qwen4-kickoff-v0.0.1/budget-strategies.7L1jBR/tp2-ep8-8192-compile-clean/mfu.json) · [CE 与装箱审计](../../../../tmp/qwen4-kickoff-v0.0.1/budget-strategies.7L1jBR/tp2-ep8-8192-compile-clean/trace-audit.json)

每种策略的 eager 与编译版各有 96 个按哈希对齐的逻辑包。首步使用相同的初始权重和输入，ZeRO-3 的全局 CE 为 1.273497 / 1.272640，裁剪前梯度范数为 7.609 / 7.079。TP2 的全局 CE 为 1.231395 / 1.234198，梯度范数为 8.017 / 5.906。两种训练预设默认采用 eager，需复现编译版时在覆盖配置中设置 `[train]` 下的 `compile = true`。 [ZeRO-3 数值对照](../../../../tmp/qwen4-kickoff-v0.0.1/budget-strategies.7L1jBR/fsdp2-ep8-8192-eager-vs-compile-paired.json) · [TP2 数值对照](../../../../tmp/qwen4-kickoff-v0.0.1/budget-strategies.7L1jBR/tp-eager-vs-compile-clean-numerics.json)

历史测试的日志均保留。三次段错误都出现在周期全线程栈输出附近，包括已完成 7 步的 TP eager。标准训练入口复测禁用周期抓栈，四组均完成 12 步。 [早期 TP 日志](../../../../tmp/qwen4-kickoff-v0.0.1/budget-strategies.7L1jBR/tp2-ep8-8192-eager/train.log) · [CPython 相关记录](https://github.com/python/cpython/issues/158200)

复现原始 DDP+EP8 断点验收时，使用已验收的 Bridge 导入权重 `$INIT`，从 [full_sft8.toml](../../configs/run/full_sft8.toml) 启动。按张量大小估算，每份全参模型与 AdamW 状态约 730 GiB。

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True torchrun --standalone --nproc-per-node=8 \
  tools/train_megatron_cpu_merge.py --config configs/run/full_sft8.toml \
  --init "$INIT" --out "$OUT/full-sft8"
```
