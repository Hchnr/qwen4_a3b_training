# Qwen3.8-27B Action58 全参 SFT 计划

## 目标与起点

用 `Qwen/Qwen3.8-27B` 的 BF16 图文权重训练 Action58。沿用现有数据预处理，将 state 和 action 文本化，只监督动作回答和结束符。训练视觉塔、视觉合并层、语言主干、词嵌入和 LM head。首轮使用 `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`，对应 NVIDIA 已验证的 `Qwen35VLBridge` 转换。 [官方模型](https://huggingface.co/Qwen/Qwen3.8-27B) · [官方模型配置](https://huggingface.co/Qwen/Qwen3.8-27B/raw/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0/config.json) · [Megatron Bridge 验证](https://docs.nvidia.com/nemo/megatron-bridge/nightly/models/qwen/qwen3.8-27b.html)

从 Qwen4 各策略已验证的最佳配方继续，沿用 CPU AdamW、融合 CE、THD packing、长度预算、预取、重计算和批次广播接口。以新模型的官方权重初始化，后续训练在同模型的优化器和数据游标上做严格断点恢复。MFU 使用 Qwen3.8 的稠密层、GDN、分段注意力及真实视觉网格重新计数。 [Qwen4 测试基线](../v0.0.1_kickoff/report_v3_1223.md)

## 分布式与性能起点

Qwen3.8-27B 是稠密模型，有 64 层混合解码器、24 个查询头和 4 个 KV 头。原 EP8 路线的专家分片在本模型上没有对应张量，各策略使用 EP1。8 张 H100 上按稠密权重与梯度重新估算，再从长包候选开始测试。

| 路线 | 继承配置 | 八卡首个长包候选 |
|---|---|---|
| Megatron ZeRO-3 | DP8，CPU FP32 AdamW，融合 CE，逐层重计算 | 16,384 |
| Megatron TP + SP + DP | TP4、DP2 或 TP8、DP1，CPU AdamW，逐层重计算，验证 TP 组内批次广播 | TP4 16,384，TP8 32,768 |
| Megatron TP + SP + ZeRO-3 | TP2、DP4 或 TP4、DP2，使用支持 DP×TP mesh 的 Megatron FSDP v1 | 用单步显存建立容量上下界 |
| PyTorch FSDP2 | 复用现有训练入口和 Action58 数据接口，按层分片稠密模型 | 从可训练的长包起点验证 |
| Megatron DDP | TP1、DP8 配置校验，保留 DDP 与分布式优化器路径 | 依据整模型权重及梯度预算判断八卡能否跑全参，记录实测或配置限制 |

TP2 保留为配置选项。它在八卡上每 rank 仅 BF16 权重与 FP32 梯度就约占 77.6 GiB，优先测 TP4 和 TP8。使用同一初始权重和固定 Action58 源 27、30、52，先确认完整更新，再按峰值显存上探。按有效 MFU 选性能档位，单独记录可运行的包长边界。所有包内样本保持独立因果边界。

容量试验固定每包槽位和单样本上限，主要调整包长与各拓扑的最小 batch，记录完成全参更新的最大已测包长和最小失败包长。吞吐对照另保留稳态窗口。TP8 先用相同包长对照 worker 数与在途深度，记录取数、前反向、优化器和缓存阶段，并核对 fused AdamW 调用。

## 开发与验收

1. 新增模型配置和初始化路径。核对本地模型清单和模板，使用官方图文 processor 验证图像 token、结束符、标签移位与 padding 掩码。转换原始 checkpoint 并检查张量覆盖，包括明确处理当前 SFT 未使用的 MTP 张量。
2. 接入 Megatron DDP、TP/SP、ZeRO-3 及 PyTorch FSDP2 路线。保留全参数更新和既有检查点布局。验证 packed 的注意力及 GDN 分段、固定长度 padding、激活重计算、预取、融合 CE 和 CPU 优化器。Dynamic compile 先限于语言主干，验证实测视觉梯度及更新后再和 eager 比较。CUDA Graph 仍为后续可选项。
3. 跑通配置校验、真实 Action58 数据审计、两条主路线的八卡全参更新，再验证恢复的下一批样本、损失及优化器状态。按测试窗口记录实际包长及有效 token、步时、MFU、峰值显存、梯度探针和失败位置。FSDP2 或 DDP 分支独立列结果。

阶段结果追加到 [report_v1_1223.md](report_v1_1223.md)。现有 Qwen4 配方、原始日志及提交保留。先提交计划，随后分批提交并推送实现和实测数据。
