# Qwen3.8-27B Action58 SFT 进展

## 实现

- 训练包与公共入口改为 `qwen_sft`，仓内工具和测试同步迁移。Qwen4 的 PLE、QSA 和 EP 审计保留原有模型命名。
- 复用 Action58 的首帧与数据调度。State128 表示为有效维度和整数值文本，动作按行、时间和有效维度序列化。官方 Qwen3.8 图文模板关闭思考，只监督动作和结束符。
- Megatron TP/SP、DDP、ZeRO-3 和 PyTorch FSDP2 共用稠密图文模型和 THD packing。每包在固定 token 预算内填入完整问答，补齐位置独立分段且无监督。语言和视觉逐层重计算，语言主干可选 dynamic compile。CUDA Graph 暂缓。

## 测试条件与阶段结果

H100 SXM 80 GB，BF16，Action58 固定源 27、30、52，单条样本上限 2,048 token。TP 基线为 eager，开启逐层重计算、固定预算 packing、融合 CE、CPU AdamW 和 TP 批次广播。Megatron 锁定在 `5c5da12`，权重锁定在 `1d4bf0f2`。各路线均为 EP1。原始快照的 1,199 个张量和 18 个权重分片通过清单检查，TP4 Bridge 导入完成。SFT 使用其中视觉、语言和 LM head 权重。

| 路线 | 卡数 | SeqLen 每包 | 步时 P50 | 峰值分配 GiB | 有效 MFU | 状态 |
|---|---:|---:|---:|---:|---:|---|
| Megatron TP4 + SP，DP1 | 4 | 16,384 | 11.57 s | 51.02 | 10.82% | 2 次更新通过，计第 2 步 |
| Megatron TP4 + SP，DP2 | 8 | 16,384 | 14.11 s | 51.02 | 17.76% | 8 次更新通过，计第 2–8 步 |
| Megatron TP8 + SP，DP1 | 8 | 32,768 | — | — | — | 配置通过 |
| Megatron ZeRO-3，DP8 | 8 | 16,384 | — | — | — | 已启动 |
| PyTorch FSDP2，DP8 | 8 | 8,192 | — | — | — | 配置通过 |
| Megatron DDP，DP8 | 8 | 16,384 | — | — | — | 每卡仅 BF16 权重和 FP32 梯度约 152.9 GiB |

有效 MFU 使用实测稳态窗口的有效 FLOPs ÷（稳态步时之和 × GPU 数 × 989.4 TFLOP/s）。按有效文本长度、各问答段的因果配对数、GDN 状态维度和真实视觉网格计数。 [NVIDIA H100 规格](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)

八卡 TP4 稳态共 878,808 有效位置、139,203.02 TFLOP、99.02 s，padding 4.22%。估算计算量中稠密 MLP 占 64.8%，GDN 占 21.6%，语言注意力占 6.7%，LM head 占 4.8%，视觉占 2.0%。按各步最慢 rank 的中位数，前反向 10.11 s，含取数 0.66 s，优化器 3.25 s，释放缓存 0.71 s。

## 正确性

CPU 回归 146 通过、13 跳过，另启用 Megatron CPU 契约的定向检查 11 项通过。两个模型的官方 processor 均通过视觉 token 数、prompt 前缀和标签移位验证。八卡 TP4 每 rank 约 68.43 亿可训练参数，冻结参数为零。训练 trace 审计通过，重建 CE 最大绝对误差为 4.1 × 10⁻⁸。GDN、稠密 MLP、最后注意力层、视觉入口、视觉合并层和 LM head 采样到非零梯度与实际更新。跨策略数值对照和 GPU 断点恢复待测。

Bridge 初始化权重抽核 7 个张量，共 1,780,320 个 BF16 元素，重组 TP 分片后与官方权重逐字节一致。CPU 验证两条图文问答打包后的各段 MRoPE 与独立编码完全一致。原生注意力和 GDN 均接收同一组 `cu_seqlens`。

原始记录位于 `/share-mixed/project/eai_pwm/home/hcr/tmp/qwen38-v0.0.2.myeh1V`。
