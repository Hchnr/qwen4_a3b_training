# Qwen3.8-27B Action58 SFT 进展

## 实现

- 训练包与公共入口改为 `qwen_sft`，仓内工具和测试同步迁移。Qwen4 的 PLE、QSA 和 EP 审计保留原有模型命名。
- 复用 Action58 的首帧与数据调度。State128 表示为有效维度和整数值文本，动作按行、时间和有效维度序列化。官方 Qwen3.8 图文模板关闭思考，只监督动作和结束符。
- Megatron TP/SP、DDP、ZeRO-3 和 PyTorch FSDP2 共用稠密图文模型和 THD packing。每包在固定 token 预算内填入完整问答，补齐位置独立分段且无监督。语言和视觉逐层重计算，语言主干可选 dynamic compile。CUDA Graph 暂缓。

## 测试条件与阶段结果

H100 SXM 80 GB，BF16，Action58 固定源 27、30、52，单条样本上限 2,048 token。基准固定模式按源和 DP rank 重复起始窗口。Megatron 锁定在 `5c5da12`，权重锁定在 `1d4bf0f2`。各路线均为 EP1。原始快照的 1,199 个张量和 18 个分片通过清单检查，TP4 Bridge 导入完成。

TP 沿头或线性投影维度分权重，词嵌入和 LM head 沿词表分片，SP 沿序列分部分激活，DP2 同步梯度。ZeRO-3 采用 TP1，参数、梯度和优化器状态按 DP8 分片。两条基线均用 eager、逐层重计算、固定预算 packing、融合 CE 和 CPU FP32 AdamW。TP 组使用批次广播。

| 路线 | 卡数 | SeqLen 每包 | 步时 P50 | 峰值分配 GiB | 有效 MFU | 状态 |
|---|---:|---:|---:|---:|---:|---|
| Megatron TP4 + SP，DP1 | 4 | 16,384 | 11.57 s | 51.02 | 10.82% | 2 次更新通过，计第 2 步 |
| Megatron TP4 + SP，DP2 | 8 | 16,384 | 14.11 s | 51.02 | 17.76% | 8 次更新通过，计第 2–8 步 |
| Megatron TP4 + SP，DP2 | 8 | 49,152 | 19.58 s | 64.51 | 19.78% | 4 次更新通过，计第 2–4 步 |
| Megatron TP8 + SP，DP1 | 8 | 32,768 | 45.57 s | 30.75 | 11.33% | 8 次更新通过，计第 2–8 步 |
| Megatron ZeRO-3，DP8 | 8 | 16,384 | 15.27 s | 77.47 | 16.73% | 8 次更新通过，计第 2–8 步 |
| PyTorch FSDP2，DP8 | 8 | 8,192 | 6.43 s | 77.47 | 19.69% | 3 次更新通过，计第 2–3 步 |
| Megatron TP2 + SP + ZeRO-3 v1，DP4 | 8 | 8,192 | — | — | — | 第 1 步通过，第 2 步显存不足 |
| Megatron TP2 + SP + ZeRO-3 v1，DP4 | 8 | 6,144 | — | — | — | 已排队 |
| Megatron TP4 + SP + ZeRO-3 v1，DP2 | 8 | 16,384 | 3.62 s | 70.98 | 17.73% | 2 次更新通过，计第 2 步 |
| Megatron TP4 + SP + ZeRO-3 v1，DP2 | 8 | 20,480 | 4.36 s | 72.05 | 18.59% | 2 次更新通过，计第 2 步 |
| Megatron DDP，DP8 | 8 | 16,384 | — | — | — | 每卡仅 BF16 权重和 FP32 梯度约 152.9 GiB |

横线表示该指标尚无实测值，各行的状态列区分运行、待测和显存限制。表中 SeqLen 是试验的固定包长。

TP + ZeRO-3 使用支持 DP×TP mesh 的 Megatron FSDP v1。Megatron FSDP v2 保留 TP1 路线。下一轮容量目标为 TP4 + DP2 65,536、TP8 131,072、ZeRO-3 v2 17,408、PyTorch FSDP2 12,288。容量结果按完成全参更新的最大已测包长和最小失败包长记录。

有效 MFU 使用实测稳态窗口的有效 FLOPs ÷（稳态步时之和 × GPU 数 × 989.4 TFLOP/s）。按有效文本长度、各问答段的因果配对数、GDN 状态维度和真实视觉网格计数。 [NVIDIA H100 规格](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)

八卡 TP4 稳态共 878,808 有效位置、139,203.02 TFLOP、99.02 s，padding 4.22%。估算计算量中稠密 MLP 占 64.8%，GDN 占 21.6%，语言注意力占 6.7%，LM head 占 4.8%，视觉占 2.0%。按各步最慢 rank 的中位数，前反向 10.11 s，含取数 0.66 s，优化器 3.25 s，释放缓存 0.71 s。

TP4 的 49,152 档每步处理 4 包，使用 8 worker 和 128 条预取。稳态 padding 1.12%，采样设备峰值 71.26 GiB。取数耗时 1.08 s，优化器耗时 3.54 s，其中实际 fused AdamW 调用耗时 2.89 s。

ZeRO-3 稳态共 887,757 有效位置、140,816.53 TFLOP、106.34 s，padding 3.24%。分片完成后 rank 0 已分配 19.22 GiB，权重重建峰值为 77.47 GiB，稳态采样设备峰值为 77.08 GiB。前反向 9.36 s，含取数 0.26 s，优化器 3.63 s，释放缓存 2.66 s。

TP 路线的原生混合优化器和 ZeRO-3 v2 的 CPU shard 优化器均使用 fused CPU AdamW。TP8 32,768 的稳态前反向 41.34 s，其中取数 15.81 s，约占整步 35%。优化器 3.70 s，约占 8%。同包长复测把批次拥有者的 worker 从 4 调到 12，在途样本上限从 96 调到 384。

同一份数据的独立 CPU 取数验证中，排除第 1 包后，TP8 单包取数中位数从 6.03 s 降至 2.14 s。8 包的输入 token 摘要逐包一致。八卡稳态复测已排队。

PyTorch FSDP2 稳态测到 126,317 有效位置。GPU fused AdamW 耗时 0.15 s，取数 0.14 s，稳态采样设备峰值为 79.10 GiB。该路线用 GPU 优化器分片，表中的峰值分配包含启动时的权重重建。

TP4 + ZeRO-3 v1 每步处理 2 包。16,384 档采样设备峰值 76.10 GiB，第 2 步 GPU fused AdamW 阶段约 0.06 s。20,480 档采样设备峰值升至 78.88 GiB，继续上探 21,504。

TP4 的 16,384 档开启 dynamic compile 后，首次前向在 GDN 的 gated norm 参数绑定处出错。修复将 norm 调度留在 eager，语言其余可编译操作保留 dynamic Inductor。锁定版 CPU compile 测试 6 项通过，八卡复测已排队。表中的性能均来自 eager 基线。

## 正确性

CPU 回归 151 通过、13 跳过，另启用 Megatron CPU 契约的定向检查 11 项通过。两个模型的官方 processor 均通过视觉 token 数、prompt 前缀和标签移位验证。八卡 TP4 每 rank 约 68.43 亿可训练参数，冻结参数为零。训练 trace 审计通过，重建 CE 最大绝对误差为 4.1 × 10⁻⁸。GDN、稠密 MLP、最后注意力层、视觉入口、视觉合并层和 LM head 采样到非零梯度与实际更新。跨策略数值对照和 GPU 断点恢复待测。

Bridge 初始化权重抽核 7 个张量，共 1,780,320 个 BF16 元素，重组 TP 分片后与官方权重逐字节一致。CPU 验证两条图文问答打包后的各段 MRoPE 与独立编码完全一致。原生注意力和 GDN 均接收同一组 `cu_seqlens`。

ZeRO-3 的 273.57 亿参数均可训练。八卡 trace 审计通过，重建 CE 最大绝对误差为 1.0 × 10⁻⁷，也抽到了词嵌入的非零梯度和更新。

PyTorch FSDP2 的三步 trace 审计通过，重建 CE 最大绝对误差为 1.4 × 10⁻⁷。视觉、视觉合并、词嵌入、GDN、稠密 MLP、注意力和 LM head 均采样到权重变化。

TP2 + ZeRO-3 v1 首次运行到首步优化器之后，审计回调因额外包装层读取了错误的视觉调用数。修复后按实际图文模型记录前向次数和 TP lane，相关 CPU 契约 6 项通过。

TP4 + ZeRO-3 v1 双步 trace 审计通过，重建 CE 最大绝对误差为 6.5 × 10⁻⁸。rank 0 约持有 34.22 亿本地参数元素，全局 273.57 亿参数均可训练。

58 个数据源各抽一条真实图文窗口，都通过两行动作序列化和预算校验。加权单样本长度 P50 为 703、P95 为 1,414，最大 1,460 token。

原始记录位于 `/share-mixed/project/eai_pwm/home/hcr/tmp/qwen38-v0.0.2.myeh1V`。
