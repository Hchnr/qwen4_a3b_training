# Qwen3.5-9B BF16 输出头显存与流式归约分析（2026-12-29）

本说明只读分析，未修改实现或运行 GPU。数字使用 GiB（2³⁰ 字节）；所有节省量均为张量大小或不同配方的历史观测，不代表当前全模型峰值实测或端到端提速。当前 16K 最佳筛选为单机 DP8、GA4、固定 16,128、BF16 全词表 masked head `chunk_rows=4096`、FSDP2 head 单权重直接 AllGather，24 步第 5–24 步 **46.246%、7.123 秒/步、allocated/reserved 70.650/75.795 GiB**；完整模型数值等价待复核。其参数配置见 `$B/master-profile-16128-core24-attn8-headag-rank06-1229a-capture/native_config.json`，其中 `$B=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe`。profile 使用同配方 8 步，不能当正式吞吐。

## 输出头的实际尺寸与生命周期

从初始化 checkpoint 元数据确认输出权重为 BF16 `[248320,4096]`；这与 tokenizer 部分日志中的数字不同，以下均按真实权重。每 microbatch 的 hidden 为 `[16128,4096]`。每卡头部数据：

| 张量 | 大小 |
|---|---:|
| 完整 BF16 权重或完整 BF16 dW | 1.894531 GiB |
| 完整 FP32 dW | 3.789063 GiB |
| 4096 / 2048 / 1024 行 BF16 全词表 logits | 1.894531 / 0.947266 / 0.473633 GiB |
| 完整 BF16 dX | 0.123047 GiB |
| DP8 单个词表 shard 的 BF16 / FP32 权重梯度 | 0.236816 / 0.473633 GiB |

`src/qwen_sft/megatron/masked_head.py` 在**前向**分配一份完整 FP32 `dw`，依次对 4096 行 chunk 用 TE `general_gemm(... accumulate=start>0)` 累加；对所有行的 CE 及监督掩码计算保持原有语义，同时写入 BF16 `dx`。最后释放本轮 `delta`，创建 BF16 `dw.to(weight.dtype)` 并把它和 `dx` 保存供反向。即 FP32 dW 与 BF16 保存副本在转型时共存；反向返回 `dw * scalar_grad`，再由 FSDP 处理。CUDA CE 使用 TE `overwrite_input=True`，反向将梯度写回保存的 logits 缓冲区，不能把 logits 和 delta 当两份完整 chunk 相加。临时 workspace、异步事件、allocator 重用及实际其他层驻留均须实测。

因此，4096→2048 仅将**单份 logits**缩小 0.947266 GiB，4096→1024 缩小 1.420898 GiB；而 dw 转型阶段的 3.789+1.895 GiB 不因减小行块而改变。这说明单靠调小行块无法证明至少节省 2 GiB；甚至总峰值不一定随该张量下降。16,128 行分别形成 4、8、16 个 chunk；2048 相比 4096 在 GA4 下每步多 48 次投影/dX/dW GEMM 和 32 次 CE 前后向调用，具体耗时未测。

真实 trace 的 rank 0/6 两步：全部 GEMM 时间并集 4.706/4.727 秒/步，CE kernel 并集约 41.30/41.15 ms/步；前者未能可靠归因到 head，后者不包括 head GEMM。旧近邻 trace 的 head GEMM+CE 约 568 ms/步，仅供数量级参考，不能作为当前配方严格上下界。见 `$B/master-profile-16128-core24-attn8-headag-rank06-1229a-capture/analysis.md` 及 `summary.json`。

## 已有对照与失败，不应重复误报

| 历史证据 | 指标与边界 |
|---|---|
| 旧 4096 行 masked head vs 未分块 native logits | allocated 68.65→66.66 GiB，reserved 72.26→68.59 GiB，8.222→8.284 秒/步。比较的是旧 native→4096，不能将其节省再算到当前 4096 基线上。 |
| 旧 2048 masked chunk vs 4096 | worker `worker-16128-flashqla-core21-compact-lrope-visionstack-hc2048-recovery1741`：45.236%、7.28229 秒、allocated/reserved 72.874873/75.814453 GiB，rank 5 计时窗重试 9 次；master 的 4096 基线 `master-16128-flashqla-core21-compact-lrope-visionstack-recovery1741`：45.690%、7.20984 秒，72.874880/75.814453 GiB。跨节点不能归因时差，但这组历史记录的 allocated 和 reserved 峰值几乎相同，未出现 ≥2 GiB 的观测节省；并非当前 46.246% 配方的配对试验。 |
| 2048 + head 常驻 | `master-16128-flashqla-core21-compact-lrope-visionstack-hc2048-headres-recovery1741`：26.829%、12.27845 秒、72.919/75.826 GiB，各 rank 计时窗重试 69–76 次。与基线同时改变 chunk 和常驻，不可单独归因。 |
| 旧 `head_ce_chunk_rows=2048` 的词表重算实现 | 与现在 `masked_head_chunk_rows=2048` 不是同一算法；旧 worker 62.66 vs 68.65 GiB，但 8.460 vs 8.222 秒。另一 mix8 组合 23.044 秒并有重试。说明重算的吞吐风险，并非当前直接对照。 |
| DP-vocab 分片配方组合 | 相同 master pack 指纹下，`master-16128-flashqla-core21-compact-dpvocab-attn4-recovery1741` 为 45.160%、7.294495 秒、70.285532/75.306641 GiB；`master-16128-core21-headag-attn4-validate24-1229a` 为 46.054%、7.152900 秒、72.153054/75.541016 GiB。表面上 allocated 少 1.868 GiB、慢 141.6 ms，但配置还改变了 head prefetch/unshard、RoPE、视觉 FSDP 与 AllGather 等，不是 head 单因素对照，亦非 46.246% 基线。更早出现过更大显存节省并减少 allocator 重试，同样不能外推当前配方。 |
| 旧 32K CCE | 显存节省但该组合 25.662%、13.074 秒，较其旧 native 慢约 2.36 秒；长度、配方不同，无法推断当前 16K 结果。 |

原始审计在 `$B/<上述 label>-analysis/replay-audit.json`，报告历史记录见共享仓库 `plans/v0.0.3_qwen35/bf16_50_1228.md`。以上所有旧结果用于排重与提出风险，不作为当前性能收益。

## FSDP2 归约衔接

该 head 是独立的单权重 FSDP 组；当前启用 `skip_masked_head_backward_unshard`，因为自定义反向使用前向已算出的 dx/dw。标准配置无 FP32 梯度归约策略：反向产出 BF16 全量未分片 dW，PyTorch FSDP2 `foreach_reduce` 先按 rank 打包复制进同尺寸 BF16 ReduceScatter 输入，清除其未分片梯度列表，再在通信流上做 BF16 NCCL AVG，得到本 rank 0.236816 GiB shard 并按 GA 累加。`calculate_per_token_loss=true`，最终在 GA 后由 `_torch_fsdp2_token_normalization` 按全局 token 数及 DP mean 语义缩放 shard；不能提前省略这一步。实际 scalar gradient 来自 autograd、optimizer scale 和调度，默认 FP32 optimizer scale 是 1，但实现不能无条件假定 scalar 永远为 1。

现有 profile 对 copy-in 的采样是 rank 0/6 每步各 273 次 `chunk_cat`，满足单 tensor 布局条件的 8 次 kernel 合计 11.70/11.61 ms/步；这不是零拷贝正确性证明，也不是端到端节省。详见 `/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-fsdp-copy-diag-1229/docs/qwen35_fsdp_rs_copyin_diagnostic_1229.md`。若单权重布局及通信缓冲区事件生命周期均验证成立，直接用原 BF16 梯度作 RS 输入，理论上省去一次 **1.894531 GiB** pack 分配，但严格小于 2 GiB，而且发生于反向，不能消掉前向完整 FP32 dW。原始梯度必须留到 RS event 完成，维护 stream ownership、FSDP hooks、rank 顺序和 GA 累加；未证明能减少全模型峰值或提高吞吐。

## 按 vocab 分片流式 dW 的可行性与代价

单次正常遍历每个行块时，若要严格保持“每个权重元素先对全部行块 FP32 累加、然后转 BF16、乘 scalar、跨 rank BF16 AVG”的顺序，就必须同时保存全词表 dW，合计仍是 3.789063 GiB。每个行块先做 ReduceScatter 再累加会改变 BF16 舍入与跨 rank 归约顺序，不能称为相同梯度。

可研究的两遍方案，**只是待验证设计，不是实现或保证**：

1. 第一遍保留当前完整词表投影、所有行 CE、dx 与原始 full-vocab softmax 统计量；不能只算监督行而静默改变逐行 loss 和非有限值审计。记录计算 delta 所需的原始 stats、mask 与标签，不能自行改变 CE 定义。
2. 再按 8 个 vocab stripe、每个 31,040 行逐块重新投影，仅用第一遍 full-vocab stats 构造该 stripe delta，在 FP32 中依同样行块顺序累加该 stripe dW，再转 BF16 写入完整 rank-major buffer。一个 FP32 stripe 0.473633 GiB、完整 BF16 buffer 1.894531 GiB，相比原 FP32 全量加 BF16 全量，头部两类张量的**账面**峰值差为 3.315430 GiB；须加回新 workspace、重算投影、原始输入、异步通信及 allocator 碎片，且只有当对应生命周期覆盖全模型峰值才可能实际释放这些空间。
3. 反向收到真正 `scalar_grad` 后，先保持原 FSDP BF16 RS 和 token 归一化以建立数值参照；另行验证后才考虑 direct RS 与分波。GEMM 的词表维变小会改变 kernel 选择、FP32 舍入；TE 的 softmax stats、忽略标签、mask 及浮点 NaN 路径也可能不同，因此即使代数一致也不能承诺逐位相同。

此方案重新计算一次完整词表投影：单卡单微批约 **32.808 TFLOP**，DP8/GA4 合计约 **1.050 PFLOP/步**，这是额外物理计算而非有效 FLOPs/MFU。当前每微批 4 次投影、4 次 dX 和 4 次 dW；分 8 stripe 且仍按 4 个行块时，另有 32 次窄投影，dW 从 4 次变 32 次，另有分块 delta kernel，调度和 GEMM 效率均可能明显变差。即使账面显存足够，**没有证据能不降现有吞吐**。

保持一次整头 RS 时，每 rank 每微批逻辑输入 1.894531 GiB、输出 0.236816 GiB，GA4 为 4 次、输入合计 7.578125 GiB；这些是 API 逻辑输入量，不是网线上字节。如果按每个目的 shard 再分 8 波，每波 rank-major 输入 0.236816 GiB、输出 0.029602 GiB，对应每波 FP32 stripe 0.059204 GiB，GA4 会变 32 次 RS，逻辑输入量总和不变，但 launch、NCCL 算法、重叠和浮点规约顺序可能改变。更关键是 forward 产生结果时尚未拿到反向 scalar，且标准 FSDP 的梯度、参数钩子和 GA 状态尚未完成；直接在前向预先 RS 或绕过 FSDP 并不能保证最终梯度。需要严格设计跨 stream/event 生存期与所有 rank 同步顺序，避免死锁并验证缩放、GA 和 checkpoint 语义。

现有 `dp_vocab_head.py` 是不同设计：all-gather 所有源 hidden/label、按本 rank 的 vocab shard 投影，TE 用跨 rank CE，并对 dx 通信；它保存 `[8, local_vocab, hidden]` 的 BF16 `source_dw`（仍约 1.895 GiB）并维护局部 FP32 dW（0.474 GiB），同时引入其他 activation/通信缓存。不能把上述两遍方案的节省或单头 FSDP 归约行为直接套给它。

## 决策与下一门槛

当前没有经过同节点、同输入、同配方验证的方案，同时证明 **释放 ≥2 GiB** 与 **不降低 16K 吞吐**。小行块和直接 RS copy-in 各自的可识别张量上限不足 2 GiB；两遍词表分片账面潜力超过 2 GiB，但新增投影与大量小 GEMM，且精确最终梯度、通信和峰值尚未验证，应低于已证实热点的优先级。

若后续资源允许，应先为原始方案加入逐阶段 allocated/reserved/重试与 stream 生命周期采样，确定全模型峰值是否真的在 dw 转型或 FSDP pack 处；再在双原生基线下验证同输入逐行 loss、dx、各 rank BF16 dW、GA4 后归约 shard、FP32 master 与 Adam 两矩，包含非 1 scalar、非有限值、zero/ignore mask、数个更新和 checkpoint；明确容差而不是声称逐位相等。只有通过这些门槛后，才使用同节点同 pack 的 24 步配对同时比较真实有效 MFU、步时、峰值和 allocator 重试；若重算的 head 代价超过减少 checkpoint 的收益，则停止。
