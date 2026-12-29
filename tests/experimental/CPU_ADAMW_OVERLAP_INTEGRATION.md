# CPU AdamW 双缓冲：训练接线前的约束

本分支包含默认关闭的 no-checkpoint 诊断接线。不得将其用于生产或恢复；
性能微基准不是整步训练结果，真实 180B 对照与 16 rank 验证尚未完成。

已接入 `BucketedCPUShardAdamW`：原有全局 finite/norm/clip 必须先完成；
参数 group 超参数同步、全部待更新 shard 的 shape/dtype/alias 和容量校验，
以及两个 staging buffer 的分配，都必须发生在现有的第二次 WORLD 分配投票
之前。所有 rank 均通过投票后才能做任何更新。`pageable_master` 应明确拒绝，
并在投票前检查 pinned master 和 staging；全部失败通过同一投票传播。

构造 bucket 时保留现有 group 和遍历顺序、`grad is None` 语义，以及每个
参数恰好更新一次。调用 `_validate` 之前不能像原实现那样清空
`_cpu_optimizer.param_groups[*]['params']`，因为它用这些参数确认归属；
外层也不能先绑定其他 master.grad。调用侧捕获所有失败后保持 `poisoned`
并通过既有 launcher/分布式失败路径中止，不发布 checkpoint、不继续 step。
保持 `pending_global_commit` 到原有 WORLD commit 完成为止。

在入参被创建后、调用执行器前，证明 current CUDA stream 已等待全部生成和
归约梯度的 FSDP/NCCL streams。返回时两个异步流均已同步；但如果 CUDA
context 本身损坏，`finish` 只能尽力同步，不能保证回滚或安全继续。梯度、
参数、master、临时 BF16/FP32 转换缓存等引用及源分片必须活到同步完成。

已归档的 GA1 几何里 16 rank 最大单 shard 梯度为 333,987,840 B，可容纳于
1 GiB 单桶；两块 1 GiB staging 总量每 rank 2 GiB。该结果仅适用于这次
参数布局，不得跳过现场重新校验，也不保证 CPU pinned 或 GPU 临时空间充足。

最低验证顺序：真实 CUDA 多流/故障正确性 → 有界显存及 pinned 的单卡微基准
→ 实际 FSDP tiny 双卡 → 16 rank 分布式 finite/commit/failure 与恢复 →
180B 实际配方 A/B。compare 所有参数和 FP32 master/m/v/step；失败、异步
流异常和对端退出均不得发布检查点。真实运行记录两节点 memory/PSI、峰值
HBM/pinned、D2H/Adam/H2D 时间及端到端 MFU。微基准不能当训练 MFU。
