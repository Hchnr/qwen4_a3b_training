# 视觉下一微批提前前向：CPU/Gloo 可行性诊断

2026-12-29，限定 CPU；无 GPU、无 Qwen 权重、未修改正式训练代码，也不推断吞吐。研究的问题是当前 BF16、FSDP2 DP8、GA4、视觉栈单 owner 常驻策略能否直接将下一微批视觉前向提到当前语言计算期间。**结论：现有钩子不能直接这样重排；串行修正钩子状态在玩具模型成立，但不代表真实并发可用。**

## 当前源码事实

`src/qwen_sft/megatron/fsdp.py` 的 `_init_with_vision_stack` 检查视觉 decoder 整栈为一个 FSDP2 owner，内部不再嵌套 FSDP；当前配置 `torch_fsdp2_vision_stack=true`、`torch_fsdp2_accumulate_vision_layers=true`。`_torch_fsdp2_delay_global_reduce` 注册**根模型 forward pre-hook**，按根 forward 次数取模 GA4：第 1–3 次将 vision owner 的 `set_requires_gradient_sync(False)`、`set_reshard_after_backward(False)`，第 4 次均设 True，跨后向保留前 3 次非分片梯度后在第 4 次归约。`set_reshard_after_forward(False)` 令视觉权重跨微批驻留。`final` 是模块状态而不是与每个 microbatch 的 autograd 图绑定的属性。

按现有全模型 forward/backward 交替，顺序是 `V1 L1 B1 V2 L2 B2 V3 L3 B3 V4 L4 B4`，其中视觉归约发生于 B4。仅看一次提前的交错 `V1 L1 V2 B1 L2 V3 B2 L3 V4 B3 L4 B4`：V4 对共享状态设置 True 时 B3 尚未完成，所以 B3 和 B4 都看到 True；多出的归约、早期 reshard 和不同 BF16 累积顺序可能影响梯度。这里的 V 是逻辑根 forward 的视觉部分，直接在实际模型中拆分根 forward 还会涉及原代码调用边界、全局 pre-hook 次数和 FSDP 层次，不能只调用视觉 decoder 就认为实现了相同调度。

训练快照包含视觉 1 层一组的完整重计算；真实 TE 分块、逐帧 THD、动态图、参数版本、预取、随机生成器和多流均比此诊断复杂。没有证据支持直接重入或线程并发地调用共享视觉 owner。

## 两 rank 实验与结果

`gloo_schedule.py` 使用当前容器 `torch 2.12.0a0+0291f960b6.nv26.04.48445190`、2 rank CPU Gloo、真实 `fully_shard` owner、`nn.Linear(8,8)`、GA4、两次 SGD 更新；通过包装 `dist.reduce_scatter_tensor` 捕捉每 rank 的调用及 B 阶段。标志由模拟根 pre-hook 设置，既测确定性也测视觉/语言各消耗随机数，分别测试普通 forward 和 vision 内 `checkpoint(... use_reentrant=True, preserve_rng_state=True)`。玩具模型无真实语言 FSDP owner、TE、图像分帧、Adam、GPU stream 或 FSDP 包装的真实模型根节点，因此**不构成 Qwen/GPU 训练等价证明**。

| 顺序 | 两 rank 每步 RS 及观察 |
|---|---|
| 基线 V1 L1 B1 … V4 L4 B4 | B4 一次；两次更新的共享权重版本各推进一次。 |
| 上述直接 lookahead | B3、B4 各一次；随机数据下两 rank 最终 shard 梯度与基线不逐位相同，确定性数据第 2 步 rank 0 也出现差异。个别场合最终梯度相等不表示归约时机一致。 |
| lookahead、在每个 B 前以其逻辑编号串行重设 vision 标志 | 只在 B4 归约一次；本例逐微批中间梯度、最终 shard、两次 SGD 参数、版本、视觉/语言随机值及全局随机状态均与基线逐位相同，包括重入 checkpoint。该方案仅是**单线程串行状态对照**，不测试 forward 和 backward 同时运行，也不证明 FSDP 公共 API 允许生产中这样设置。 |
| 把 V(i+1) 放在 L(i) 前 | 两处均消耗默认 RNG 时，视觉和语言分到的每微批随机值均变化；两步结束时全局 RNG state 却仍相同。最终状态相同不足以保证每微批随机轨迹相同。 |

checkpoint 随机案例中，各微批两次视觉调用（初始 forward 和 reentrant 重算）的实际随机数在对应实验内一致。此结论只覆盖 CPU 默认 generator 与该玩具检查点，不能推广至 TE 私有 RNG、CUDA generator、其他 kernel 或多线程 RNG。

在安装的 PyTorch FSDP2 `_fsdp_state.py` 中，`_pre_forward` 在 owner `_training_state == PRE_BACKWARD` 时把前向作为激活 checkpoint 重算路径处理；`_root_post_backward_final_callback` 又会遍历并重置共享 context 中的各 FSDP state。真实的视觉前向和视觉反向同时进入共享 owner 时，不能假设其被正确区分、hook 按图隔离或参数不会提前 reshard。多 stream 还必须有明确的权重、activations、allocator/event 所有权及跨 rank collective 一致顺序。第 4 微批与下一个优化器 step 之间更不能提前读取待更新权重。

## 复现

```bash
PY=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python
"$PY" -m torch.distributed.run --standalone --nproc-per-node=2 \
  tools/vision_overlap_cpu/gloo_schedule.py > /tmp/q35-vision-overlap.json
"$PY" tools/vision_overlap_cpu/audit.py /tmp/q35-vision-overlap.json
```

本次原始完整 JSON、stderr 与审计保存在 `/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/cpu-vision-overlap-1229/`。原始 JSON SHA-256 `1ec6f47a340386e8e1f53b091f6ac854c9e1dc0498ba9e4da87b0201436633b1`；`observed-summary.json` 为审计结果。测试验证的是上述观察和差异，不是对生产并发的验收。下一步应先有明确不会同时踩共享 owner/FSDP context 的设计，再补充真实根层级、重入检查点、跨 rank 序列、所有梯度/优化器状态和 RNG 的门槛；当前不设计或启动生产并发。
