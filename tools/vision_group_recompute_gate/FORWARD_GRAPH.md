# 27 层视觉初始前向 CUDA Graph 门槛

`gate.py --forward-graph` 使用两张 H100、完整 27 层视觉 decoder、真实 17,520 patch 的 Action58 图像和完整视觉 checkpoint。三种整图排列保留各自的 THD 帧边界。两路原生 group3 对照通过既有 1.5% 相对 L2 加 1e-8 RMS 条件后才运行候选。此门槛覆盖 GPU FP32 主权重和矩的 AdamW、GA4、3 次更新。训练的 TE 低位主权重优化器和完整图文模型需另行验证。

每次原生 Megatron checkpoint 的初始 no-grad 前向重放对应三层图。反向时 checkpoint 调用原生有梯度的重算，使用原来的模型参数、RNG 恢复和 FSDP hooks。快照模型拥有独立的 BF16 参数和固定存储地址，从 FSDP 已展开的原生权重逐次更新刷新。图池按真实布局区分，每池按相同顺序重放 9 图，checkpoint 只接收池外克隆后的输出。

候选比对首个更新每个微批九个 group 输出指纹，检查 checkpoint 初始/重算的组边界 RNG、外部 RNG 和未来抽样、所有局部梯度、BF16 权重及 FP32 优化器状态。记录峰值显存、分配重试、捕获/重放次数和权重刷新。原生 A/B 超出既有约束时保留 `INCONCLUSIVE_BASELINE`，候选不运行。图捕获、RNG、输出或数值失败保留原日志。独立视觉图形状固定为 17,520 patch，训练 trace 的最重布局 27,288 patch 和八卡整步需另测。

通过节点调度后，在节点本地使用固定源码归档、完整真实图像 fixture 和本地 DCP 路径。保持当前训练的 pinned PyTorch、Megatron、Transformer Engine，使用独立节点 `benchmark.lock`。

```bash
"$python" -m torch.distributed.run --standalone --nproc-per-node=2 \
  tools/vision_group_recompute_gate/gate.py \
  --config configs/run/qwen35_bf16_16128_g32_core24_attn8_vgroup3_strided_gate_dynamo16_decoder_slab_validate24.toml \
  --checkpoint "$local_dcp_iteration_dir" --fixture "$local_action58_fixture" \
  --fixture-sha256 "$verified_fixture_sha256" --scratch "$fresh_node_local_result_dir" \
  --layout full --layers 27 --updates 3 --forward-graph
```
