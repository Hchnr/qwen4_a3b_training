# Qwen3.5 视觉 checkpoint 三层分组：GPU 数值预筛

这是一个独立两卡 GPU **诊断**，不是性能测试。先比较分组 1 的 native A/B，再比较分组 3 的 candidate/A。模型是视觉子图，使用真实 Action58 图片、checkpoint 前 3 或全部 27 层视觉 decoder 权重；patch embedding 与 merger 为各 lane 相同随机初始化，不是完整 checkpoint 视觉塔，更不是完整图文模型。默认 BF16、静态编译视觉块、像素不求梯度、FSDP2 两卡单视觉分片单元，GA4、3 次 GPU fused torch AdamW 更新，独立 FP32 master 与 FP32 moments。此优化器不是生产 TE 低位主权重实现；完整 8 卡训练与生产优化器仍需单独验证。

每微批使用固定种子的非均匀逐 token/通道上游梯度，记录输出、所有本地参数梯度、全局梯度范数、BF16 权重、FP32 主权重及 Adam 一二阶矩。逐层记录逻辑 forward 和 checkpoint replay 的前后 CPU/CUDA/Megatron RNG，包含 tracker 类型及 graph-safe 标志；检查同层 forward/replay、A/B 与 candidate/A 轨迹，并取样随后随机数后恢复状态。FSDP 单元在前 3 微批保持参数，最后一微批后重分片；输入包含不同帧排列。单 tensor 以 **1.5% 相对 L2 + 1e-8 RMS** 为预先固定的局部筛选条件，同时保留最大及 P99 绝对误差、P99 相对误差与非有限值计数。任一 rank 的 baseline A/B 或 RNG 不满足时，结果为 `INCONCLUSIVE_BASELINE`、不运行候选；之后候选不满足时为 `FAIL_CANDIDATE`。`PASS_LOCAL` 仅为该子图门槛，不证明真实训练收敛或完整模型等价。

诊断 hooks、RNG 状态读取、同步与 CPU 快照可能造成 graph break 和大量额外开销；不能拿此结果计算 MFU、判定生产 compile 范围或估计峰值收益。实际峰值与运行时间未知，尤其 27 层会在主机保存大量参数与优化器对照快照；监控内存和各节点退出状态。

## 三档、不可跳过的顺序

1. `small 3`：真实 pack 中的两张完整图及其拼接，3 层；用于早期排查。
2. `full 3`：固定 fixture 的 **全部 18 图 / 17,520 patch**，保留原顺序及其他整帧排列，3 层；不能用小图代替真实形状检查。
3. `full 27`：同样完整 18 图，27 个 checkpoint decoder 层；仅在第 2 档两 rank 均通过后运行。

2 卡、视觉子图和较短帧布局仍不能代表单节点 DP8、真实语言 mRoPE、全部视觉 checkpoint 参数或完整多模态反向；各档均无 FP8、无 CPU offload。实际生产配置还由 pre-wrap guard 限定已构建 decoder 恰好 27 层、空 deepstack、单节点 world=local=8 和实际 GA4。

## 固定归档与运行

在独立工作树提交后，以**确切 commit** 创建 `git archive`，计算 SHA256；每档采用全新标签，复制源码归档和已验证的 120 MiB 真实图像 fixture 到节点本地，再启动节点本地日志。显式共享 venv，节点已恢复 pinned Megatron，禁止删除 benchmark.lock。

```bash
b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe
w=/share-mixed/project/eai_pwm/home/hcr/tmp/q35-vision-group-recompute-1229
sha=<已提交的完整源码提交>
git -C "$w" archive --format=tar "$sha" > "$b/vision-group-$sha.tar"
archive_hash=$(sha256sum "$b/vision-group-$sha.tar" | cut -d' ' -f1)
export BF16_PY="$b/runtime-recovery-1741/venv/bin/python"
bash "$w/tools/vision_group_recompute_gate/run_on_node.sh" "$b/vision-group-$sha.tar" "$archive_hash" vision-group-small-a small 3
# 仅 small/3 双 rank PASS_LOCAL 且 exit=0 后；原样使用相同归档：
bash "$w/tools/vision_group_recompute_gate/run_on_node.sh" "$b/vision-group-$sha.tar" "$archive_hash" vision-group-full3-a full 3 vision-group-small-a
# 仅 full/3 双 rank PASS_LOCAL 且 exit=0 后：
bash "$w/tools/vision_group_recompute_gate/run_on_node.sh" "$b/vision-group-$sha.tar" "$archive_hash" vision-group-full27-a full 27 vision-group-full3-a
```

runner 持有节点本地 `benchmark.lock` 并确认全部 GPU 无其他计算任务，拒绝已有标签；对 `full` 模式检查前一档训练进程及 supervisor 两个退出码均严格为 `0\n`，并检查两个 rank 的状态、图像 SHA、源码归档 SHA、静态编译与无像素梯度配置。supervisor 成功复制全部结果后最后原子发布 `exit`，不以部分复制的 rank JSON 作为完整证据。记录运行时 torch/CUDA/TE、Megatron revision 和相关文件 SHA，结果同时留在节点 `/tmp/qwen35-bf16-PXjBhe/<label>` 与共享 `$b/results/<label>`。若节点被占用，exit 75；其他 failure、超时或不确定不应被当成 PASS。图像 fixture 来源和 SHA 详见 `hcr/q35-vision-dedup-audit-1229` 的 CPU 合约，作为训练数据留共享 tmp，不提交 Git。
