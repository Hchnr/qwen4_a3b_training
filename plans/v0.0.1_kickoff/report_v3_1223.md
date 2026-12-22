# Qwen4-35B-A3B SFT 增量报告 v3

相对 [v2](report_v2_1222.md)，训练主配置已切换到全参 Action58 SFT。视觉塔、词嵌入、40 层语言主干及其专家、最终 mixer、LM head 和 Engram 表都参与 Action CE 训练，按权重形状统计约 **55.95B** 个可训练参数。Engram 仍按 EP 切行，每个拥有者接收其查表行的梯度。约 13.1M 个 QSA indexer 参数随模型加载，原生硬 top-k 索引在 `no_grad` 中生成，Action CE 对它们没有梯度。

| 功能 | 本轮实现 |
|---|---|
| 全参八卡配置 | Megatron DDP + EP8。分布式 AdamW 的 FP32 主权重和优化器状态放在 CPU，梯度缓冲保留 FP32。v2 的原生 ZeRO-3 与 PyTorch FSDP2 配置保留末层解冻以复现实验。锁定的 Megatron FSDP v2 尚未接入可训练 EP 表和优化器 CPU offload。 |
| 激活重计算 | 语言和视觉 transformer 均启用原生逐 block 重计算。CUDA Graph 延后。 |
| Compile | 模型入口启用 `torch.compile`/Inductor，保留参数对象及断点键。变长 Engram all-to-all 和 Megatron 的 tensor storage 重绑在 eager 中执行，其余计算由 Dynamo 划分编译图。 |
| Packing | 将两条独立 Action58 问答放入一个原生 THD 微批。mRoPE、注意力和 Engram 使用独立序列边界，图像和移位标签保持原配对。每卡 MBS=1 指一条 packed row。 |
| 固定长度 padding | 独立开关。组合配置固定每行 4,096 个位置，补齐用独立的无监督序列段，每段不超过 2,048 个位置。日志分别记录真实 token、计算位置和 padding。关闭 padding 可用变长 packing。 |

## 验证状态

- 按目标 EP8 拓扑在 8 个 CPU/Gloo rank 上用 meta 张量构造原生模型。核对了 **55,951,527,280** 个可训练参数与优化器分组逐一对应，Engram 行分片全部进入专家参数组，语言和视觉的重计算及模型入口 compile 均已接线。 [逐 rank 结果](../../../../tmp/qwen4-kickoff-v0.0.1/full-sft-meta-ep8.uc2oBv/optimizer-summary.json)
- CPU 项目测试通过 **129 项**，锁定的 Megatron 环境通过 **8 项**契约测试，覆盖逐目标 token 损失归约、激活重计算和 Inductor。两进程 Gloo 验证 Engram 重复 ID、空接收及不等长请求。查表、梯度和 AdamW 更新与未分片参考一致。独立试验恢复了 Engram 行分片与 AdamW 状态，第二次更新逐位一致。
- 真实 Action58 CPU 对照跑通 2 个固定长度 pack、共 4 条问答。图像与网格、逐 token 标签和掩码、原生 mRoPE 及 PLE 的位置与逐条输入一致。QSA 确认每段可走稠密注意力。数据游标恢复后的下一批轨迹一致。 [对照结果](../../../../tmp/qwen4-kickoff-v0.0.1/packing-cpu-r1/result-v2.json)
- 新增 pack 数值对照。真实 Action58 输入经缩小版原生 PLE 和两路 Engram 分片，参数梯度相对逐条运行的最大绝对误差为 **3.82e-6**。原生 GDN 在 CPU 核参考下，对应误差为 **1.32e-6**。两项对照的补齐位置输入梯度为零。固定源轨迹审计已能检查配置长度、pack 边界和监督分母。 [PLE/Engram 对照](../../../../tmp/qwen4-kickoff-v0.0.1/ple-packed-numeric.qn24vb/result.json) · [GDN 对照](../../../../tmp/qwen4-kickoff-v0.0.1/gdn-packed-cpu.CK3iUS/result.json)
- **八卡试跑已构建全模型并加载 Bridge 权重。** 首轮前向触发了 Inductor 对视觉 tensor storage 重绑的维度断言。已把该操作设为编译边界，并验证边界两侧的输出和梯度与 eager 一致。修复后的复测完成了权重加载，随后因 rendezvous 连接关闭停在数据迭代器初始化。两轮均未提交优化器更新。独立会话验收将检查两个训练进程各自的编译记录、语言和视觉重计算，以及恢复前后的梯度、Engram FP32 权重变化和已提交轨迹。v2 的 **1.56%–1.57%** 对应该轮的末层解冻。 [首轮日志](../../../../tmp/qwen4-kickoff-v0.0.1/full-sft8-smoke.Yl1Mby/train.log) · [复测日志](../../../../tmp/qwen4-kickoff-v0.0.1/full-sft8-smoke.Yl1Mby/retry-train.log)

使用已验收的 Bridge 导入权重 `$INIT`，从 [full_sft8.toml](../../configs/run/full_sft8.toml) 启动。按张量大小估算，每份全参模型与 AdamW 状态约 730 GiB。

```bash
torchrun --standalone --nproc-per-node=8 -m qwen4_train.train \
  --config configs/run/full_sft8.toml --init "$INIT" --out "$OUT/full-sft8"
```
