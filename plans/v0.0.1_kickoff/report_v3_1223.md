# Qwen4-35B-A3B SFT 增量报告 v3

相对 [v2](report_v2_1222.md)，训练主配置已切换到全参 Action58 SFT。视觉塔、词嵌入、40 层语言主干及其专家、最终 mixer、LM head 和 Engram 表都参与 Action CE 训练，按权重形状统计约 **55.95B** 个可训练参数。Engram 仍按 EP 切行，每个拥有者接收其查表行的梯度。约 13.1M 个 QSA indexer 参数随模型加载，原生硬 top-k 索引在 `no_grad` 中生成，Action CE 对它们没有梯度。

| 功能 | 本轮实现 |
|---|---|
| 全参八卡配置 | Megatron DDP + EP8。分布式 AdamW 的 FP32 主权重和优化器状态放在 CPU，梯度缓冲保留 FP32。v2 的原生 ZeRO-3 与 PyTorch FSDP2 配置保留末层解冻以复现实验。锁定的 Megatron FSDP v2 尚未接入可训练 EP 表和优化器 CPU offload。 |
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

## 八卡实测

八张 H100 用三个真实 Action58 数据源完成两次全参更新，并从第 2 步恢复后完成第 3 步。每步 16 条问答、32,768 个计算位置。

| 更新 | 步时 | 有效 token | 监督 token | 全局 CE |
|---|---:|---:|---:|---:|
| 1，含冷编译 | 166.56 s | 9,922 | 1,964 | 1.331275 |
| 2 | 14.40 s | 14,498 | 5,343 | 1.189186 |
| 3，重启后 | 308.39 s | 15,606 | 5,783 | 1.037874 |

八个 rank 每步均观测到语言和视觉 block 反向重放。两次启动均产生 AOT 图，第 3 步每 rank 生成 **154** 张。Engram FP32 主权重中分别有 **17,022**、**18,037** 和 **30,024** 个采样值带非零梯度且发生变化。词嵌入相比初始权重有 **398 行**发生变化，续训后前两步的轨迹哈希一致。第 2、3 步检查点均校验通过，每份约 **730 GiB**，含模型、AdamW 状态和八份数据游标，保存分别耗时 **185.21 秒**和 **186.59 秒**。 [八卡训练日志](../../../../tmp/qwen4-kickoff-v0.0.1/full-sft8-smoke.Yl1Mby/detached.5ohZtM/train.log) · [词嵌入对照](../../../../tmp/qwen4-kickoff-v0.0.1/full-sft8-smoke.Yl1Mby/embedding-check.K5sdYb/comparison.json) · [三步打包与监督审计](../../../../tmp/qwen4-kickoff-v0.0.1/full-sft8-smoke.Yl1Mby/detached.yZS7nt/action58-independent-audit.json)

第 2 步监督吞吐为 **371 token/s**，前两步峰值显存为 **67.34 GiB**（PyTorch 已分配）。续训读回检查点约 **330 秒**，数据迭代器准备约 **322 秒**。第 3 步步时另含首批 Parquet 等待和冷编译。稳态 MFU 未测。v2 的 **1.56%–1.57%** 是末层解冻的结果。 [逐步性能](../../../../tmp/qwen4-kickoff-v0.0.1/full-sft8-smoke.Yl1Mby/detached.yZS7nt/step-metrics.json)

主权重 CPU→GPU 回拷和恢复时的 GPU→CPU 梯度拷贝按 64 MiB 临时缓冲分块，单卡对照均逐位一致。八卡开启了反向后释放闲置显存缓存和 `expandable_segments`。续训验收通过了原检查点的严格快照校验，测试入口载入提交 `50399ae` 的双向分块拷贝。 [主权重回拷](../../../../tmp/qwen4-kickoff-v0.0.1/optimizer-copy-cuda.yZVyY5/retest.log) · [梯度拷贝](../../../../tmp/qwen4-kickoff-v0.0.1/optimizer-d2h-cuda.CWY2uS/run.log) · [续训日志](../../../../tmp/qwen4-kickoff-v0.0.1/full-sft8-smoke.Yl1Mby/detached.yZS7nt/resume.log)

使用已验收的 Bridge 导入权重 `$INIT`，从 [full_sft8.toml](../../configs/run/full_sft8.toml) 启动。按张量大小估算，每份全参模型与 AdamW 状态约 730 GiB。

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True torchrun --standalone --nproc-per-node=8 \
  tools/train_megatron_cpu_merge.py --config configs/run/full_sft8.toml \
  --init "$INIT" --out "$OUT/full-sft8"
```
