# Qwen4-35B-A3B v0.0.1 进度报告

2026-12-22 · [设计](design.md) · [实施计划](plan.md) · [复跑入口](../../docs/qwen4.md)

## 代码与远端状态

本报告编写前，工作树干净，功能分支 `hcr/v0.0.1-gpu` 与远端同在 `5c07a39`。CPU 阶段已通过 PR #1 合入远端 `main`，合并提交为 `9415d64`。八卡训练、诊断、性能对照和 FSDP2 接入的 14 个后续提交均已推送至 `origin/hcr/v0.0.1-gpu`，尚未合入 `main`。正式覆盖、加权和恢复实验使用 `26f1cd4`，离线生成复跑使用 `36c732e`。最新性能轮记录有 116 个常规 CPU 测试和 3 个锁定 Megatron CPU 合约测试通过。

单机八卡已完成真实 58 源覆盖、独立 100 步加权训练、Megatron 断点恢复，以及 EP8、EP4、EP2 和 FSDP2 的同输入性能对照。Megatron 原生 logits 相对 L2 超出 1% 门槛，训练与生成结果按计划作为工程验证记录。

## 计划验收

| 交付 | 状态 | 结果 |
|---|---|---|
| D1 · 基线与预检（P0–P1） | 单机通过 | 固定 Megatron `5c5da125`、正式 HF 快照 `849378c8` 和数据清单。核验 33 个 safetensors 分片完整 SHA-256。单机 58 源预检通过，总调度权重 100,000，Ego 占 40,000，共 112 个归一化域。锁定运行使用 Transformer Engine `2.22.0+d05e4b8`。多节点逐源预检和镜像摘要未验证。 |
| D2 · 真实数据与旧链路（P2） | 通过 | 58 源共 116 个窗口完成独立数值对照。260 条媒体时钟记录验证通过。跨五类媒体的 42 张同帧像素抽检完全一致。CPU Gloo DP8 上完成 464 个不同真实窗口的图文监督编码，每源 8 个。 |
| D3 · 图文输入与标签（P3–P4） | 标签、预算和调度通过。严格固定窗扫描未通过 | 原生视觉槽、推理前缀、回答与结束符标签、因果时序、缺状态、动态维和尾窗已有验证。加权调度对照校验了 100,000 槽周期。每源固定采 128 窗，7,424 个原始窗口中 75 个不可监督，其中 63 个动作全无效，12 个无数据行。有效原窗和同源补位合计 174,930 个 K=2 问答，提示、回答、总长均无溢出，最长 1,695 token。 |
| D4 · 权重与原生计算（P5） | 权重回读通过。原生数值未通过 | TP2/EP4 导入后转 TP1/EP8，1,435 个应映射张量精确匹配，按设计排除 31 个 MTP 张量。DROID 原始与回导 HF BF16 eager logits 逐位一致。Megatron 原生 BF16 三组 logits 相对 L2 为 26.76%、31.68%、28.51%。原生 FP32 四组为 10.96%–19.35%，重放 HF 专家 ID 后降到 0.082%–0.137%。逐层诊断在 DROID 图文第 4 层和纯文本变体第 1 层观察到首次专家分歧。 |
| D5 · Megatron 真实训练（P6–P8） | 工程运行通过 | `debug8` 完成 5 步、40 条问答。正式 Ego 长样本实测至 2,492 token，前向和一次更新均命中稀疏 QSA，无密集回退。固定 8 条 DROID 训练 50 步，首末各 10 步回答 CE 从 1.3521 降到 0.5158。`coverage8` 完成 58 步、464 条问答，覆盖全部源。`weighted8` 独立完成 100 步、300 槽、2,400 条问答，覆盖 48 源，115 槽为 Ego。6 次候选补位均有记录，无跳过的优化器更新或非有限 loss。训练后回导核对了更新边界，23 个张量更新，1,412 个张量逐字节一致。 |
| D6 · 恢复和故障注入（P9） | 数据和逐步 CE 通过。逐位诊断未通过 | 同拓扑第 20→30 步的 240 个微批逐项一致。独立作业逐步 CE 最大绝对差 `0.000445`，满足计划容差。重放同一断点仍有 52/240 项 rank 局部 CE 超差，59/320 项参数抽样哈希不同，冻结视觉抽样 80/80 一致。实际断点副本验证了缺失或损坏的 rank 状态、DP 变化、缺模型元数据和未完成断点的处理。 |
| D7 · 自由生成与复盘（P9–P10） | 训练集诊断完成 | 第 100 步权重每源自由生成一条，14/58 可解析，10/58 行与维度全对，0/58 整段数值完全匹配。2,936 个参考元素中对齐了 430 个，这部分归一化 MAE 为 0.4352。单条总生成时延 P50/P95 为 21.76/119.94 秒。同一组三个 CPU 案例中，官方与第 100 步权重均为 0/3 可解析。 |

加权训练稳态 P50/P95 为 5.18/36.21 秒每步，约 2.69 问答每秒，采样设备峰值为 43,131 MiB。归档轨迹重算的覆盖与加权逐步 CE 均在 `1.6e-7` 内吻合。独立三步专家负载试跑采集了 960 条 rank × layer 记录，遗漏的 top-k 分配为 0，最忙专家负载最高为同层均值的 24.87 倍。 [首轮 GPU 明细](/share-mixed/project/eai_pwm/home/hcr/tmp/qwen4-kickoff-v0.0.1/gpu-r1/summary.md) · [第二轮路由、轨迹与负载诊断](/share-mixed/project/eai_pwm/home/hcr/tmp/qwen4-kickoff-v0.0.1/gpu-r2/summary.md)

## 八卡分布式性能与 FSDP2

单机 8 张 H100 80 GB。四组使用同一官方初始权重、相同的最后一个 block 和最终 mixer 更新范围、固定的 DROID／关节／Ego 图文输入。每组 20 步，每步 24 条问答，MBS=1、GA=3、普通 DP=8，同步保存第 20 步。四组的 480 个微批逐项核对了样本、token、标签、掩码和像素。第 5–20 步计入稳态，步时含批次读取和同步。显存为所有卡中的最高设备采样值。 [完整指标和对账](/share-mixed/project/eai_pwm/home/hcr/tmp/qwen4-kickoff-v0.0.1/perf8-r1/performance.json)

| 策略 | P50 秒/步 | P95 秒/步 | 监督 token/s | 稳态峰值 GiB | 全程峰值 GiB | 保存秒数 | 全程秒数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Megatron EP8 | 4.26 | 4.33 | 1,531 | 32.3 | 34.2 | 35.9 | 257.6 |
| Megatron EP4 | 4.28 | 4.34 | 1,528 | 43.6 | 46.2 | 43.2 | 269.6 |
| Megatron EP2 | 4.31 | 4.35 | 1,519 | 68.2 | 70.0 | 66.9 | 314.3 |
| PyTorch FSDP2，EP1 | 3.78 | 3.83 | 1,732 | 42.1 | 44.7 | 36.7 | 207.2 |

EP8 在三个 Megatron 策略中显存最低，三组稳态吞吐为 1,519–1,531 监督 token/s。EP2 首次在 GPU 拼接加载阶段达到约 79.1 GiB 并反复触发 OOM 回退，训练前终止。表中 EP2 通过同值 CPU checkpoint 拼接路径重跑。 [CPU 拼接入口](../../tools/train_megatron_cpu_merge.py) · [性能原始记录](/share-mixed/project/eai_pwm/home/hcr/tmp/qwen4-kickoff-v0.0.1/perf8-r1/summary.md)

FSDP2 使用官方 HF eager attention 和 grouped-mm 专家路径，从 safetensors 直接读取本 rank 的权重分片，冻结 PLE 保持原始行映射。FSDP2 吞吐比 EP8 高 13.1%，稳态峰值显存高 9.8 GiB，对照同时涉及计算后端和分布式策略。完成了 20 步训练和保存，抽样确认预期训练参数更新、冻结视觉和 PLE 保持一致。断点包含模型、优化器、RNG 和 8 份数据状态。FSDP2 恢复尚未实跑。 [训练入口](../../src/qwen_sft/train_fsdp.py) · [八卡配置](../../configs/run/benchmark8_fsdp.toml) · [断点审计](/share-mixed/project/eai_pwm/home/hcr/tmp/qwen4-kickoff-v0.0.1/perf8-r1/fsdp2-checkpoint-audit.json)

## 证据与剩余验收

- 单机数据基线可从预检、数值对照、CPU 编码和固定窗扫描复核。 [预检](/share-mixed/project/eai_pwm/home/hcr/tmp/qwen4-kickoff-v0.0.1/preflight_with_jpeg/summary.json) · [数值对照](/share-mixed/project/eai_pwm/home/hcr/tmp/qwen4-kickoff-v0.0.1/windows_numeric_parity/summary.json) · [CPU 图文覆盖](/share-mixed/project/eai_pwm/home/hcr/tmp/qwen4-kickoff-v0.0.1/review-cpu/coverage_summary.json) · [固定窗口扫描](/share-mixed/project/eai_pwm/home/hcr/tmp/qwen4-kickoff-v0.0.1/p3-128-k2.vaNgAT/p3-128-summary.json)
- 第 100 步 Megatron 工程断点已归档到共享盘，含模型、优化器及各 rank 的数据状态。四组性能轮的第 20 步断点保存在运行节点 `/tmp/qwen4-action128-perf8-r1/`。共享盘有性能轮的配置、轨迹和完成记录。 [第 100 步共享断点](/share-mixed/project/eai_pwm/home/hcr/tmp/qwen4-kickoff-v0.0.1/gpu-r1/checkpoints/weighted8-iteration100-engineering) · [性能轮记录](/share-mixed/project/eai_pwm/home/hcr/tmp/qwen4-kickoff-v0.0.1/perf8-r1/runs)
- 放行仍受 Megatron 原生 1% 数值门槛阻止，固定采样完整性和恢复逐位诊断仍有失败项。自由生成只做了训练集诊断。多机与 192 卡扩展、扩大解冻范围和单次回答完整 2 秒均未实跑。 [原生与重放对照](/share-mixed/project/eai_pwm/home/hcr/tmp/qwen4-kickoff-v0.0.1/gpu-r1/parity-fp32-suite.json) · [同断点重放](/share-mixed/project/eai_pwm/home/hcr/tmp/qwen4-kickoff-v0.0.1/p9-restart-r2.7hDCLE/same-checkpoint/resume_check.json) · [58 源生成结果](/share-mixed/project/eai_pwm/home/hcr/tmp/qwen4-kickoff-v0.0.1/gpu-r1/eval-trained-all58/generation_summary_merged.json)
