# Qwen3.8-27B 外部对话 SFT

[64 卡入口配置](../configs/run/qwen38_64gpu_dialogue_v15.toml) 接入发布方的 V15 ActionTrace-CoT v1.1，以及同事交接的 Reasoning VQA Parquet。训练框架消费已发布的 Parquet 与挂载媒体。Action 的视频按发布时间戳取帧，RoboCasa365 按索引读取 TAR 中的 JPEG。使用发布随附的 all-turns 模板，按 `assistant_loss` 监督指定助手轮的推理、动作和结束符。VQA 使用自身对话，按相同的助手掩码规则处理。超长或媒体不匹配会明确失败。

每个排包 epoch **按对话数混合 Action 80% 和 Reasoning VQA 20%**。BFD 后单个微批和单步的比例可有波动。默认 epoch 覆盖全部 Action，补足一个 4:1 周期。各源用完后才重新洗牌取数。当前 Action 有 2,188,251 行，VQA 有 357,000 行。默认每 epoch 的配额为 2,188,252 次 Action 和 547,063 次 VQA。每个 pack 至少有一条带真实图像的对话，保证所有 FSDP rank 都执行视觉分支。

## 准备训练输入

以下命令从安装好本仓库的 Python 环境执行。示例配置已固定 v1.1 Action manifest SHA 和 VQA parquet 清单 SHA。其他集群可重新生成同一 VQA 清单并调整其本地路径。训练框架以外的源目录均为只读输入。

```bash
DATA_WORK=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen38-dialogue-v15-v1.1
CFG=configs/run/qwen38_64gpu_dialogue_v15.toml
VQA_ROOT=/share-mixed/project/liyue/data/vlm/general_embodied_500k/think_v1/temporary_20261229_1656/parquet
python tools/prepare_dialogue_plan.py catalog-vqa --root "$VQA_ROOT" --out "$DATA_WORK/vqa.json"
# 由调度器分别执行每个 shard，SHARD 取 0 到 127，共 128 份。
python tools/prepare_dialogue_plan.py index --config "$CFG" --out "$DATA_WORK/lengths" \
  --shard "$SHARD" --shards 128
python tools/prepare_dialogue_plan.py build --config "$CFG" --index "$DATA_WORK/lengths" \
  --shards 128 --world-size 64 --epochs 3 --out "$DATA_WORK/bfd64"
```

长度索引使用 27B 的实际 tokenizer、模板和图像网格，不解码 Action 视频帧。训练时重新编码并核对逐条长度及视觉标记。计划绑定两源清单、27B 版本、模板、处理器版本、包长、普通 DP 和 GA。发布新数据版本或调整这些参数后需重建计划。旧 9B v1.0 的排包和 checkpoint 不兼容。

把 build 输出的 `plan` 和 `plan_sha256` 填入训练配置的 `[data.dialogue]`，将 `[train].train_iters` 设为输出的 `updates`。再用 `prepare_dialogue_plan.py check --config "$CFG" --world-size 64` 验证。

## 启动与验收

准备本框架 Qwen3.8-27B 的 Bridge 初始权重。按 8 台每台 8 卡计算，每相邻两台组成一个 16 卡 shard 组，四组组成 replica 维度。节点排列需符合实际高速网络。普通 DP 是 64，MBS 1、GBS 384、GA 6。BF16，GPU fused AdamW。语言和视觉峰值学习率为 2e-5 和 2e-6，预热 100 步，余弦降至各自峰值的 10%。40,000 是对齐交接数据的固定包长，仍需实测 27B 峰值显存。

```bash
export QWEN_SFT_TELEMETRY=1
# 所有节点使用同一份配置，按集群环境注入 SwanLab 目标和登录信息。
torchrun --nnodes=8 --nproc-per-node=8 --node-rank "$NODE_RANK" \
  --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" -m qwen_sft.train \
  --config "$CFG" --init "$INIT" --out "$RUN"
```

首次 64 卡验证应覆盖首个有效更新、真实两类样本、全卡显存、有效吞吐，以及同步保存后从同拓扑恢复下一包。训练以提交的 optimizer 更新推进游标，预取内容不会推进断点。SwanLab 和本地 JSONL 记录 `data_mix/action_dialogues`、`data_mix/reasoning_vqa_dialogues`、`data_mix/reasoning_vqa_fraction`，可按一整个 epoch 汇总验证 20%。生产运行使用新的 27B 输出目录。
