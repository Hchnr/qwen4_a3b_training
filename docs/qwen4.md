# Qwen4-35B-A3B 训练与复跑

[Qwen3.8 Quickstart](../README.zh-CN.md)

## 环境与权重转换

在仓库根目录运行。训练和转换使用同一干净的 [锁定 Megatron-LM checkout](../third_party/megatron.toml)。按 [训练环境](qwen3.8.md#训练环境) 配置 CUDA、Torch、Transformer Engine 和项目依赖。H100 上的 FLA gated backward 依赖 TileLang，环境需能调用 CUDA 工具包的 `nvcc`。官方 Hugging Face 参考输出和自由生成使用 [CPU 参考环境](validation.md#cpu-回归) 中锁定的 Transformers 5.26.0。

```bash
MLM=/path/to/pinned/Megatron-LM
MODEL=/share-mixed/project/eai_pwm/models/Qwen4-35B-A3B
mkdir -p outputs
OUT=$(mktemp -d "$PWD/outputs/qwen4.XXXXXX")
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MLM:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

python tools/inspect_model.py --hf "$MODEL" --out "$OUT/conversion_preflight"
python -m qwen_sft.train --config configs/run/debug8.toml --out "$OUT/debug8" --validate-config
torchrun --standalone --nproc-per-node=8 "$MLM/examples/bridge/conversion/run_conversion.py" import \
  --device gpu --hf-model "$MODEL" --trust-remote-code \
  --megatron-path "$OUT/import_vl_tp2_ep4" --tp 2 --pp 1 --ep 4 --etp 1
```

默认训练配置使用 [Qwen4 模型配置](../configs/model/qwen4_35b_a3b_vl.toml) 的 `model.hf_path`。权重位于其他目录时，同步修改所用训练配置的这一项。

## 重分片与数值对照

用 TP1/EP8 重载导入制品，检查冻结 PLE 的行归属、哈希缓冲区和实际查询。导出的 HF 权重单独进行逐张量名称、dtype、shape 和字节对照。

```bash
torchrun --standalone --nproc-per-node=8 tools/reshard_qwen4.py \
  --hf "$MODEL" --megatron-path "$OUT/import_vl_tp2_ep4" \
  --report "$OUT/reshard_audit.json" --out "$OUT/hf_ep8"
python tools/inspect_model.py --hf "$MODEL" --compare-export "$OUT/hf_ep8" --out "$OUT/weight_readback"
```

`CASE` 指向固定数值样本目录。`tokens.json` 包含单条未填充 `input_ids`，`targets.pt` 包含移位后的 `labels` 和 `loss_mask`，图文样本另用 `visual.pt` 提供 `pixel_values` 和 `image_grid_thw`。先在 Hugging Face 参考环境中保存选定层和专家选择，再用锁定的八卡训练环境捕获同一输入的原生与重放路径。正式的原生路由数值门槛仍待验收。

```bash
CASE=/path/to/parity-case
CUDA_VISIBLE_DEVICES='' python tools/trace_model_parity.py reference \
  --hf "$MODEL" --case "$CASE" --out "$OUT/hf-layer-reference.pt"
env -u TORCH_ALLOW_TF32_CUBLAS_OVERRIDE NVIDIA_TF32_OVERRIDE=0 TRITON_F32_DEFAULT=ieee \
  torchrun --standalone --nproc-per-node=8 tools/trace_model_parity.py probe \
  --hf "$MODEL" --init "$OUT/import_vl_tp2_ep4" --case "$CASE" \
  --reference "$OUT/hf-layer-reference.pt" --out "$OUT/layer-parity.json"
```

报告包含逐层输出、路由输入和分数误差、实测专家交集，以及 top-k 边界间隔。

## 训练与恢复对照

权重回读和重分片验收后，将 `INIT` 指向已验证的 Megatron 初始权重目录。在已分配的八卡节点运行。

```bash
INIT="$OUT/import_vl_tp2_ep4"

torchrun --standalone --nproc-per-node=8 -m qwen_sft.train \
  --config configs/run/debug8.toml --init "$INIT" --out "$OUT/debug8"
torchrun --standalone --nproc-per-node=8 -m qwen_sft.train \
  --config configs/run/coverage8.toml --init "$INIT" --out "$OUT/coverage8"
torchrun --standalone --nproc-per-node=8 -m qwen_sft.train \
  --config configs/run/weighted8.toml --init "$INIT" --out "$OUT/weighted8"

torchrun --standalone --nproc-per-node=8 -m qwen_sft.train \
  --config configs/run/weighted8.toml --init "$INIT" --stop-after-save 20 --out "$OUT/restart8"
torchrun --standalone --nproc-per-node=8 -m qwen_sft.train \
  --config configs/run/weighted8.toml --resume "$OUT/restart8" --stop-after-step 30 --out "$OUT/restart8"
python tools/compare_runs.py --baseline "$OUT/weighted8" --resumed "$OUT/restart8" \
  --from-step 21 --to-step 30 --out "$OUT/resume_check"

python tools/audit_training_run.py --run "$OUT/coverage8" --out "$OUT/coverage-audit.json"
python tools/audit_training_run.py --run "$OUT/weighted8" --out "$OUT/weighted-audit.json"
```

58 源训练和历史八卡性能配置每个 DP rank 使用 4 个 CPU worker 和 8 个在途微批。`data.prefetch_limit` 是整个 rank 的队列上限，包含解码、图文编码和已就绪的微批，与 `data.physical_workers` 独立。两项均设为 `0` 可复跑同步基线。预取按原调度顺序交付，断点只保存已完成优化器更新的游标。更多检查见 [训练审计与恢复对照](validation.md#训练审计与恢复对照)。

将 `train.router_metrics_interval` 设为正整数可按更新间隔记录专家负载。每个 DP rank 在 `router_metrics/dp_rank_*.jsonl` 写入实际分发映射的逐层专家计数、预期分配数与遗漏数。每条记录覆盖该次更新的全部 GA 微批，默认值 `0` 关闭采集。

## ActionTrace 与 Reasoning VQA 多模态对话

`configs/run/qwen4_128gpu_dialogue_v121.toml` 是 **离线索引模板**。目标拓扑是 16 个八卡节点，普通参数按节点内 8 卡分片、节点间 16 份复制，专家用节点内 EP8 和跨节点 EDP16，Engram 按 WORLD 分行。每个 rank 消费不同的包，128 × MBS 1 × GA 7 = GBS 896。每包补齐到 40,000 个位置，单条对话上限 32,768。BFD 按对话出现次数混合 80% ActionTrace 和 20% VQA。

索引和训练使用同一套 Python 包和源码。Qwen4 使用原生分词器、图像处理器和数据发布版的全轮次模板。不要复用其他模型的长度表、排除列表或训练断点。下面的命令只校验配置和生成数据计划。为 `DATA_WORK` 指定一个新的绝对路径，`SHARD` 分别取 0 到 127，`WORKERS` 指定每个分片的 CPU 并发数。

```bash
CFG=configs/run/qwen4_128gpu_dialogue_v121.toml
# 若模板中指定的 vqa_manifest 尚不存在，先从同一个 parquet 目录重建
VQA=/share-mixed/project/baiyu/datasets/annotation/understanding/releases/reasoning-vqa-think-v1-actiontrace-v1.2/parquet
CATALOG="$PWD/outputs/qwen4-dialogue-v121/vqa-catalog.json"
test -f "$CATALOG" || python tools/prepare_dialogue_plan.py catalog-vqa --root "$VQA" --out "$CATALOG"
python -m qwen_sft.train --config "$CFG" --validate-config --validate-world-size 128 --out "$DATA_WORK/validation"
python tools/prepare_dialogue_plan.py index --config "$CFG" --out "$DATA_WORK/lengths" \
  --shard "$SHARD" --shards 128 --workers "$WORKERS"

# 等全部分片就绪后执行一次
python tools/prepare_dialogue_plan.py build --config "$CFG" --index "$DATA_WORK/lengths" \
  --shards 128 --world-size 128 --epochs 3 --out "$DATA_WORK/plan" --write-config "$DATA_WORK/train.toml"
python tools/prepare_dialogue_plan.py check --config "$DATA_WORK/train.toml" --world-size 128
```

遇到超长样本时，索引保留实测长度，构建默认中止。核对后可给 `build` 增加 `--exclude-overlength`，将排除的原始行号写入计划。无截断和静默跳过。

128 卡正式配方将数据独立打乱并打包 3 轮。`train.toml` 将训练和学习率衰减终点都设为三轮实际更新步数之和。仅在开头预热 100 步，随后连续做一次 cosine 衰减，到第三轮末达到最低学习率。跨轮和断点恢复均沿用原调度进度。

首次训练使用上文验证过的 Qwen4 Bridge 权重和全新输出目录。断点为同步 Torch DCP，恢复时固定原拓扑、配置、代码、依赖与输出路径。长对话使用原生稀疏 QSA 的 FlexAttention 路径。40K 图文训练的显存峰值、跨节点恢复和有效 MFU 需单独验证。

## 全参八卡配置

[DDP + EP8 配置](../configs/run/full_sft8.toml) 将 AdamW 的 FP32 主权重和状态放在 CPU，语言与视觉 block 在反向时逐层重计算。每个微批打包两条独立问答，补齐到 4,096 个位置，并启用 Inductor 编译。关闭 `sft.fixed_length_padding` 可保留变长 packing。

全参长包配方见 [TP2 + EP8](../configs/run/full_sft8_tp_ep_long.toml)、[TP4 + EP8](../configs/run/full_sft8_tp4_ep_long.toml)、[TP8 + EP8](../configs/run/full_sft8_tp8_ep_long.toml) 和 [ZeRO-3 + EP8](../configs/run/full_sft8_megatron_fsdp_ep_long.toml)。

[TP2 性能配方](../configs/run/qwen4_8gpu_perf.toml) 由每个 TP 组的首个 rank 准备微批、计算 mRoPE，再向组内广播。该配方还复用 GDN 分段偏移，并只投影监督行。用历史长包配方作性能对照。

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True torchrun --standalone --nproc-per-node=8 \
  tools/train_megatron_cpu_merge.py --config configs/run/full_sft8.toml \
  --init "$INIT" --out "$OUT/full-sft8"
```

## Engram 独立行分片

在全参 BF16、TP1、Megatron FSDP v2 和 CPU AdamW 配置中，设置 `[model].ple_embedding_sharding = "world"` 可将 Engram 连续行均匀分到全局 rank，要求填充后的表行数可被全局 rank 数整除。MoE 的 EP 组只负责专家 token 路由。每个 Engram owner 保有自己的权重和优化器状态，跨 rank 交换请求的行及其梯度。

[16 卡对照配置](../configs/run/qwen4_16gpu_zero3_ep8_world_engram.toml) 使用两节点各八卡、节点内 EP8、专家 EDP2 和普通 DP16 ZeRO-3，固定包长 24,576，每次更新处理 128 个包。每个节点用 `torchrun --nnodes=2 --nproc-per-node=8 -m qwen_sft.train` 启动，设置相同的 rendezvous 地址和各自的节点编号，并使用共享的 Bridge 初始权重和输出目录。断点恢复沿用原配置和 rank 布局。

[16 卡 PyTorch HSDP 性能配置](../configs/run/qwen4_16gpu_torch_fsdp2_hsdp_12k.toml) 使用固定 12,288 token packing、节点内 EP8、普通权重节点内分片、40 层专家权重跨微批驻留、静态编译和 GPU fused AdamW BF16 动量。对应测试环境为 PyTorch 2.16 和针对该版本重建的 Transformer Engine、HybridEP 扩展。使用相同的双节点启动参数。

性能复测可在启用 BF16 Adam 动量的配置上设置 `[train].torch_fsdp2_adam_master_remainders = true`，用 GPU BF16 参数和 int16 余数重建 FP32 主权重。梯度裁剪仍用临时 FP32 梯度，更新后释放。该配方沿用 Qwen4 FSDP2 的 `--no-checkpoint` 基准入口。

### 16 卡 Tulu 3 纯文本全参 SFT

[12K 配方](../configs/run/qwen4_16gpu_tulu_12k_stride.toml) 使用两节点各 8 张 H100、PyTorch FSDP2、节点内 EP8 和 GPU Adam。固定长度 12,288，保留 packing 和 padding。使用时通过本地配置覆盖 `[data].text_path`，指向 `tools/prepare_tulu.py` 生成的文本分片。

该配方采用真实 Top-8 路由、HC 局部编译、融合的 HC 和 GDN 内核及检查点重算缓存。HybridEP 复用通信句柄前会校验路由索引。回退时可使用[仅复用派发长度的配方](../configs/run/qwen4_16gpu_tulu_12k_hcgrad.toml)。这些选项依赖项目固定的 Megatron、FLA 和 HybridEP 版本。短程吞吐测试未验证长期收敛。

### Qwen4 快速配方

以下配方在现有最优链上补齐了从 Qwen3.5 复用的优化，均通过离线配置校验；真实 GPU 数值与吞吐验收待在空闲 GPU 上完成。

| 配方 | 场景 | 新增选项 |
|---|---|---|
| [qwen4_16gpu_tulu_12k_router_fast](../configs/run/qwen4_16gpu_tulu_12k_router_fast.toml) | 16 卡 Tulu 纯文本 | 在原 Top-8 router 最优配置上启用 `prewarm_fsdp2_scalar_collectives` |
| [qwen4_16gpu_tulu_12k_router_head](../configs/run/qwen4_16gpu_tulu_12k_router_head.toml) | 16 卡 Tulu 纯文本 | `supervised_output = false` + `head_ce_chunk_rows = 4096` 分块输出头预实验 |
| [qwen4_16gpu_action58_12k_vision_fast](../configs/run/qwen4_16gpu_action58_12k_vision_fast.toml) | 16 卡 Action58 图文 | 原 HSDP grouped 配方上启用 vision flash attention、视觉 27 层重算、融合视觉绝对 RoPE、host vision grid/frame offsets、固定设备输入和 FSDP2 标量集合通信预热 |
| [qwen4_8gpu_action58_fast](../configs/run/qwen4_8gpu_action58_fast.toml) | 8 卡 Action58 图文 | 原 HybridEP TP1 24K 配方上启用视觉 27 层重算、融合视觉绝对 RoPE、host vision grid/frame offsets |

Qwen4 的视觉塔和语言塔共用上述视觉与输入管线开关；Qwen4 的 MoE/HC/QSA/Engram 路径仍保留原配方设置。新增的 `masked_head_chunk_rows`、`head_ce_chunk_rows`、`cut_cross_entropy` 与 `supervised_output` 在配置校验中已对 Qwen4 开放，其中 `masked_head_chunk_rows` 仅适用于图文 packed 训练，Tulu 纯文本请使用 `head_ce_chunk_rows`。旧的 Qwen4 recipe 均保持原样，不受影响。

启动方式沿用对应基础配方的双节点或单节点命令，只需替换为新的配置名。例如 8 卡 Action58：

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True torchrun --standalone --nproc-per-node=8 \
  -m qwen_sft.train --config configs/run/qwen4_8gpu_action58_fast.toml \
  --init "$INIT" --out "$OUT/action58-fast"
```

## 历史八卡对照

`configs/run/benchmark8.toml` 使用全参模式，在三个固定来源上每步处理 24 条问答。复现 v2 分布式对照时，用 `configs/run/benchmark8_last_block.toml` 保持末层解冻范围。

```bash
for ep in 8 4 2; do
  cat > "$OUT/ep${ep}.toml" <<EOF
include = ["$PWD/configs/run/benchmark8_last_block.toml"]

[parallel]
ep = $ep
EOF
  entry=(-m qwen_sft.train)
  if [ "$ep" -eq 2 ]; then entry=(tools/train_megatron_cpu_merge.py); fi
  torchrun --standalone --nproc-per-node=8 "${entry[@]}" \
    --config "$OUT/ep${ep}.toml" --init "$INIT" --out "$OUT/ep${ep}" \
    > "$OUT/ep${ep}.log" 2>&1
done
```

EP2 示例直接复用上游 CUDA OOM 回退的 CPU 拼接方式，避免重建 checkpoint 时反复尝试显存分配，训练仍走同一原生路径。

历史 Megatron FSDP v2 对照在普通 DP 和专家 DP 上均使用 `optim_grads_params`（ZeRO-3）和 GPU AdamW。EP8 的专家 DP 大小为 1，专家权重沿 EP 分布，冻结 PLE 保留 EP 行分片。首次启动加载 Bridge `torch_dist` 权重，续跑读取按全局行布局保存的 `fsdp_dtensor` 断点。

```bash
torchrun --standalone --nproc-per-node=8 -m qwen_sft.train \
  --config configs/run/benchmark8_megatron_fsdp.toml \
  --init "$INIT" --out "$OUT/megatron-fsdp-ep8" > "$OUT/megatron-fsdp-ep8.log" 2>&1
```

历史 PyTorch FSDP2 对照使用官方 HF Qwen4、Transformers 5.26.0、EP1 和八卡参数分片。每个 rank 读取原始 safetensors 中自己的参数行。冻结 PLE 分成八个连续区间，各区间独立聚合并保留原始行映射。可训练参数以 BF16 计算、FP32 更新。FSDP2 与 Megatron 共用数据路径，同步保存模型、优化器、随机数和数据状态。

```bash
torchrun --standalone --nproc-per-node=8 -m qwen_sft.train_fsdp \
  --config configs/run/benchmark8_fsdp.toml --out "$OUT/fsdp2" > "$OUT/fsdp2.log" 2>&1
python tools/compare_performance.py --warmup-steps 4 --out "$OUT/performance.json" \
  --run EP8 "$OUT/ep8" "$OUT/ep8.log" --run EP4 "$OUT/ep4" "$OUT/ep4.log" \
  --run EP2 "$OUT/ep2" "$OUT/ep2.log" --run FSDP2 "$OUT/fsdp2" "$OUT/fsdp2.log"
```

性能汇总逐 rank 核对样本、像素和监督分母。稳态步时包含数据读取和训练同步，保存耗时单列。Megatron 与 FSDP2 的吞吐差异包含后端实现的影响。

## Qwen4 MFU 对照

用同一初始权重、数据顺序和包长逐项做对照。以下配置复用 TP2 + EP8 的 28,672 token 长包，在三个固定 Action58 数据源上做全参图文 SFT。每次运行 8 步，MFU 取第 5–8 步的总有效 FLOP 除以总步时与八卡 BF16 峰值。按真实样本边界和视觉网格计数，排除 padding 与重计算。

```bash
cat > "$OUT/base.toml" <<EOF
include = ["$PWD/configs/run/full_sft8_tp_ep_long.toml"]

[data]
mode = "fixed"
fixed_sources = [27, 30, 52]

[train]
train_iters = 8
warmup_iters = 2
save_interval = 8
EOF

cat > "$OUT/compact.toml" <<EOF
include = ["$OUT/base.toml"]

[data]
tp_batch_broadcast = true
precompute_mrope = true

[train]
supervised_output = true
packed_gdn_metadata = true
EOF

for trial in base compact; do
  PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    torchrun --standalone --nproc-per-node=8 tools/train_megatron_cpu_merge.py \
    --config "$OUT/$trial.toml" --init "$INIT" --out "$OUT/$trial" --no-checkpoint \
    > "$OUT/$trial.log" 2>&1
done

python tools/compare_performance.py --warmup-steps 4 --peak-bf16-tflops 989.4 \
  --run base "$OUT/base" "$OUT/base.log" \
  --run compact "$OUT/compact" "$OUT/compact.log" --out "$OUT/mfu.json"
```

在 `[train]` 中逐项开启 `supervised_output` 和 `packed_gdn_metadata`，分别裁掉无监督位置的词表投影和复用 GDN 分段的 CPU 偏移。用 `moe_flex_dispatcher = "deepep"` 测试 DeepEP v1 分发，或用 `"ncclep"` 测试原生 NCCL EP 分发。普通 TP + EP 的混合 AdamW 可用 `optimizer_offload_fraction = 0.90` 测试部分 FP32 优化器状态常驻 GPU。对照时同时核查监督 token、训练损失、梯度范数和峰值显存。

NCCL EP 需要带 `ep_initialize` 的 Transformer Engine 扩展，以及兼容该扩展构建版本的 NCCL 运行库。Transformer Engine 的 NCCL 2.30.4 最低版本检查通过后，EP 初始化仍会检查 ABI。实测 Transformer Engine 2.22.0 搭配按 NCCL 2.32.7 构建的 EP 插件与 NCCL 2.32.7 运行库，在八卡上通过 BF16 分发、回收和两类梯度校验。正式训练前可用目标运行环境验证这四项。

`moe_flex_dispatcher = "hybridep"` 将专家重排并入 HybridEP 分发与回收，需要原生 HybridEP 扩展和对齐的固定包长。

`overlap_expert_wgrad = true` 在普通 TP + EP 上让专家权重梯度计算与反向分发重叠。确认显存余量后，可以用 `decoder_recompute_layers` 逐步减少重计算层数。该配置重计算前 N 个语言层，视觉塔继续逐层重计算。

全语言层重计算时，可以用 `decoder_recompute_group_size = 2` 每两个语言层保存一个检查点。这样能减少跨前向保留的激活，同时增加单组反向重计算期间的临时显存。视觉塔继续逐层重计算。该设置与 `decoder_recompute_layers` 互斥。

`[data].precompute_mrope` 在批次上卡前生成分段的视觉和文本位置。`[train].fused_wgrad` 在普通 TP + EP 上用 Apex 将权重梯度直接累加到 FP32 主梯度缓冲。`[train].compile_hyper_connections` 在固定包长下单独编译 Qwen4 残差流读取。三项都可单独测试，性能结果以训练步和数值对照为准。

`[train].fused_gdn_input` 使用 Megatron 的 GDN 输入融合，需要与训练 Torch 和 CUDA 匹配的 `causal-conv1d` 1.6 系列构建。

`[train].host_engram` 适用于原生 DDP 或 Megatron FSDP v2，要求 CPU AdamW 和每个 Engram 行分片只有一个优化器 owner。Engram 的 FP32 主权重、梯度和 AdamW 状态留在 CPU，GPU 按微批加载查表所需的 BF16 行。Engram 仍参与全局梯度裁剪和训练步更新。FSDP v2 通过 `fsdp_dtensor` 保存每个 owner 的 FP32 主权重和动量，断点恢复需要原配方和 rank 布局，并加载优化器状态。

[49,152 token 长包配方](../configs/run/qwen4_8gpu_hybridep_49k.toml) 在 TP2 + EP8 上组合 HybridEP、Host Engram、每 rank 8 次梯度累积，以及每个 TP owner 12 个 worker 和 256 个候选预取。八卡性能对照使用前述三个固定数据源。配方默认沿用加权采样，Host Engram 的长程数值一致性仍在验证。

[24,576 token TP1 配方](../configs/run/qwen4_8gpu_hybridep_tp1_24k.toml) 使用 DP8 + EP8、每 rank 8 次梯度累积和双层语言检查点。固定来源的八卡原生路由复测在第 5–8 步达到 27,180 有效 token/s 和 8.21% MFU，采样设备显存最高 79.06 GiB。512 个微批与此前的 7.26% 实验匹配。

[24,576 token Megatron ZeRO-3 配方](../configs/run/qwen4_8gpu_zero3_hybridep_24k.toml) 保留 Host Engram，使用 DP8 ZeRO-3、EP8 和逐层检查点。相同 512 个微批的八卡实验达到 23,628 有效 token/s 和 7.14% MFU，PyTorch 峰值分配为 56.24 GiB。CPU 断点恢复对照通过，CUDA 保存与恢复待测。
