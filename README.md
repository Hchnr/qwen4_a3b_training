# Qwen 图文 Action58 SFT

使用指定 58src 清单训练 Qwen 原生图文模型。输入为因果多视角首帧、任务指令、State128 文本和行范围，监督为 `act128-v1` 动作文本与回答结束符。Qwen4-35B-A3B 的设计和验收口径见 [kickoff 设计](plans/v0.0.1_kickoff/design.md) 和 [计划](plans/v0.0.1_kickoff/plan.md)。Qwen3.8-27B 的接入路线见 [Qwen3.8 计划](plans/v0.0.2_qwen38/plan.md)。

## CPU 验证

`env/cpu-reference.txt` 记录本轮 Python 3.12 测试环境的依赖版本。使用 CPU PyTorch 索引安装锁定的 Torch 和 torchvision。在预装 CUDA 版 PyTorch 的容器内，运行 CPU 环境时清空 `LD_LIBRARY_PATH`，避免加载宿主 PyTorch 的动态库。

```bash
uv venv --python 3.12 .venv-cpu
uv pip install --python .venv-cpu/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  -r env/cpu-reference.txt
uv pip install --python .venv-cpu/bin/python --no-deps -e .
source .venv-cpu/bin/activate
export LD_LIBRARY_PATH='' CUDA_VISIBLE_DEVICES=''

T=/share-mixed/project/eai_pwm/home/hcr/repos/cosmos-framework-pwm/examples/toml/sft_config/action128_pretrain_state_h1_58src_192gpu.toml
M=/share-mixed/project/eai_pwm/models/Qwen4-35B-A3B
OUT=$(mktemp -d /tmp/qwen-sft.XXXXXX)

QWEN4_HF_PATH="$M" QWEN38_HF_PATH=/share-mixed/project/eai_pwm/models/Qwen3.8-27B \
  python -m pytest -q tests/unit tests/contract
python tools/inspect_58src.py --toml "$T" --check-all-roots --out "$OUT/preflight"
python tools/check_windows.py --toml "$T" --all-sources \
  --media-policy causal_first --out "$OUT/windows"
python tools/profile_text.py --toml "$T" --hf "$M" --windows-per-source 16 \
  --chunk-rows 1 2 4 --include-whole --real-images --workers 4 --out "$OUT/profile"
python tools/inspect_model.py --hf "$M" --out "$OUT/model_inventory"
```

`check_windows.py --compare-legacy` 对照同帧像素。数值对照用旧仓环境运行 `tools/legacy_window_snapshot.py`，再把生成的摘要传给 `check_windows.py --legacy-summary`。扫描脚本保留采样失败与预算溢出的记录，并返回失败状态。`inspect_model.py --hash-shards` 读取并记录全部权重分片的内容摘要。

在可导入固定 Megatron 源码的 CPU 环境中，可用 Gloo 运行原生接口契约测试。损失测试用不同回答长度验证 DP=2、GA=1/3 的交叉熵和梯度与串行有效 token 均值一致。

```bash
PYTHONPATH="$MLM${PYTHONPATH:+:$PYTHONPATH}" QWEN_MEGATRON_CPU_CONTRACT=1 \
  CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/contract/test_native_*.py
```

## Qwen4 Megatron 验证

训练与转换使用 [锁定的 Megatron-LM checkout](third_party/megatron.toml)。Core、Bridge 和训练 API 从同一干净 checkout 导入。训练环境使用该版本的 CUDA 镜像及依赖，另装 `env/training-constraints.txt` 的项目依赖。官方 HF 参考和自由生成使用 Transformers 5.26.0。单机覆盖、加权训练和恢复已完成工程验证。原生路由的正式数值门槛仍未通过。

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MLM${PYTHONPATH:+:$PYTHONPATH}"
python tools/inspect_model.py --hf "$M" --out "$OUT/conversion_preflight"
python -m qwen_sft.train --config configs/run/debug8.toml --out "$OUT/debug8" --validate-config

torchrun --standalone --nproc-per-node=8 "$MLM/examples/bridge/conversion/run_conversion.py" import \
  --device gpu --hf-model "$M" --trust-remote-code \
  --megatron-path "$OUT/import_vl_tp2_ep4" --tp 2 --pp 1 --ep 4 --etp 1
```

用 TP1/EP8 重载导入制品，检查冻结 PLE 的行归属、哈希缓冲区和实际查询。导出的 HF 权重单独进行逐张量名称、dtype、shape 和字节对照。

```bash
torchrun --standalone --nproc-per-node=8 tools/reshard_qwen4.py \
  --hf "$M" --megatron-path "$OUT/import_vl_tp2_ep4" \
  --report "$OUT/reshard_audit.json" --out "$OUT/hf_ep8"
python tools/inspect_model.py --hf "$M" --compare-export "$OUT/hf_ep8" --out "$OUT/weight_readback"
```

`CASE` 指向固定数值样本目录。`tokens.json` 的 `input_ids` 是单条未填充序列，`targets.pt` 包含移位后的 `labels` 与 `loss_mask`，图文样本通过 `visual.pt` 提供 `pixel_values` 和 `image_grid_thw`。先用 HF 参考环境保存选定层和专家选择，再用锁定的 8 卡环境捕获同一输入的原生与重放路径。报告包含逐层输出、路由输入和分数误差、实测专家交集，以及 top-k 边界间隔。

```bash
CUDA_VISIBLE_DEVICES='' python tools/trace_model_parity.py reference \
  --hf "$M" --case "$CASE" --out "$OUT/hf-layer-reference.pt"
env -u TORCH_ALLOW_TF32_CUBLAS_OVERRIDE NVIDIA_TF32_OVERRIDE=0 TRITON_F32_DEFAULT=ieee \
  torchrun --standalone --nproc-per-node=8 tools/trace_model_parity.py probe \
  --hf "$M" --init "$OUT/import_vl_tp2_ep4" --case "$CASE" \
  --reference "$OUT/hf-layer-reference.pt" --out "$OUT/layer-parity.json"
```

完成回读与重分片验收后，将 `INIT` 指向已验证的 Megatron 初始权重目录。下列 GPU 命令在已分配的 8 卡节点运行。

```bash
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

训练审计从 `run_config.json` 和已提交轨迹复核调度，输出覆盖矩阵、候选跳过原因和按源监督统计。恢复对照的主判定检查精确字段与逐步 CE，局部 CE 超差和参数抽样哈希另有诊断字段。历史轨迹缺少诊断字段时会标记可用性。

58 源训练和八卡性能配置每个 DP rank 使用 4 个 CPU worker 和 8 个在途微批。`data.prefetch_limit` 是整个 rank 的队列上限，包含解码、图文编码和已就绪的微批。它独立于 `data.physical_workers`。两个值都设为 `0` 可复跑同步基线。预取按原调度顺序交付，断点只保存已完成优化器更新的游标。完整 Megatron 严格恢复使用启动时的代码和配置。

设置 `train.router_metrics_interval` 为正整数可按更新间隔记录专家负载。每个 DP rank 在 `router_metrics/dp_rank_*.jsonl` 写入实际分发映射的逐层专家计数、预期分配数与遗漏数。每条记录覆盖该次更新的全部 GA 微批，默认值 `0` 关闭采集。

停止选项保留原计划步数与学习率曲线。严格恢复使用同一作业目录、代码、依赖和拓扑，选择最新的完整模型与数据断点。`--stop-after-step` 在退出前同步保存。`tools/eval_action_text.py` 使用 `--config` 对应模型的处理器，从官方或导出的 HF 权重独立贪心解码。`--prepare-only` 可在 CPU 上验证真实 prompt 和图像。案例 JSONL 每行提供 `source_position`、`episode_index`、`window_index`、`row_start`、`row_end`。

## Qwen4 八卡训练配置

`configs/run/full_sft8.toml` 通过原生 Megatron DDP + EP8 运行全参 Action58 SFT。AdamW 的 FP32 主权重和状态放在 CPU，语言和视觉 block 在反向时逐层重计算。每个微批打包两条独立问答，补齐到 4,096 个位置，并通过 Inductor 编译模型入口。关闭 `sft.fixed_length_padding` 可保留变长 packing。完整更新范围和验证见 [v3 增量报告](plans/v0.0.1_kickoff/report_v3_1223.md)。

在锁定的 H100 镜像上，FLA 使用 `env/training-constraints.txt` 中的 TileLang 执行 GDN 的 gated backward。训练环境需能调用 CUDA 工具包的 `nvcc`。

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True torchrun --standalone --nproc-per-node=8 \
  tools/train_megatron_cpu_merge.py --config configs/run/full_sft8.toml \
  --init "$INIT" --out "$OUT/full-sft8"
```

`configs/run/benchmark8.toml` 使用全参模式，在三个固定来源上每步处理 24 条问答。复现 v2 分布式对照时，用 `configs/run/benchmark8_last_block.toml` 保持 v2 的末层解冻范围。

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

EP2 示例直接使用上游 CUDA OOM 回退所采用的 CPU 拼接方式，避免在重建 checkpoint 时反复尝试显存分配。训练仍走同一原生路径。

v2 的 Megatron 原生 FSDP 对照使用同一个 `qwen_sft.train` 入口。`parallel.megatron_fsdp = true` 启用 Megatron FSDP v2，普通 DP 和专家 DP 均使用 `optim_grads_params`（ZeRO-3）。EP8 的专家 DP 大小为 1，专家权重沿 EP 分布。冻结 PLE 保留其 EP 行分片，断点以全局行布局写入 `fsdp_dtensor`。首次启动从 Bridge `torch_dist` 权重加载，恢复读取本次 Megatron FSDP 作业的断点。锁定版本的 v2 包装器尚未接入可训练的 EP 表和 AdamW CPU offload。

```bash
torchrun --standalone --nproc-per-node=8 -m qwen_sft.train \
  --config configs/run/benchmark8_megatron_fsdp.toml \
  --init "$INIT" --out "$OUT/megatron-fsdp-ep8" > "$OUT/megatron-fsdp-ep8.log" 2>&1
```

PyTorch FSDP2 使用官方 HF Qwen4、Transformers 5.26.0、EP1 和八卡参数分片。每个 rank 从原始 safetensors 读取自己拥有的参数行。冻结 PLE 分成八个连续区间，各区间独立聚合并保留原始行映射。可训练参数以 BF16 计算、FP32 更新，训练与 Megatron 共用数据路径。FSDP2 同步保存自己的模型、优化器、RNG 和数据状态。

```bash
torchrun --standalone --nproc-per-node=8 -m qwen_sft.train_fsdp \
  --config configs/run/benchmark8_fsdp.toml --out "$OUT/fsdp2" > "$OUT/fsdp2.log" 2>&1
python tools/compare_performance.py --warmup-steps 4 --out "$OUT/performance.json" \
  --run EP8 "$OUT/ep8" "$OUT/ep8.log" --run EP4 "$OUT/ep4" "$OUT/ep4.log" \
  --run EP2 "$OUT/ep2" "$OUT/ep2.log" --run FSDP2 "$OUT/fsdp2" "$OUT/fsdp2.log"
```

性能汇总逐 rank 核对样本、像素和监督分母。稳态每步耗时包含数据读取和训练同步，保存耗时单列。Megatron 与 FSDP2 的吞吐对比同时包含后端实现差异。

## Qwen3.8-27B 八卡训练

Qwen3.8 使用官方图文模板关闭思考，保留独立问答分段、固定 token 预算和按答案 token 归一化。全参 SFT 覆盖视觉塔、视觉合并层和语言模型。各配置使用 EP1。训练与测试状态见 [阶段报告](plans/v0.0.2_qwen38/report_v1_1223.md)。

| 配置 | 权重和梯度布局 | 每包位置 |
|---|---|---:|
| [TP4](configs/run/qwen38_8gpu_tp4.toml) | TP4 + SP，DP2 | 16,384 |
| [TP8](configs/run/qwen38_8gpu_tp8.toml) | TP8 + SP，DP1 | 32,768 |
| [Megatron ZeRO-3](configs/run/qwen38_8gpu_zero3.toml) | DP8，Megatron FSDP v2 | 16,384 |
| [TP2 + Megatron ZeRO-3](configs/run/qwen38_8gpu_zero3_tp2.toml) | TP2 + SP，DP4，Megatron FSDP v1 | 8,192 |
| [TP4 + Megatron ZeRO-3](configs/run/qwen38_8gpu_zero3_tp4.toml) | TP4 + SP，DP2，Megatron FSDP v1 | 16,384 |
| [PyTorch FSDP2](configs/run/qwen38_8gpu_torch_fsdp2.toml) | DP8，PyTorch 参数、梯度和优化器分片 | 8,192 |

```bash
MODEL=/share-mixed/project/eai_pwm/models/Qwen3.8-27B
torchrun --standalone --nproc-per-node=4 "$MLM/examples/bridge/conversion/run_conversion.py" import \
  --device gpu --hf-model "$MODEL" --megatron-path "$OUT/qwen38_init" --tp 4 --pp 1 --ep 1 --etp 1
CUDA_DEVICE_MAX_CONNECTIONS=1 PYTORCH_ALLOC_CONF=expandable_segments:True \
  torchrun --standalone --nproc-per-node=8 -m qwen_sft.train \
  --config configs/run/qwen38_8gpu_tp4.toml --init "$OUT/qwen38_init" --out "$OUT/qwen38_tp4"
```

`train.compile = true` 启用语言主干的 dynamic Inductor 编译。运行 Megatron ZeRO-3 或 PyTorch FSDP2 时使用默认的 `CUDA_DEVICE_MAX_CONNECTIONS`。完整测试日志和每步 trace 可交给 `tools/compare_performance.py --peak-bf16-tflops 989.4` 计算 H100 SXM 有效 MFU。
