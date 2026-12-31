# Qwen3.8-27B 训练参考

[English Quickstart](../README.md) · [中文快速开始](../README.zh-CN.md)

Action58 全参数 SFT 更新视觉塔、视觉合并层和语言模型。官方图文模板关闭思考，只监督动作文本与结束符。固定长度 packing 保留各问答的独立因果边界，语言注意力和 GDN 共用分段。

## 训练环境

八卡结果来自 H100 SXM 80 GB、Python 3.12、NVIDIA PyTorch 26.04/CUDA 13.2 环境，Transformer Engine 使用 `2.22.0+d05e4b8`。训练使用镜像的 PyTorch、Triton、CUDA、NCCL 和 `nvcc`。 [版本锁定](../third_party/megatron.toml) · [项目依赖](../env/training-constraints.txt)

The tested stack uses NVIDIA PyTorch 26.04, CUDA 13.2, and a source build of Transformer Engine `2.22.0+d05e4b8`. Use an existing matching environment or use these commands in the NVIDIA image to reconstruct its dependency layers. The commands preserve the image's PyTorch, Triton and NCCL.

```bash
# Run from the repository root. Choose fresh checkout paths.
MEGATRON_DIR="$PWD/../Megatron-LM"
git clone https://github.com/yifeis7/Megatron-LM.git "$MEGATRON_DIR"
git -C "$MEGATRON_DIR" checkout --detach 5c5da125f91bad5503894347972bfd876f38e60d

uv venv --seed --system-site-packages --python "$(command -v python)" .venv-gpu
source .venv-gpu/bin/activate
uv pip install --python "$(command -v python)" -c env/training-constraints.txt \
  flask-restful==0.3.10 gigatoken==0.11.0 omegaconf==2.4.0 sentencepiece==0.2.3 \
  huggingface-hub==2.8.0 tokenizers==0.23.3 safetensors==0.8.0
uv pip install --python "$(command -v python)" --no-deps -r env/training-constraints.txt \
  fla-core==0.6.0 accelerate==1.16.0 pydantic-core==2.46.5 typing-inspection==0.4.5 \
  nvidia-cudnn-frontend==1.35.0 onnxscript==0.7.2
uv pip install --python "$(command -v python)" --no-deps -e .

TE_DIR="$PWD/../TransformerEngine"
git clone https://github.com/NVIDIA/TransformerEngine.git "$TE_DIR"
git -C "$TE_DIR" checkout --detach d05e4b83f3da7035e0bfae2d635608be86829bed
git -C "$TE_DIR" submodule update --init --recursive
NVTE_FRAMEWORK=pytorch NVTE_CUDA_ARCHS=90 \
  uv pip install --python "$(command -v python)" --no-build-isolation --no-deps "$TE_DIR"

export PYTHONPATH="$MEGATRON_DIR${PYTHONPATH:+:$PYTHONPATH}"
```

Megatron Core、Bridge 和 training API 均从这个干净的 checkout 导入。FLA 的 GDN 反向使用 TileLang 0.1.16 和 Apache TVM FFI 0.1.12。可先运行这一命令检查实际导入的 checkout 和训练配方。 This check runs without GPUs and before importing a checkpoint.

```bash
python -m qwen_sft.train --config configs/run/qwen38_8gpu_tp4.toml \
  --out "$PWD/outputs/qwen38-validate" --validate-config
```

默认模型目录写在 `model.hf_path`，对应 Hugging Face 版本 `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`。在其他挂载点运行时，将 `hf_path` 和快速开始中的 `MODEL` 指向同一份权重。`data.manifest_toml` 和 `data.episode_cache` 指向 58 源清单和缓存，训练会校验清单字节、样本来源顺序和采样权重。 [模型配置](../configs/model/qwen3_8_27b_vl.toml) · [数据配置](../configs/data/58src.toml) · [数据检查](validation.md)

## 外部 ActionTrace 和 Reasoning VQA

[64 卡对话训练接入](qwen3.8-dialogue.md) 从外部已发布数据读取 ActionTrace 和 Reasoning VQA，按对话数 80:20 混合，生成可恢复的固定长度 BFD 排包。

## 八卡训练配方

以下为仓库预设的每包 token 预算。长包性能和显存边界使用单独的测试配置。

| 配方 | 并行布局 | AdamW | 每包 token |
|---|---|---|---:|
| [Megatron TP4](../configs/run/qwen38_8gpu_tp4.toml) | TP4 + SP，DP2 | CPU | 16,384 |
| [Megatron TP8](../configs/run/qwen38_8gpu_tp8.toml) | TP8 + SP，DP1 | CPU | 32,768 |
| [Megatron ZeRO-3](../configs/run/qwen38_8gpu_zero3.toml) | TP1，DP8，Megatron FSDP v2 | CPU | 16,384 |
| [TP2 + Megatron ZeRO-3](../configs/run/qwen38_8gpu_zero3_tp2.toml) | TP2 + SP，DP4，Megatron FSDP v1 | GPU | 6,144 |
| [TP4 + Megatron ZeRO-3](../configs/run/qwen38_8gpu_zero3_tp4.toml) | TP4 + SP，DP2，Megatron FSDP v1 | GPU | 16,384 |
| [PyTorch FSDP2](../configs/run/qwen38_8gpu_torch_fsdp2.toml) | TP1，DP8 | GPU | 8,192 |

各配方共用 `qwen_sft.train` 和快速开始转换出的 TP4 Bridge 初始权重 `INIT`。TP8 沿用快速开始的环境变量。Megatron ZeRO-3 与 PyTorch FSDP2 使用默认的 `CUDA_DEVICE_MAX_CONNECTIONS`，例如以下 TP4 + ZeRO-3 启动命令。使用新的输出目录。

```bash
RUN_DIR="$RUN_ROOT/zero3-tp4"
set -o pipefail
env -u CUDA_DEVICE_MAX_CONNECTIONS PYTORCH_ALLOC_CONF=expandable_segments:True \
  python -m torch.distributed.run --standalone --nproc-per-node=8 -m qwen_sft.train \
  --config configs/run/qwen38_8gpu_zero3_tp4.toml --init "$INIT" --out "$RUN_DIR" \
  2>&1 | tee "${RUN_DIR}.log"
```

基础预设使用 eager；下面的 BF16 快速配方启用 static/vision/units 编译、打包 GDN 元数据和 CUDA conv 优化。`data.physical_workers` 控制取数并发，`data.prefetch_limit` 控制每 rank 的在途上限。TP8 预设使用 12 worker、384 条预取。 [编译入口](../src/qwen_sft/megatron/compile.py) · [TP8 配置](../configs/run/qwen38_8gpu_tp8.toml)

## 性能复跑

保留训练日志和输出目录中的逐步 trace。下面的示例跳过第 1 步，用 H100 SXM 的 989.4 TFLOP/s BF16 峰值计算有效 MFU。 [性能脚本](../tools/compare_performance.py)

```bash
python tools/compare_performance.py --warmup-steps 1 --peak-bf16-tflops 989.4 \
  --run zero3-tp4 "$RUN_DIR" "${RUN_DIR}.log" --out "$RUN_ROOT/zero3-tp4-performance.json"
```

按相同输入、训练设置和稳态窗口对照数据预取或编译开关。性能脚本汇总有效 token/s、MFU 和峰值显存。


## BF16 高速配方

Qwen3.8-27B 与 Qwen3.5-9B 共用 `Qwen35VLModelBuilder`，因此可以直接复用 Qwen3.5 的 packed BF16 优化。以下配方以 [PyTorch FSDP2 八卡配置](../configs/run/qwen38_8gpu_torch_fsdp2.toml) 为基线：

| 配方 | 包长 / GBS | 说明 |
|---|---|---|
| [qwen38_bf16_16128_g32_fast](../configs/run/qwen38_bf16_16128_g32_fast.toml) | 16,128 / 32 | 峰值 MFU 候选：固定包长，全部 64 个 FFN 位置保留、48 个 GDN 位置核心重算，static/vision/units 编译，TE GDN 后端，packed GDN metadata + CUDA conv，FlashQLA BF16 递推，DP 词表头，norm 融合，masked head 分段与 AdamW BF16 余数 |
| [qwen38_bf16_16128_g32_keep16](../configs/run/qwen38_bf16_16128_g32_keep16.toml) | 16,128 / 32 | 显存均衡：保留 16 个 FFN 并关闭 GDN 核心重算，首次在 80 GB 卡上试跑可优先选它 |
| [qwen38_bf16_16128_g32_keep8](../configs/run/qwen38_bf16_16128_g32_keep8.toml) | 16,128 / 32 | 显存偏紧时的回退：只保留 8 个 FFN，并关闭 GDN 核心重算 |
| [qwen38_bf16_16128_g16_fast](../configs/run/qwen38_bf16_16128_g16_fast.toml) | 16,384 / 16 | 较小 batch 的快速配方，关闭固定包平衡 |

这些配方启用了 `data.host_vision_grid`、`data.host_vision_frame_offsets`、`data.fixed_device_inputs`、`data.precompute_mrope`、`data.pack_segment_alignment = 4`、`data.balance_fixed_packs`、`train.compile_static`、`train.compile_vision`、`train.compile_vision_units`、`train.gdn_norm_fusion`、`train.fused_residual_rmsnorm`、`train.fla_grouped_value_heads = false`、`train.gdn_kernel_backend = "transformer_engine"`、`train.packed_gdn_metadata`、`train.packed_gdn_cuda_conv`、`train.gdn_flashqla`、`train.dp_vocabulary_head`、`train.masked_head_chunk_rows = 4096`、`train.skip_masked_head_backward_unshard`、`train.torch_fsdp2_adam_master_remainders`、`train.decoder_retain_mlp_layers = 64`、`train.recompute_retained_ffn_norm`、`train.recompute_retained_swiglu`、`train.gdn_core_recompute_positions`、`train.torch_fsdp2_accumulate_vision_layers` 和 `train.vision_balance = false`。GDN 的 24/48 头、non-square 注意力和 GDN 输出投影、partial mRoPE 与 64/128 decoder positions 均已按 Qwen3.8 配置动态校验。

启动方式与同一 FSDP2 目录保持一致，只需替换配置名；例如 GPU 空闲后可直接运行：

```bash
RUN_DIR="$RUN_ROOT/qwen38-fast"
PYTORCH_ALLOC_CONF=expandable_segments:True python -m torch.distributed.run \
  --standalone --nproc-per-node=8 -m qwen_sft.train \
  --config configs/run/qwen38_bf16_16128_g32_fast.toml \
  --init "$INIT" --out "$RUN_DIR" 2>&1 | tee "${RUN_DIR}.log"
```
