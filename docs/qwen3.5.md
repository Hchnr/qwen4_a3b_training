# Qwen3.5-9B 训练参考

[English README](../README.md) · [中文快速开始](../README.zh-CN.md)

Qwen3.5-9B 与 Qwen3.8-27B 同属稠密混合视觉语言架构，已有训练入口、Action58 数据协议和权重校验可直接复用。模型为 32 层解码器（Megatron Bridge 展开为 64 层）、16 个查询头、4 个 KV 头和 248,320 词表，视觉塔深度 27。训练使用官方图文模板并关闭思考，只监督动作文本与结束符。

## 训练环境

环境与依赖同 [Qwen3.8 训练环境](qwen3.8.md#训练环境)：NVIDIA PyTorch 26.04、CUDA 13.2、Transformer Engine `2.22.0+d05e4b8` 和[锁定的 Megatron 源码](../third_party/megatron.toml)。激活环境后：

```bash
export PYTHONPATH="$MEGATRON_DIR${PYTHONPATH:+:$PYTHONPATH}"
python -m qwen_sft.train --config configs/run/qwen35_8gpu_tp4.toml \
  --out "$PWD/outputs/qwen35-validate" --validate-config
```

默认模型目录写在 `model.hf_path`，对应 Hugging Face 版本 `c202236235762e1c871ad0ccb60c8ee5ba337b9a`。在其他挂载点运行时，将 `hf_path` 指向同一份权重。模型文件摘要固定在 [assets.py](../src/qwen_sft/assets.py)，数据清单和缓存仍来自 [58src.toml](../configs/data/58src.toml)。

## 八卡训练配方

下表为每包 token 的初始预算，尚未在本轮 CPU 开发阶段做 GPU 显存压测；上卡后按实际显存与吞吐再调整。所有配方复用快速开始的 TP4 Bridge 初始权重 `INIT`。

| 配方 | 并行布局 | AdamW | 每包 token |
|---|---|---|---:|
| [Megatron DDP](../configs/run/qwen35_8gpu.toml) | TP1，DP8 | CPU | 8,192 |
| [Megatron TP2](../configs/run/qwen35_8gpu_tp2.toml) | TP2 + SP，DP4 | CPU | 16,384 |
| [Megatron TP4](../configs/run/qwen35_8gpu_tp4.toml) | TP4 + SP，DP2 | CPU | 32,768 |
| [Megatron TP8](../configs/run/qwen35_8gpu_tp8.toml) | TP8 + SP，DP1 | CPU | 65,536 |
| [Megatron ZeRO-3](../configs/run/qwen35_8gpu_zero3.toml) | TP1，DP8，Megatron FSDP v2 | CPU | 32,768 |
| [TP2 + Megatron ZeRO-3](../configs/run/qwen35_8gpu_zero3_tp2.toml) | TP2 + SP，DP4，Megatron FSDP v1 | GPU | 16,384 |
| [TP4 + Megatron ZeRO-3](../configs/run/qwen35_8gpu_zero3_tp4.toml) | TP4 + SP，DP2，Megatron FSDP v1 | GPU | 32,768 |
| [PyTorch FSDP2](../configs/run/qwen35_8gpu_torch_fsdp2.toml) | TP1，DP8 | GPU | 16,384 |

导入权重与启动方式同 [Qwen3.8 快速开始](../README.zh-CN.md#2-导入权重并启动训练)，将 `MODEL` 换成 `/share-mixed/project/eai_pwm/models/Flora/Qwen3.5-9B`，并把 `--config` 换成本文对应配方。TP 配方使用 `CUDA_DEVICE_MAX_CONNECTIONS=1`；Megatron ZeRO-3 与 PyTorch FSDP2 使用默认 `CUDA_DEVICE_MAX_CONNECTIONS`。

## 性能调优候选

以下配方用于 MFU 调优（待 GPU 压测筛选），复用上面的拓扑与模型配置：

| 候选配置 | 相对基准的变化 | 设计目的 |
|---|---|---|
| [DDP GPU 优化器](../configs/run/qwen35_8gpu_ddp_gpuopt.toml) | TP1，AdamW 留在 GPU，每包 16,384 | 避免 CPU AdamW 与取数争抢主机 CPU |
| [TP2 GPU 优化器](../configs/run/qwen35_8gpu_tp2_gpuopt.toml) | TP2，AdamW 留在 GPU | 低通信 TP 下消除 CPU optimizer 开销 |
| [TP4 GPU 优化器](../configs/run/qwen35_8gpu_tp4_gpuopt.toml) | TP4，AdamW 留在 GPU | 历史 Qwen3.8 最佳策略的 9B 版本 |
| [TP8 GPU 优化器](../configs/run/qwen35_8gpu_tp8_gpuopt.toml) | TP8，AdamW 留在 GPU | 纯 TP 极长打包 |
| [TP4 CPU 优化器重叠](../configs/run/qwen35_8gpu_tp4_cpu_overlap.toml) | 保留 CPU AdamW，开启 D2H/H2D 重叠 | 对比 host offload 重叠收益 |
| [TP4 GPU 优化器 GBS32](../configs/run/qwen35_8gpu_tp4_gpuopt_gb32.toml) | 全局 batch 8 → 32 | 摊销每步 optimizer 与调度开销 |

## 八卡 BF16 性能配方

`configs/run/qwen35_bf16_16128_g32_core24_attn8_vgroup3_strided_gate_dynamo16_decoder_slab_validate24.toml` 是已测的 Qwen3.5-9B 单节点八卡 Action58 全参数 SFT 配方：固定包长 16,128，GBS32、GA4，PyTorch FSDP2 DP8，GPU AdamW，BF16，语言与视觉模块 static compile（TE 等位置存在图中断），保留语言投影、按三层分组重计算视觉塔，并以两个预注册缓冲区为 decoder AllGather 使用 NCCL Copy Engine。使用 Action58 真实样本并循环固定 pack，packing 和 padding 不截断内容。

实验版本 `55b8d05` 的 24 步测试，统计第 5–24 步的有效 MFU 为 **47.36%**，非 padding 吞吐 **72,683 token/s**，平均 **6.955 秒/步**；未完成全模型数值等价和长期收敛验证。此结果不代表合并到当前主分支后的复测结果。

此实验性双缓冲路径只允许单节点 8 张 H100 和代码内锁定版本的 PyTorch/NCCL，启动需指定初始权重 `--init ... --no-checkpoint`；目前不支持 checkpoint 保存或断点续训。每个 rank 另有约 0.563 GiB 缓冲区不计入 PyTorch allocated/reserved 显存。需要保存、恢复或不同运行环境时，请使用原生 AllGather 配方。

## 训练打点与 SwanLab

训练默认关闭打点，保证普通训练（包括 Qwen4）没有额外文件与计时开销。设置环境变量即可启用本地 JSONL 打点和 SwanLab 上传：

```bash
export QWEN_SFT_TELEMETRY=1                 # 写 <out>/telemetry/steps.jsonl
export SWANLAB_MODE=online                  # online / local / offline / disabled
export SWANLAB_PROJECT=qwen35-mfu
export SWANLAB_API_KEY=...                  # 也可提前 swanlab login；local 模式可不填
export SWANLAB_HOST=https://<your-swanlab-host>   # 可选，私有部署时使用
# 主训练环境通过 PYTHONPATH 复用安装在 bridge 环境里的 SwanLab：
BRIDGE=/share-mixed/project/eai_pwm/home/hcr/venv/cosmos-swanlab-bridge/lib/python3.12/site-packages
PYTHONPATH="$BRIDGE:${PYTHONPATH:-}"
```

每步 `on_log` 时由 rank 0 上报，指标按 `/` 分组，方便 SwanLab 直接分面板：

- `train/*`：`loss`、`grad_norm`、`learning_rate`、`elapsed_seconds`、`step_ms`、`consumed_samples`
- `throughput/*`：physical / nonpadding / supervised tokens/s、questions/s、samples/s、images/s
- `tokens/*`：physical / nonpadding / supervised / padding 数量、padding 比例、监督 token 占比
- `geometry/*`：样本数、题目数、图片数、序列长度均值、causal pair 数、vision patch 数、merge token 数等原始统计
- `flops/*`：`useful_total`、`dense_mlp`、`gdn`、`language_attention`、`lm_head`、`vision` 及各自 `useful_share_percent/*`
- `mfu/*`：`useful_mfu_percent`（与 `compare_performance.py` 稠密口径一致）、`useful_tflop_sum`、`useful_tflops_per_gpu`、`model_tflops_per_gpu`（Megatron 原生吞吐）、`model_percent`、`peak_bf16_tflops_per_gpu`、`world_size`，以及直接算 MFU 所需的中间数据：
  - `mfu/coefficient/*`：`linear_per_token`、`dense_mlp_per_token`、`gdn_per_token`、`language_attention_per_token`、`lm_head_per_token`、`causal_per_pair`、`vision_per_patch`、`vision_per_merge`、`vision_quadratic`、`merge_unit` 以及层数/参数量
  - `mfu/count/*`：`tokens`、`causal_pairs`、`vision_patch_count`、`vision_merge_tokens`、`vision_square_sum`、`samples`、`images`、`questions`、`padding_tokens`、`supervised_tokens`
  - 可直接复算：`useful = linear_per_token * tokens + causal_per_pair * causal_pairs + vision_per_patch * vision_patch_count + vision_per_merge * vision_merge_tokens + vision_quadratic * vision_square_sum`，`mfu% = 100 * useful / (peak * 1e12 * world_size * step_seconds)`
- `memory/*`：当前/峰值 allocated、reserved、free、total、cache、fragmentation、显存使用率
- `phase/*` 和兼容的 `phase_*`：各阶段 `seconds`、`fraction`、`calls`（`native_train_step`、`forward_backward`、`optimizer_step`、`dataloader_next`、`empty_cache`、`cpu_adamw_fused`、`optimizer_enqueue_d2h`、`fsdp_cpu_*`、`tp_batch_*` 等）

另保留原有扁平 key（如 `mfu_percent`、`loss`、`physical_tokens_per_second`）兼容已有看板。阶段打点只在 rank 0 安装，使用主机时钟，不插入 CUDA 同步。SwanLab 不可用或网络失败时只发 warning 并继续本地记录，不中断训练。

## 后续待办

- 待 GPU 空闲后，用 [compare_performance.py](../tools/compare_performance.py) 对基准与性能候选逐一测量 MFU、显存和吞吐，筛选并回填最终配方；目标有效 MFU 达到 30%。
- 全部配置仍需在 GPU 上进行正确性与显存验证，当前仅完成 CPU 配置校验与契约测试。

## CPU 验证

```bash
QWEN35_HF_PATH=/share-mixed/project/eai_pwm/models/Flora/Qwen3.5-9B \
  python -m pytest -q tests/unit/test_run_settings.py tests/contract/test_conversation.py
```

`tests/unit/test_run_settings.py` 检查八卡全部 Qwen3.5 配方的拓扑、梯度累积和 Qwen4 专用开关隔离；`tests/contract/test_conversation.py` 用本地固定快照核对模板、图像展开和监督对齐。
