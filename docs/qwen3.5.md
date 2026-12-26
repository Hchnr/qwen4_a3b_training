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

每步 `on_log` 时由 rank 0 上报：`loss`、`grad_norm`、`learning_rate`、`elapsed_seconds`、token 吞吐、`useful_tflops_per_step`、按 [compare_performance.py](../tools/compare_performance.py) 稠密口径计算的 `mfu_percent`、显存峰值，以及各阶段耗时 `phase_<name>_seconds` / `phase_<name>_fraction`（`native_train_step`、`forward_backward`、`optimizer_step`、`dataloader_next`、`empty_cache`、`cpu_adamw_fused`、`optimizer_enqueue_d2h`、`fsdp_cpu_*`、`tp_batch_*`）。Megatron 与 PyTorch FSDP2 入口均支持；阶段打点只在 rank 0 安装，使用主机时钟，不插入 CUDA 同步。SwanLab 不可用或网络失败时只发 warning 并继续本地记录，不中断训练。

## 后续待办

- 待 GPU 空闲后，用 [compare_performance.py](../tools/compare_performance.py) 对基准与性能候选逐一测量 MFU、显存和吞吐，筛选并回填最终配方；目标有效 MFU 达到 30%。
- 全部配置仍需在 GPU 上进行正确性与显存验证，当前仅完成 CPU 配置校验与契约测试。

## CPU 验证

```bash
QWEN35_HF_PATH=/share-mixed/project/eai_pwm/models/Flora/Qwen3.5-9B \
  python -m pytest -q tests/unit/test_run_settings.py tests/contract/test_conversation.py
```

`tests/unit/test_run_settings.py` 检查八卡全部 Qwen3.5 配方的拓扑、梯度累积和 Qwen4 专用开关隔离；`tests/contract/test_conversation.py` 用本地固定快照核对模板、图像展开和监督对齐。
