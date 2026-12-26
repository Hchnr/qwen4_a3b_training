# Qwen3.8-27B Action58 全参 SFT

[English](README.md)

在单机八张 80 GB H100 上运行图文全参 SFT。快速启动使用 TP4、BF16 和 16,384 token 的固定包长，训练 8 步。

## 快速启动

### 1. 准备环境

在仓库根目录激活[训练环境](docs/qwen3.8.md#训练环境)，使用[锁定的 Megatron 源码](third_party/megatron.toml)，确保[本地模型](configs/model/qwen3_8_27b_vl.toml)和 [Action58 清单及数据](configs/data/58src.toml)可通过配置中的路径读取。

```bash
export MEGATRON_DIR="${MEGATRON_DIR:-/path/to/pinned/Megatron-LM}"
export PYTHONPATH="$MEGATRON_DIR:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

### 2. 导入权重并启动训练

```bash
MODEL=/share-mixed/project/eai_pwm/models/Qwen3.8-27B
mkdir -p outputs
RUN_ROOT=$(mktemp -d "$PWD/outputs/qwen38.XXXXXX")
INIT="$RUN_ROOT/init-tp4"

python -m torch.distributed.run --standalone --nproc-per-node=4 \
  "$MEGATRON_DIR/examples/bridge/conversion/run_conversion.py" import \
  --device gpu --hf-model "$MODEL" --megatron-path "$INIT" \
  --tp 4 --pp 1 --ep 1 --etp 1

CUDA_DEVICE_MAX_CONNECTIONS=1 PYTORCH_ALLOC_CONF=expandable_segments:True \
  python -m torch.distributed.run --standalone --nproc-per-node=8 -m qwen_sft.train \
  --config configs/run/qwen38_8gpu_tp4.toml --init "$INIT" --out "$RUN_ROOT/tp4"
```

训练日志会打印步数和 loss。配置、训练轨迹和断点保存到 `$RUN_ROOT/tp4`。再次运行可以复用 `$INIT`，并给 `--out` 指定新目录。

## 更多文档

- [Qwen3.8 环境配置、训练方案与性能测试](docs/qwen3.8.md)
- [Qwen3.5-9B 环境配置、八卡配方与 CPU 验证](docs/qwen3.5.md)
- [CPU 验证、数据检查与训练审计](docs/validation.md)
- [Qwen4 训练与实验复现](docs/qwen4.md)
