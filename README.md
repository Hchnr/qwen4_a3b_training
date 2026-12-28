# Qwen3.8-27B Action58 SFT

[简体中文 README](README.zh-CN.md)

Run full-parameter vision-language SFT on a single node with eight 80 GB H100 GPUs. The TP4 quickstart runs eight BF16 training steps with fixed 16,384-token packs.

## Quickstart

### 1. Prepare the environment

From the repository root, activate the CUDA environment from the [setup guide](docs/qwen3.8.md#训练环境). Use the [pinned Megatron checkout](third_party/megatron.toml) and make the [local model](configs/model/qwen3_8_27b_vl.toml) and [Action58 manifest and datasets](configs/data/58src.toml) available at their configured paths.

```bash
export MEGATRON_DIR="${MEGATRON_DIR:-/path/to/pinned/Megatron-LM}"
export PYTHONPATH="$MEGATRON_DIR:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

### 2. Import the checkpoint and train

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

The training log prints the iteration and loss. The run writes its configuration, traces and checkpoint under `$RUN_ROOT/tp4`. For another run, reuse the imported `$INIT` with a fresh `--out` directory.

## Further reading

- [Qwen3.8 setup, training configurations and benchmarks](docs/qwen3.8.md)
- [Qwen3.5-9B setup, eight-GPU presets and CPU checks](docs/qwen3.5.md)
- [CPU validation, data checks and training audits](docs/validation.md)
- [Qwen4 training and reproduction guide](docs/qwen4.md)
