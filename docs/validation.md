# CPU 验证与训练审计

[Qwen3.8 Quickstart](../README.zh-CN.md) · [Qwen4 复跑](qwen4.md)

以下命令从仓库根目录运行。数据输入包括因果多视角首帧、任务指令、State128 文本和动作行范围，监督为 `act128-v1` 动作文本与回答结束符。

## CPU 回归

在独立终端中用 Python 3.12 和 [CPU 依赖清单](../env/cpu-reference.txt) 创建验证环境。清空 `LD_LIBRARY_PATH` 可避免加载宿主 CUDA 版 PyTorch 的动态库。

```bash
uv venv --python 3.12 .venv-cpu
uv pip install --python .venv-cpu/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  -r env/cpu-reference.txt
uv pip install --python .venv-cpu/bin/python --no-deps -e .
source .venv-cpu/bin/activate
export LD_LIBRARY_PATH='' CUDA_VISIBLE_DEVICES=''

QWEN4_HF_PATH=/share-mixed/project/eai_pwm/models/Qwen4-35B-A3B \
QWEN38_HF_PATH=/share-mixed/project/eai_pwm/models/Qwen3.8-27B \
QWEN35_HF_PATH=/share-mixed/project/eai_pwm/models/Flora/Qwen3.5-9B \
  python -m pytest -q tests/unit tests/contract
```

当 CPU 环境可以导入 [锁定的 Megatron 源码](../third_party/megatron.toml) 时，可通过 Gloo 运行原生接口契约测试。损失测试用不同回答长度验证 DP=2、GA=1/3 的交叉熵和梯度与串行有效 token 均值一致。

```bash
MLM=/path/to/pinned/Megatron-LM
PYTHONPATH="$MLM${PYTHONPATH:+:$PYTHONPATH}" QWEN_MEGATRON_CPU_CONTRACT=1 \
  CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/contract/test_native_*.py
```

## 数据与模型预检

`MANIFEST` 默认为 [Action58 数据配置](../configs/data/58src.toml) 使用的清单。将 `MODEL` 设为所检查型号的本地权重目录。

```bash
MANIFEST=/share-mixed/project/eai_pwm/home/hcr/repos/cosmos-framework-pwm/examples/toml/sft_config/action128_pretrain_state_h1_58src_192gpu.toml
MODEL=/share-mixed/project/eai_pwm/models/Qwen3.8-27B
OUT=$(mktemp -d /tmp/qwen-sft.XXXXXX)

python tools/inspect_58src.py --toml "$MANIFEST" --check-all-roots --out "$OUT/preflight"
python tools/check_windows.py --toml "$MANIFEST" --all-sources \
  --media-policy causal_first --out "$OUT/windows"
python tools/profile_text.py --toml "$MANIFEST" --hf "$MODEL" --windows-per-source 16 \
  --chunk-rows 1 2 4 --include-whole --real-images --workers 4 --out "$OUT/profile"
python tools/inspect_model.py --hf "$MODEL" --out "$OUT/model_inventory"
```

`check_windows.py --compare-legacy` 对照同帧像素。数值对照用旧仓环境运行 `tools/legacy_window_snapshot.py`，再把生成的摘要传给 `check_windows.py --legacy-summary`。扫描脚本保留采样失败及预算溢出的记录，并返回失败状态。`inspect_model.py --hash-shards` 读取并记录全部权重分片的内容摘要。

## 训练审计与恢复对照

```bash
RUN=/path/to/completed-run
python tools/audit_training_run.py --run "$RUN" --out "$RUN/audit.json"
```

训练审计从 `run_config.json` 和已提交轨迹复核调度，输出覆盖矩阵、候选跳过原因和按源监督统计。训练输出目录、代码、依赖、拓扑和配置应与首次启动一致，严格恢复选择最新的完整模型和数据断点。停止选项保留原计划步数和学习率曲线，`--stop-after-step` 在退出前同步保存。

`tools/compare_runs.py` 对照连续与恢复训练的精确字段和逐步 CE，另提供局部 CE 超差与参数抽样哈希诊断。历史轨迹缺少诊断字段时会标记可用性。完整复跑命令见 [Qwen4 恢复对照](qwen4.md#训练与恢复对照)。

## 动作文本生成验证

`tools/eval_action_text.py` 使用 `--config` 对应模型的处理器，从官方或导出的 Hugging Face 权重贪心解码。完整生成需要 `accelerate`。使用 `--prepare-only` 可在 CPU 上验证真实 prompt 和图像，无需加载生成权重。案例 JSONL 每行提供 `source_position`、`episode_index`、`window_index`、`row_start` 和 `row_end`。
