# v0.0.1 实施计划　Qwen4-35B-A3B 图文动作 SFT

2026-12-21 · 配套 [design.md](./design.md) · 工作目录 `/share-mixed/project/eai_pwm/home/hcr/repos/qwen4_a3b_training`

## 1. 交付标准与执行顺序

目标是用指定 58src 的真实数据，在 Megatron 上跑出一份可恢复、可复核的 Qwen4 训练测试。每条样本由多视角首帧拼图、指令、State128 文本和请求行范围组成，目标是原生 LM head 生成的 Action128 文本。只对回答和结束符计算 next-token CE。训练代码不依赖 ms-swift、Relax 或旧三塔训练循环。

**当前进度。** 已完成设计期只读核查，详见设计附录 A。已读 58 份 catalog、每源一个训练窗口的数值与命令、模型配置和权重头部，已执行 P0 的只读检查并重算首个源调度周期。图像 token 数采用预留预算。下述模块、脚本、作业和验收均为待实现内容。示例命令是拟定接口，只有明确标成“现有文件”的部分能直接用于当前工作区。

### 1.1 哪些结果算完成

| 编号 | 交付结果 | 最低通过条件 |
|---|---|---|
| D1 | 可复现的模型、数据和依赖清单 | 固定上游 SHA、HF 快照、数据侧代码、镜像、源顺序及变换摘要。每节点逐源预检通过 |
| D2 | 58src 读取与文本往返 | 每源至少 1 个真实媒体窗口和 1 个可监督问答，首帧选择有时间证据，与旧读取器同帧时像素一致。逐段合并的掩码、有效数值、时序和状态符合协议 |
| D3 | 图文输入与标签 | 全部原生视觉槽、标签和推理前缀对齐。数值/时间没有从未来进入输入。覆盖缺状态、动态维和尾窗 |
| D4 | 正式 Qwen4 图文权重与计算 | 1,435 个应映射键有对照，31 个 MTP 例外逐项列出。原生路由和重放结果分开报告，见 P5 |
| D5 | Megatron 真实训练 | 逐源覆盖 58 个槽，另起独立的加权 100 次更新。无空监督、无 NaN/Inf、冻结边界正确、Qwen 参数确实改变 |
| D6 | 可恢复 | 在同一拓扑和定义下重启，后续至少 10 次更新逐微批对账，另测错误和未完成断点拒载 |
| D7 | 生成与复盘 | 能从纯输入 prompt 自由生成可解析动作，提供格式、覆盖、数值误差、时延、峰值显存和限制说明。留下复跑命令与证据 |

D1–D3 可以先交付为数据验收。D4 中的原生数值门槛未过时，可继续隔离的 D5–D7 工程测试，报告必须标注“原生数值未对齐”。代理模型、合成图像、只做前向或只跑纯文本都不能取代正式图文测试。192 卡扩展与一次回答完整 2 秒作为后续独立实验。

### 1.2 依赖关系与任务拆分

```text
P0 版本与环境 ┬→ P1 源清单 → P2 读取与对照 → P3 文本/图像/标签 ─┐
               ├→ P4 调度与恢复单测 ──────────────────────────┤
               └→ P5 模型适配/转换/数值 → P6 Megatron 集成 ──┤
                                                               ↓
                   P7 固定样本与容量 → P8 逐源 + 加权训练 → P9 恢复与评估
                                                               ↓
                                             P10 结论、复跑包与可选扩展
```

建议分为三条可并行的工作线。数据线负责 P1–P3，以 CPU 为主。训练线负责 P5–P6，优先在代理模型验证接口。可靠性线先完成 P4 的纯调度与假的外部迭代器，再接 P6 和 P9。三线在 P0 统一 `Window`、`TokenBatch`、`LoaderState` 字段以及版本规则。每个阶段按独立变更提交，失败时只回退相关配置或补丁。

### 1.3 拟建目录与职责

```text
qwen4_a3b_training/
  pyproject.toml
  env/                          # training 与 hf-reference 分环境锁定、镜像摘要
  third_party/                  # 上游版本、数据抽取来源、许可、补丁和校验
  configs/
    data/58src.toml             # 指向原始 T 和预期摘要，不复制 58 行权重
    model/qwen4_35b_a3b_vl.toml
    run/{proxy,debug8,coverage8,weighted8,scale32}.toml
  src/qwen4_train/
    config.py                   # 显式区分数据继承字段、任务设置和 Megatron 配置
    data/
      catalogs.py               # catalog、根路径、发布契约、全局注册表
      windows.py                # 状态、动作、时间、掩码、命令
      media.py                  # 视角、时轴、首帧与增强
      schedule.py               # 源周期、episode 分片、分段选择
      loader.py                 # 外部迭代器、候选、提交与恢复
    sft/
      action_text.py            # 纯函数格式化、解析、重建和协议错误
      conversation.py           # Qwen4ChatEncoder、视觉占位与目标
      collate.py                # CPU batch、长度策略、单次 shift
    megatron/
      recipe.py                 # 本地原生配方、模型初始化与冻结
      provider.py               # CustomDatasetConfig、外部加载器
      step.py                   # 图文前向、CE 与必要通信
      callbacks.py              # 成功提交、每 rank 元数据、日志
    evaluation/
      parity.py                 # HF/Bridge、梯度与路由对照
      generate.py               # 隔离的自由生成
      metrics.py                # 维度、时序、误差和覆盖分母
    train.py
  tools/                        # 预检、固定样本、长度扫描、转换、恢复比对
  tests/{unit,contract,distributed,fixtures}/
  plans/v0.0.1_kickoff/         # 本计划和设计
```

运行产物保存到独立输出目录，仓库只保存源码、配置、合成小样本和脱敏摘要。原始图像、任务全文、私有路径展开后的逐样本日志、模型权重与检查点不进 Git。每次启动保存最终解析后的配置和其 SHA，产物目录按实验 ID 隔离。coverage、overfit 与 weighted 不共享可写断点目录。

## 2. P0　锁定基线与给定资产

**输入。** 设计第 2–3 节中的 M、C、T 和固定 Megatron 快照。下文 `G` 代表 `C/cosmos_framework/data/generator`。先检查可用存储、GPU 资源分配、容器挂载与磁盘空间。选择独立的作业输出根，避免覆盖旧实验。

**现有文件的只读检查**可先在当前主机执行。下列命令不加载模型权重，不访问训练 GPU。

```bash
C=/share-mixed/project/eai_pwm/home/hcr/repos/cosmos-framework-pwm
T="$C/examples/toml/sft_config/action128_pretrain_state_h1_58src_192gpu.toml"
M=/share-mixed/project/eai_pwm/models/Qwen4-35B-A3B

git -C "$C" rev-parse HEAD
git -C "$C" status --short
sha256sum "$T" "$M/config.json" "$M/model.safetensors.index.json" "$M/tiktoken.model"
sha256sum "$M/encoding_qwen4.py" "$M/tokenization_qwen4.py" "$M/processing_qwen4.py"
head -n 1 "$M/.cache/huggingface/download/config.json.metadata"
LD_LIBRARY_PATH='' "$C/.venv-pytorch214/bin/python" -B - "$T" <<'PY'
import hashlib, json, pathlib, sys, tomllib
from collections import Counter
import numpy as np
import pyarrow.parquet as pq
path = pathlib.Path(sys.argv[1])
cfg = tomllib.loads(path.read_text())["dataloader_train"]
ds = cfg["datasets"]
pairs = [[d["path"], d["ratio"]] for d in ds]
digest = hashlib.sha256(json.dumps(pairs, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
assert digest == "5f1c2e97378ada897857c29f632bb1f866f1814472e36c95fba223750a73690b"
assert len(ds) == len({p for p, _ in pairs}) == 58
assert cfg["action_use_state"] and cfg["seed"] == 42
assert cfg["logical_workers"] == [0] * 58
versions = Counter()
for p, w in pairs:
    assert type(w) is int and w > 0
    pf = pq.ParquetFile(p)
    assert pf.metadata.num_rows == 1
    row = pf.read().to_pylist()[0]
    spec = json.loads(row["data"])
    assert row["type"] == "action" and spec["adapter"] == "unified_action128"
    assert spec["episode_filter"] == {"data_role": "training", "training_eligible": True}
    assert spec["window_duration_seconds"] == spec["window_stride_seconds"] == 2
    assert spec["tail_policy"] == "pad_mask"
    versions[spec["source_schema_version"]] += 1
order = [i for i, (_, w) in enumerate(pairs) for _ in range(w)]
assert len(order) == 100000 and sum(i >= 52 for i in order) == 40000
h = hashlib.blake2b(digest_size=8, person=b"cosmosdl")
h.update(f"microbatch\0{cfg['seed']}\0{0}".encode())
np.random.RandomState(int.from_bytes(h.digest(), "big") % 2**32).shuffle(order)
assert hashlib.sha256(bytes(order)).hexdigest() == "72bb548be0239105d0eb60ef8edc87060fd3facd31383213232b11ab3efa60bd"
print(versions, order[:16], len(set(order[:100])), len(set(order[:300])))
PY
```

### P0.1 固定软件栈

- [ ] 从 [#10790](https://github.com/NVIDIA/Megatron-LM/pull/10790) 取得目标提交 `5c5da125f91bad5503894347972bfd876f38e60d`。可通过 PR ref 或作者仓库取得，校验完整提交 SHA，不能用移动的 PR head 或 main 自动替换。保存仓库 URL、提交、补丁、变更文件及许可证。若已有正式上游版本，按 P5 同题对照后再选择。
- [ ] 为训练入口创建独立运行环境。按 [固定 pyproject](https://github.com/yifeis7/Megatron-LM/blob/5c5da125f91bad5503894347972bfd876f38e60d/pyproject.toml#L76-L86) 的 Transformers 范围 `>=5.21.1,<5.25,!=5.24.0` 与 [正式配置兼容代码](https://github.com/yifeis7/Megatron-LM/blob/5c5da125f91bad5503894347972bfd876f38e60d/megatron/bridge/models/qwen/qwen4_moe/hf_config.py) 验证。HF 对照环境单独固定有正式 Qwen4 实现的 Transformers 版本（候选从 5.26 系列验证）。旧仓虚拟环境只运行旧逻辑对照。不要在原环境上就地升级。
- [ ] 保存 Python、PyTorch、CUDA driver/runtime、NCCL、Transformer Engine、FlashAttention、GDN/QSA 所需实现、tiktoken、Arrow、视频后端的锁定版本。记录 Core 与 Bridge 的 `__file__`，必须来自同一 Megatron-LM checkout。测试未安装 Swift、Relax、旧三塔模型包时能导入新训练模块。
- [ ] 对本地 Qwen4 Python 文件做代码审阅、SHA 校验，启动仅用允许目录和本地文件。设置离线模式，阻止隐式下载不同 revision。不要将未经检查的任意 catalog 字段用作可执行配置或远程 URL。
- [ ] 训练环境若无法直接加载原生 processor，先核实旧版 Transformers 的图像处理器与参数兼容性。可在隔离的固定版本预处理进程返回已校验的 ID、图像和 grid，或做最小兼容补丁。必须通过 P3 逐 ID、逐像素对照，不能静默换 Jinja。

### P0.2 检查点与硬件基线

- [ ] 清点 33 个权重文件、索引所有键、各 tensor 的 dtype、shape、字节范围和文件大小。核验下载版本记录，分批计算完整文件摘要并缓存。区分 header 匹配和内容校验。模型目录保持只读。
- [ ] 记录节点 GPU 型号、可分配显存、NVLink/PCIe 拓扑、跨机网络、CPU 核数、NUMA、本地与共享盘读写带宽、`/dev/shm` 和文件描述符限制。明确激活、词表 CE、转换、检查点缓存均有额外开销。
- [ ] 保存旧仓 HEAD、`git diff` 中涉及数据的实际变更、抽取文件清单及本地脚本来源。`C/cosmos_framework/scripts/dataloader_dry_run.py` 为当时工作树内的未跟踪文件，可参考诊断方式，不将其当作固定提交中的公共接口。

**产物**为 `versions.json`、`assets.sha256`、`environment.txt`、`source_provenance.json` 和资源基线。任何版本变更都重新生成对应摘要。模型转换、数据缓存与训练恢复分别使用自己的版本键。

## 3. P1　建立清单，打通各节点路径

**入口**为 `tools/inspect_58src.py` 和 `src/qwen4_train/data/catalogs.py`。只解析 `T[dataloader_train]` 及其子项。数据清单、源处理语义、训练预算三类配置分开校验，禁止把 192 GPU 文件名当作 world size 配置。

- [ ] 实现 `load_manifest(path) -> list[SourceSpec]`。保留原始位置、dataset、catalog_path、ratio、发布 root 和解析后的 I/O root。同名与子集以原始顺序区分，校验每个 catalog 的行数、type、adapter、schema、过滤器、窗口与尾窗策略。与 [设计附录](./design.md) 全部 58 行逐项比对。
- [ ] 逐节点探测 `/share/mixed/{project,projset}/eai_pwm` 与 `/share-mixed` 对应目录的一致性。旧前缀影响位置 25–43。先检查挂载再走读取器，沿着 episode 中的绝对路径、相对路径、symlink 实际打开一个数值文件、命令索引和每种已声明媒体。只映射 root 无法修复绝对软链。无法解析时输出节点、源、字段、原路径与 errno，禁止重分配比例。
- [ ] 验证 `manifest.json`、`meta/info.json`、两个 normalization 文档、适用的结构门禁和 `meta/episodes`。先跨全源建立 action_domain 字符串 → 全局 index 的稳定映射，再构造 per-source dataset。对同名域的变换、动作语义、embodiment 和 state 映射冲突报错。
- [ ] 检查旧缓存或在独立可写目录生成等价的 Arrow 元数据缓存。验证禁用、冷建、命中三种路径返回相同的 episode 顺序、窗口数量、首尾 key 与过滤摘要。保留源变动时的失效、锁和原子替换。缓存失效只重建索引，不能重排源。
- [ ] 对每个源输出训练 eligible episode 数、窗口数、一个流的最少可分配 block 数、发布 fps 范围、媒体种类、时轴机制和 normalization policy。计算 W=1、DP=8/32/192 的空流风险。有空流时先降低试验 DP 或重新设计并验证虚拟分片，不复制样本补满空 rank。
- [ ] 建立两套独立清单。`reproduction` 严格保持 T 的训练筛选。`holdout` 仅用于另开的泛化实验，优先用发布方可合法使用的独立留出集合。若从合格训练轨迹划出，先生成全局物理轨迹键，按规范化后的原始录制标识、时间覆盖和来源建立跨 eef/joint、子集的等价组，用固定散列整组划分再切窗。无法消歧的轨迹不进入独立验证结论。核验物理组交集为零，训练排除这些组，不在原复现权重上声称独立验证。

**验收**为 58 个清单条目、总权重 100000、六个 Ego 合计 40000、v1/v2 为 1/57、原始 state 开关为 39 关 19 开、运行时全部开。发布策略 A/B/C/D 计数 42/8/7/1。每节点 `sources.jsonl`、`registry.json`、`mount_report.json`、`cache_report.json` 的内容摘要可核对。任何未能访问的源都单列为失败。

## 4. P2　提取旧数据读取，固定真实样本

**目标接口**

```python
def read_window(spec, episode, window_index, *, epoch, media_policy) -> Window | Drop: ...
def select_state(rows, t0, state_transform) -> State | None: ...
def decode_first_frame(episode, rows, t0, *, policy) -> FrameWithClock: ...
```

### P2.1 数值路径

- [ ] 对照 `G/action/unified_action128.py:392–510,852–939,968–1046`，保留 row group 大小限制、只读必要列、episode/index 边界、严格时间戳和 128 维数据类型检查。将 `962–967` 的 Qwen3-VL 分词从新读取路径移除。保留 `current_state`、相对时间与全局域映射。直接返回独立 state 与 action，旧兼容层用状态索引分离。
- [ ] 对 `t0=0`、非零窗、短尾、时间戳精度误差、有效维变化、缺状态和无监督窗逐一测试。对真实时间戳做区间选择，允许动作频率高于 30 Hz。检查观测与第 0 条动作同时间、前一时刻存在状态但当前全掩码、观测只出现在 t0 后等边界。
- [ ] 明确读取数据的单位。在原始物理值上对 action 和 state 分别应用一次发布变换。identity、inactive、quantile clip 与 robot-limit no-clip 都建立断言。无效维变换后置零，合法浮点零必须保留。检查 `action_control_mask & ~action_dim_mask` 为空。
- [ ] 旧仓环境生成小型基准摘要，新环境同 key 双读。核对源位置、episode、窗口、n、Tpad、时间戳、所有掩码、原始命令、归一化域及有效值。布尔字段逐项相同，FP32 归一化建议 `atol=1e-6, rtol=0`，差异定位到首个时间行与维度。原始冻结输入与旧仓输出分别记录，不能只用新代码自证。

优先固定以下几类真实样本，另备每源一个首窗和一个随机非首窗。抽查样本是回归线索，最终以冻结的源摘要和 key 为准。

| 源位置 / episode / 窗口 | 预期检查 | 易犯错误 |
|---|---|---|
| 27 / 0 / 0，DROID eef | 15 Hz，30 行，抽查 10 个有效动作维，300 个监督元素 | 用视频 30 FPS 补动作或只取控制维 |
| 41 / 70258 / 0，RoboTwin joint | 60×16 个监督元素，当前状态全缺 | 误删首个动作或把缺测写成零状态 |
| 52 / 119890 / 0，EgoDex | 有效状态 89 维，动作有效 5,340 元素，控制掩码空 | 把可监督观测当坏样本跳过 |
| 36 / 0 / 0，RoboMIND2.0 eef | 标称 103 Hz，首窗实读 207 行 | 以 `ceil(2*fps)` 覆盖真实行数 |
| 45 / 0 / 0，bench2dex | 不规则时间与 no-clip 发布变换 | 将全部输入强制裁至 ±1 |
| 51 / 0 / 0，univtac | 57 个真实行中 56 行有监督 | 把时间空洞压紧并改写原行号 |
| 42、43，libero 两源 | 分别仅 18、12 个周期槽 | 只跑短加权实验就误判掉源 |

### P2.2 媒体、确定性增强、命令

- [ ] `legacy_first` 使用旧完整解码路径截取 `video[:,0]`，保留 `camera_valid[0]`、布局和时钟。`causal_first` 为训练输入。先比较所选相机、时间及源帧索引，再比较像素。旧路径的 nearest 选择可能取到未来，只将它作为对照。
- [ ] 按 `G/action/media_timeline.py:68–139` 处理各自的 `pts_column`、`frame_mapping`、`source_times_path`、`source_frame_id`、仿射时轴和 clock origin。在发布时钟与相机时钟两级使用不晚于查询点的可用观测。记录请求、映射、实际 PTS 或帧号、时间差和可验证性。对等距、首帧前无历史、慢动作映射和跨窗边界做单测。不同时间基准不得直接相减。
- [ ] 对普通视频、索引 JPEG TAR、MCAP、Zarr/Zarr TAR 等实际发现的后端逐类测首帧。若后端只返回像素，在解码适配层增加真实时间或帧号回执。无观测时该视角置黑且有效位为假，全不可用则隔离记录。不能以请求时间伪充实际解码时间。优先核查首个窗口缺历史帧会否系统性丢失某些源。
- [ ] 先维持单画布和旧视角顺序。训练增强固定 seed、原始 URL、key、epoch，按旧顺序做颜色变化并复原黑缝。worker 重启和并发度改变后，同样本同 epoch 像素一致。评估全关增强。只解一帧的优化必须与相同时间策略下的基准做帧号与像素对照。
- [ ] 解析 `source_task_description` 作为命令，校验非空，拒绝把整段 `ai_caption` 喂给模型。给未来 action、未来帧、结果字段、task_plan、current_subtask 注入哨兵，固定相同请求行和输入，断言 user ID、图像和 grid 未变。命令自身另做人工可用性抽查。

**验收**为 `window_parity.jsonl`、`media_clock.jsonl`、`drop_reasons.json`。至少每源 1 个成功首帧与问答，抽查非零窗和所有实际媒体类别。选中同一帧的同后端基准应逐像素一致。跨后端有差异时报告最大像素误差与原因，不使用相似度掩盖选错帧。不能核证时间的视角不得计入因果输入通过数。

## 5. P3　实现动作文本和 Qwen4 标签

### P3.1 纯文本协议测试

- [ ] 实现 `encode_state`、`encode_actions`、`parse_actions`、`enumerate_chunks`、`select_chunk` 和 `merge_chunks`，协议唯一来源为 [设计第 4 节](./design.md)。含义、维度范围、行号、相对微秒、缩放、空状态、整数写法、换行和舍入模式都写进 golden tests。
- [ ] 构造稀疏维表变化、有效零值、负数、恰好半刻度、超出 ±1 的物理变换、首行无效、跨空行、未满两行尾段和 128 维全有效输入。随机生成至少 1,000 个合法窗口，针对边界值额外测试数值量化。每个非空段独立可解析，首行带表头。
- [ ] 验证 `merge(parse(encode(all_chunks)))` 与原始有效元素集合完全一致。按 `(原行号,维度)` 查重、查漏。数值绝对误差 ≤ 0.0005001，实数时间误差 ≤ 0.5 微秒加浮点容差。整窗无监督返回 DROP_SAMPLE 和原因。缺状态仍有 action 监督。
- [ ] 对越界维、重叠或降序区间、行号越界、时间倒序、列数不符、空值、非数字、超长输入、恶意协议字符串、尾随说明和缺结束符分别测试。返回固定错误码，限制输入字节、元素数和整数位数。解析器不可根据真值填数修复。
- [ ] 离线枚举全部非空段。训练在每个被调度的窗口中只选一段，按 epoch 轮换。单测跨不同 worker、重启和 DP 读取时同一窗口键有一致段号。不同源和 eef/joint 同名 episode 不碰撞。

### P3.2 对话与图像

- [ ] 从同一 M 加载本地原生 tokenizer、processor，调用 `Qwen4ChatEncoder.render_tokens_and_labels`。先渲染未展开训练序列，再同步展开图像标签。用户命令中放入字面量 `<|im_end|>`、`<think>` 和含换行文字，验证不产生额外控制 ID。
- [ ] 比对 `processor.apply_chat_template(..., tokenize=True, return_dict=True)` 完整 ID，验证图片数、grid、视觉占位总数、三轴位置与视觉输出数一致。测试一、二、三视角拼图和宽高不同的画布。保存图像 resize 与归一化摘要，禁止对同一像素重复归一化。
- [ ] 未移位的非忽略区必须恰好是动作正文 ID 加 248046。独立渲染推理 prompt，确认其末尾接上第一个动作 token 就与训练序列前缀一致。移位后首个动作由最后一个 prompt 位置预测，最后的结束符由最后一个正文位置预测。图像、State、用户文本、思考预填、角色和尾随换行全部无直接损失。
- [ ] CPU 构造偏置 logits，使一次正确移位的 CE 接近零。故意取消移位、执行双移位、漏扩视觉 mask、把 state 也设为监督，负例必须失败。只改变被掩码的 **label** 不应改变 loss。仅改变输入 state 或像素时，若模型 logits 完全不变要查视觉/状态输入是否断开。

### P3.3 冻结输入预算

先复现附录 A 的数字文本与预留图像结果，再用真实 processor 统计。正式扫描建议每源先取 16 窗，再扩到至少 128 窗或可用全集，分层覆盖首窗、非首窗、尾窗、不同频率、有效维和相机布局。记录实际样本数与取样策略。

| 项目 | 输出与验收 |
|---|---|
| 长度拆分 | 每源及按 ratio 加权的 prompt、图像、state、动作结构、数值、总长 p50/p90/p95/p99/max。分开报告整窗与 K=1/2/4 |
| 默认候选 | `K=2`、视觉约 256、`Smax=2048`、回答预留 896（含结束符）、MBS=1。检查 `prompt_len + 896 <= 2048` 与 `answer_len <= 896`，记录实际 grid |
| 溢出 | 报告每源计数、比例及最长 key。首版资格集 0 静默截断、0 静默丢弃。任何超限触发新预设扫描，保留原始失败报告 |
| 抗泄露 | 固定用户请求、首帧和 state，替换未来数值、时间和标签长度，输入 ID、分辨率、请求行范围逐项相同。调整预算只能依据事先锁定的域或输入策略 |
| 质量 | 每源缺 state 率、有效维、空段率、时钟偏差、量化/逆变换误差、截边饱和率。对控制维单报，保留所有监督维 |

**产物**为 `text_roundtrip.json`、`prompt_goldens.json`、`vision_parity.json`、`length_by_source.csv` 和锁定后的 `protocol.json`。资格集通过之后再决定多卡使用的物理长度档。

## 6. P4　复现源调度和可恢复迭代器

### P4.1 先做无 GPU 的调度测试

- [ ] 实现 `source_at(global_id)`，首周期与 P0 的参考程序逐项相同。在第 0、1、99,999、100,000、100,001 和随机大偏移处验证直接 seek、从头迭代与恢复三条路径。第二周期计数相同，次序单独比对旧实现。固定 NumPy 版本，避免改用 `default_rng` 引起变化。
- [ ] 复用 `_episode_candidates` 的排序与 block 分派，保留 episode 内部顺序。模拟 DP=1、8、32 和 192、每源一逻辑流，检查同一 epoch 的 block 并集恰为全集，无交叠、无空流。小型合成集主动构造 block 数不足的报错用例。
- [ ] `coverage` 模式单独调度 0 到 57，所有 rank 在同槽取同源，各取自己的窗口。`weighted` 从周期 0 的第 0 槽单独启动，不沿用 coverage 的游标。`fixed` 固定一组样本用于过拟合和恢复，不改变加权逻辑。
- [ ] 新 builder 通过 `parallel_dims.dp_coord` 或等价显式参数注入正确 rank/size。禁止按专家副本分片，禁止把全局 global_id 再乘 DP。核对每个 rank 输出的前 16 个源相同、各自样本来自不同物理 block。跨 epoch 的合法重复按 epoch 区分。
- [ ] 先做同步参考迭代器，再接 `shared_prefetch` 与 `SimpleBatcher(1)`。构造单进程、2/2、16/8 三组物理 worker/全局预取量，在无超时、固定种子下前 300 槽的 key、索引、段号和增强摘要一致。检查 collate 后的 loader 标记和各源消费位置未被覆盖。

### P4.2 提交与异常的状态机

```text
预取 candidate → 交付 delivered → 成功更新后顺序 commit → 已完成断点 durable
          ↓坏媒体                 ↓跳过更新或 rank 失败
      同源换候选                  整组终止，回到 durable
```

- [ ] `__next__` 只登记 `global_id, source, worker, epoch, pos, next_worker, resume_rng, key, chunk` 及旧 loader 要求的元信息。以 `(rank,global_id)` 防重，避免保存整批 GPU tensor。对框架内部 rerun 关闭重复 side effect，首版无法确定重放语义时直接失败。
- [ ] 更新成功后回调必须拿到本次确实参与 backward 的微批集合。检查个数等于实际 GA，ID 连续，再按交付顺序提交。若实现的 shared loader 要求立刻提交才能继续取数，先测试 3 个未提交微批能否连续交付，再决定是否在适配层分离已交付和耐久状态。严禁把预取队尾记为下一训练位置。
- [ ] `save_state()` 返回 schema、提交计数、源调度身份、源指纹、逻辑拓扑、每流 epoch/position、worker 轮转/RNG、文本和时轴协议、跳过水位。`restore_state(state)` 先核验摘要和拓扑，再恢复逻辑流，最后才可 `iter` 和创建 worker。按 DP rank 分别保存。
- [ ] 用假数据注入一次媒体错误、连续错误、慢解码、空 action、坏 schema、切窗越界和 rank 异常。应跳过的候选保持同源同槽，错误次数与实际候选推进量可核对。非媒体错误直接终止。训练前检查 `worker_timeout` 与 collective timeout 的相对顺序，防止一张卡等待解码时其他卡先挂死。
- [ ] 回归对照禁用墙钟替换。压力测试再用 T 的 120 秒微批超时、300 秒解码上限、450 秒 worker 等待及同源补位。验证 `microbatch_timeout_max_skips=0` 的原始语义并测出实际超时率。保留每次替换的源、slot、候选和原因。执行态不支持该超时策略时启动即报错。

**验收**为 `schedule_digest.json`、`dp_shards.json`、`loader_equivalence.json` 与故障注入报告。用假迭代器保存后重启，未来 100 个槽逐项一致。预取深度大于 GA 时仍能恢复到真正消费边界。

## 7. P5　打通正式 Qwen4 的 Megatron 路径

### P5.1 配置注册和小模型

- [ ] 在固定版本上确认 [Qwen4MoeBridge](https://github.com/yifeis7/Megatron-LM/blob/5c5da125f91bad5503894347972bfd876f38e60d/megatron/bridge/models/qwen/qwen4_moe/qwen4_moe_bridge.py) 已注册，`AutoBridge.from_hf_pretrained(M, text_only=False)` 解析到图文模型配置。核对 `qwen4_moe`、视觉参数、词表、40 层、层类型、256 专家/top-8、PLE 和 HC。打印实际 builder 类型。模型注册失败时显式导入注册模块并核查包路径，禁止改写原始 config 的模型类型。
- [ ] 基于 [proxy.py](https://github.com/yifeis7/Megatron-LM/blob/5c5da125f91bad5503894347972bfd876f38e60d/megatron/bridge/models/qwen/qwen4_moe/validation/proxy.py) 生成代理 checkpoint。代理配置有较小词表、专属特殊 ID、16 个专家、较小 QSA 预算。不得直接把正式 token ID 塞进代理模型。用其自身词表和合法合成图像位置走 256 token 以上的计算，记录稀疏选块实际命中数。
- [ ] 单独测试文本和图文模式、EP1 与 EP4、一次优化更新、保存再恢复。只在低成本代理上故意制造 PLE 表分片错误、图像占位不符和标签越界，确认测试确实能检出。

### P5.2 权重导入与回读

在已分配的独立环境里使用下面的候选命令。`MLM` 指固定上游 checkout，`M` 是 P0 的本地模型，`OUT` 必须为新的作业目录。先按 [参数定义](https://github.com/yifeis7/Megatron-LM/blob/5c5da125f91bad5503894347972bfd876f38e60d/examples/bridge/conversion/arguments.py#L197-L224) 核对固定提交的 help。只读本地快照时用清单记录 revision，不将 PR 的远端 revision 强加到本地路径。远端导入才需要显式 `--hf-revision`。图文导入绝不能传 `--text-only`。

```bash
cd "$MLM"
python examples/bridge/conversion/run_conversion.py import --help
torchrun --standalone --nproc-per-node=8 examples/bridge/conversion/run_conversion.py import \
  --device gpu --hf-model "$M" --megatron-path "$OUT/import_vl_tp2_ep4" \
  --tp 2 --pp 1 --ep 4 --etp 1
```

- [ ] 预估 CPU 内存、磁盘和每卡转换峰值。每阶段记录读取分片、内存和耗时。目标目录不存在时才开始。遇到 OOM 先查是否把 PLE 表完整复制到每 rank，再换转换拓扑或内存更大的独立作业。禁止删除 PLE 以绕过问题。
- [ ] 从转换产物读回并导出到全新目录，在 HF 命名空间逐 tensor 比对名称、shape、dtype 和分块内容。键集合精确等于原 index 去除列明的 31 个 MTP 条目，目标 1,435/1,435 内容一致。检查 ViT 投影、Q/K/V 分合、GDN、路由器、共享专家、每个专家编号、128 个 PLE 表分片及 untied LM head。
- [ ] 单测 TP2/EP4 → TP1/EP8 的模型重载。以若干固定 token 序列比较 PLE 查询结果并逐表检查行所有权、起止范围、重复与缺失。参考 [EP 表实现](https://github.com/yifeis7/Megatron-LM/blob/5c5da125f91bad5503894347972bfd876f38e60d/megatron/bridge/models/qwen/qwen4_exp/modeling/ep_ngram_embedding.py#L76-L94)。检查点布局若不兼容，先生成目标布局的独立转换制品，不能忽略 missing keys。
- [ ] 检查模型从导入目录启动时训练 step=0、优化器新建。断点恢复时禁用权重初始化，防止重新导入覆盖已训参数。HF 导出物若包含未训练的原始 MTP 占位，必须标明来源且评估禁用该路径。

### P5.3 数值门槛

HF 与 Bridge 共用固定 tokens、pixel_values、grid、标签、dtype、关闭 dropout 和同一权重，避免把模板差异混进模型误差。按输入族分别计算 `||logits_m - logits_hf||₂ / max(||logits_hf||₂, 1e-12)`，用 FP32 累加或更高精度，先排除无效补位。比较指定层输出、有效 token 全词表 logits、CE、top-k 专家交集、路由分数和选中层梯度。控制输出体积，按序列和词表块流式累加，不能只比较最后一个 token。

| 对照 | 要求 | 失败后处理 |
|---|---|---|
| 原始 HF 与回导 HF | 键与有效张量内容一致，同环境前向一致 | 先修映射、切分或 dtype，阻止正式训练 |
| 代理模型与短图文 | 覆盖 dense 与 sparse，视觉输入改变能影响回答 logits，梯度和更新有限 | 先定位首个分歧层及通信组，保留最小复现 |
| 固定 HF 路由重放 | 参照上游 FP32 相对 L2 ≤ 1%，单报文本、图文、机器人样本 | 失败优先查位置、PLE、视觉合并与计算实现。阻止标记为数值通过 |
| 原生路由 | 独立记录 FP32/BF16，相对 L2 目标各 ≤ 1%，不得用 replay 覆盖 | 超线时保留路由与层间放大曲线，正式结论为未通过。仅开展单列的工程验证 |
| 真实长序列 | 在足够资源上用超过选块预算的正式样本，记录 QSA 真实命中 | 未跑时写明“仅短序列”，不声称长上下文通过 |

若 FP32 正式对照不适合单机，另安排多机或分层流式比较。分层结果只证明所测层。上游已知原生差异较大，不能在看到结果后调宽阈值。产物为 `weight_map.json`、`reshard_report.json`、`parity/{hf,replay,native}.json` 与可复现输入摘要。

## 8. P6　接入原生训练循环

- [ ] 以 [公共工厂](https://github.com/yifeis7/Megatron-LM/blob/5c5da125f91bad5503894347972bfd876f38e60d/megatron/bridge/models/qwen/qwen4_moe/recipes/common.py) 的布局为参考，在本仓定义显式配方。覆盖 `text_only=False`、`sequence_length`、EP/ETP、全局 batch、真实 tokenizer、数据 provider、日志、验证、导入与保存路径。固定 `ple_freeze_ngram_embeddings=True`、`ple_embedding_sharding="ep"`、BF16 和 ETP1。启动前检查本版禁用项。
- [ ] 新建 `Action58DatasetConfig(CustomDatasetConfig)`，定义 `sequence_length`、`output_sequence_length`、`validate` 和外部 dataloader 约束。注册 `DATASET_PROVIDERS[Action58DatasetConfig]`，实现 `provider(sample_counts, dataset, *, native_context)`。每个参与进程按分布式调用约定进入初始化，读取端按 DP 坐标创建迭代器，禁止每个 EP 组只拿一条数据。
- [ ] 用 `megatron.training.api.pretrain(config, action_vl_forward_step, callbacks=...)`。自有 step 负责数据到设备、图像与标签传入、按 token 归约。返回 `output, partial(masked_next_token_loss, loss_mask)`。不得把通用纯文本 forward_step 原样用于真实图片。初始化检查模型的视觉权重实际参与前向。
- [ ] 先测试不填充、不同 rank 长度与不同 grid，核对 all-to-all、CE、backward、梯度范数和吞吐。固定长度路径按设计 5.1 另行验证。对合法输入补尾，比较有效位置 logits、被更新参数的梯度及路由状态，测试补位引发的负载偏差。禁止向该版本直接传非空 `padding_mask`。
- [ ] 用不同回答长度构造 DP=2、GA=1/3 小例子，与串行拼接全部有效位置计算的 CE 和参数梯度比对。FP32 简化基准建议相对误差 ≤ 1e-5。检查 `calculate_per_token_loss=True`、`average_in_collective=False`，排除二次除 DP/GA 或错误使用 `tokens.numel()`。MoE 辅助项关闭或单独测量且不得混报。
- [ ] 首版 `last_block` 模式在构造 DDP/optimizer 前按全局层号选择第 39 层及最终 norm，排除需固定的 indexer 等。检查 DDP 桶、优化器参数 ID、requires_grad 清单三者一致。禁止为冻结主干在整个模型外套 `no_grad`。确认最后一层接收到来自原生 LM head 的 CE 梯度。
- [ ] 建议先用同步 checkpoint 和最少训练回调。实现 `on_train_step_end` 只在更新成功时提交，`on_checkpoint_saved` 对齐耐久 iteration。模拟 `skip_iter`、OOM 与 SIGTERM 的故障分支，避免框架意外保存不完整数据状态。

**验收**为启动配置快照、模型和参数组清单、`batch_schema.json`、训练前向钩子计数、变长与补位对照、串行/并行损失与梯度对照。若实际冻结需要改 builder，补丁局限在构造入口并增加上游 API 漂移测试。

## 9. P7　从固定样本到单机容量测试

### P7.1 训练配置候选

下列 TOML 片段描述本仓拟建配置，字段由 `config.py` 映射到 Megatron。所有节点先打印并比对最终生效配置。数据位置与运行参数独立，切换 world size 不切换数据文件。

```toml
[data]
manifest_toml = "/share-mixed/project/eai_pwm/home/hcr/repos/cosmos-framework-pwm/examples/toml/sft_config/action128_pretrain_state_h1_58src_192gpu.toml"
expected_sources = 58
expected_ratio_sum = 100000
seed = 42
mode = "weighted"
camera_policy = "causal_first"
physical_workers = 2
prefetch_limit = 2
pin_memory = false
wall_clock_replacement = false

[sft]
format = "act128-v1"
numeric_scale = 1000
chunk_rows = 2
chunk_mode = "sample_chunk"
vision_token_budget = 256
reserved_answer_tokens = 896
max_sequence_length = 2048
reasoning_effort = "off"
packing = false

[model]
hf_path = "/share-mixed/project/eai_pwm/models/Qwen4-35B-A3B"
text_only = false
trainable = "last_block"
freeze_ngram_embeddings = true
ple_embedding_sharding = "ep"
mtp = false

[parallel]
tp = 1
pp = 1
cp = 1
ep = 8
etp = 1

[train]
precision = "bf16"
micro_batch_size = 1
global_batch_size = 24
train_iters = 100
lr = 1e-5
min_lr = 1e-6
warmup_iters = 10
clip_grad = 1.0
save_interval = 20
async_save = false
strict_dataloader_state_load = true
```

从实际 process groups 反推 `GA=GBS/(DP*MBS)`，非整数直接退出。coverage 用 GBS=8、GA=1、58 次更新，覆盖模式单独设置首步非零学习率，部分解冻、数据源和模型版本保持一致。对于基础梯度测试与固定样本短跑，使用独立的 warmup 和训练步数，确认至少一次实际学习率大于零。

### P7.2 小步实验顺序

| 作业 | 输入与步骤 | 必查证据 |
|---|---|---|
| `proxy_ep4` | 小模型、合法代理 ID、合成图片，至少 5 次更新与一次恢复 | 稀疏分支命中，PLE 路由、优化器、保存加载路径有效 |
| `vl_forward` | 正式权重，低维 DROID、缺状态 joint、Ego 各一个条件段，先 eval | 真实 ViT 调用、图文 token 数正确、logits/CE 有限。反事实替换图与 state 分别测试 |
| `vl_backward` | 同一低维真实段先跑 GA=1，测首个非零学习率更新 | 有效标签计数和串行 CE 一致，最后层参数改变，冻结参数不变 |
| `capacity8` | 8 卡上按实际长度从短到长，覆盖 512 左右、1,024、约 1,500 和 2,048 档，包含真实 Ego 问答 | 初始化、视觉前向、decoder、CE、反向、首步 optimizer、保存时的逐卡峰值及余量 |
| `overfit8` | 固定 1–8 个真实段，冻结输入增强和采样，约 50–200 次更新 | 前后同一组样本 CE、数字 token 准确率、自由生成、有效值误差。不能只改善分隔符 |
| `long_qsa` | 有资源时另开正式长样本作业，先前向再反向 | 实际出现稀疏选块且结果有限。失败单报，短段实验继续保留原边界 |

**容量处理顺序**

1. 先确定峰值来自导入、常驻参数、激活、词表 logits、optimizer 初始化还是保存。每一阶段同步后采集各 rank 的 allocated/reserved 与设备实际占用，记录最差 rank。预热至少 5 步，另记录首步与稳定期，检查 20 步后有无持续增长。
2. 小步正式测试默认只训练最后一个 block 及最终 norm。检查冻结参数不分配 optimizer 状态，确认 PLE 表实际按 EP 分片。若主要是 CE 激活，先验证上游兼容的融合或分块词表 CE，对照小批数值和梯度。
3. 若长度受限，按 P3 重新扫描统一预设，切换 K=1 或减少视觉预算。若常驻量已不足，改用更大 EP 和空闲资源。禁止偷偷切换纯文本、绕开 Ego 或压掉状态。改变预设后重新生成版本和运行 ID。
4. 需要扩大训练范围时，依次试最后 4 层、全部允许训练的语言层、再评估视觉层，每档重复容量与梯度测试。独立对比 EP8/16/32、专家 DP 及优化器分片。确有优化器瓶颈再验证 `optimizer_cpu_offload`、`optimizer_offload_fraction`、`use_precision_aware_optimizer` 的固定版兼容性、CPU RAM 与传输代价。不要预设传统 PP、视觉 CP 或 activation recompute 能用。
5. 建议正式加权作业前，在包含保存的最坏场景保留约 10% 可用显存余量。若未达到，只发布受限实验记录并给出新的资源配置。不能从共享节点某一时刻的剩余显存推断整机上限。

**通过线**为 loss 和梯度有限、至少两个不同的非零学习率更新中可训注意力及被路由专家集合获得非零梯度、参数实际发生变化、冻结参数抽样哈希不变。无需每步所有专家都收到 token。固定集建议最后 10 步回答 CE 均值较前 10 步至少降低 30%，并生成至少一条结构和维度均正确的完整真实回答。若只满足数值更新，标为“训练路径通过、拟合待查”。

## 10. P8　逐源证明与按比例短训

### P8.1 覆盖作业

- [ ] 从相同初始图文权重启动 `coverage8`，GA=1，按清单顺序固定 58 槽。每槽每 DP rank 一条实际问答，成功时合计 464 条。确保至少一次非零学习率更新覆盖各源。每个源打印一次汇总，输出每 rank 的 source、key、时钟偏差、state 维数、回答 token 数、grid、loss 和参数更新摘要。
- [ ] 单独验证 v1、no-clip、缺状态、控制掩码为空、尾窗和稀有源。前面某源失败时保留该源错误，在单独的诊断任务继续检查其他源。修复后从干净起点复跑覆盖集，不能用人为重复上一源补位。
- [ ] 构造 `58 × DP` 检查表。每格要求有媒体解码、有效回答、真实图文前向和反向证据。零标签、失效视角全空、重复同一分片或 token 全为格式标点都算失败。覆盖作业不计入加权训练曲线。

### P8.2 独立加权作业

- [ ] 从原始导入权重、全新 optimizer、`global_id=0` 启动 `weighted8`。按 `seed=42, MBS=1, GA=3, GBS=24` 跑 100 次成功更新。无跳步时有 300 个调度槽，2,400 条问答。对照所有 rank 的已提交源序列，期望 48 个源出现、Ego 115 槽，合计 920 条 Ego 问答。
- [ ] 每 20 次更新同步保存，100 次更新结束做最终保存。每次保存检查全部 DP 文件落盘、loader 位置、模型 iteration 和完成标记一致。若要容忍慢媒体，用另一个实验开启墙钟替换，保留原始复现基线。
- [ ] 分开记录 `scheduled → candidate → decoded → delivered → committed` 数量和转移原因。每条记录用不可逆样本摘要关联。统计每源的总行数、有效标量、实际问答、回答 token、监督比例、图片 token、跳过和超时。每个图至少给出分母，区分 candidate 与已消费样本。
- [ ] 以窗口大小分桶输出每步耗时、数据等待、媒体解码、CPU 编码、H2D、ViT、decoder、EP all-to-all、CE、反向、optimizer 和保存开销。记录每秒实际问答、有效 token 与物理 token，单报 padding 比例。对比最慢 rank 与中位 rank。
- [ ] 检查每层专家负载、最繁忙专家/平均负载、空专家比例、丢 token 数、梯度范数、裁剪比例和非有限计数。真实训练按源混合有波动，不要求短跑总 loss 单调下降。阅读按源 CE 和固定诊断集结果，防止低维来源替代了难例。

**验收**为全源覆盖矩阵通过，300 槽源序列与预期完全相同，累计更新与消费量正确，100 次更新连续完成，所有已提交批次均有回答标签，无隐藏掉源、数值异常或未解释的重试。正式样本比例验证按完整 100,000 槽的 CPU 调度测试执行，无需先训练 100,000 步。

## 11. P9　恢复、自由生成与失败演练

### P9.1 严格恢复

1. 从相同配置启动 A 和 B，两个作业的计划总步数、warmup、衰减、GA、seed、数据清单和拓扑一致。A 连跑 30 步。B 在第 20 步确认完整落盘后退出，再从 20 恢复到 30。不能通过把 B 的计划总步数改成 20 来触发暂停，否则 LR 曲线可能已改变。
2. GA=3 时，第 20 步应提交 60 个槽，下一槽为 60。校验全部 rank 有状态文件，旧 worker 已关闭。B 恢复时先校验版本与拓扑，读取每源 committed worker 的 epoch/position、RNG、下一个源 ID，再允许开启数据线程。
3. 对比 21–30 步共 30 个槽的每个 DP rank。`source, key, epoch, position, chunk, input_ids_hash, labels_hash, mask_hash, grid, pixels_hash` 必须逐项相同。lr、iteration、监督分母、优化器 step 必须相同。先在确定性设置下尝试逐位复现，非确定性内核以两条同配置未中断基线估计噪声。
4. 建议同一机器同配置下对每步回答 loss 用 `atol=1e-5, rtol=1e-3`，对抽样参数与 optimizer 主权重更新量分别比较相对 L2 和最大绝对误差。比较更新量时防止大权重范数遮住零更新。若误差超线，先复查输入和 RNG，再定位首个分歧层。不得用均值掩盖单个错误槽。
5. 故意制造预取未消费、GA 中间退出、单 rank 状态缺失、模型已写完但数据缺失、旧版本协议、顺序变化、DP 改变、媒体异常等故障。应恢复到上一完整检查点或显式拒载。恢复不完整的模型加全新数据游标、跳过 optimizer 或重置 scheduler 均算失败。

### P9.2 自由生成评估

- [ ] 首选把一个已保存 iteration 导回独立 HF 环境。核对训练后被更新的权重、冻结表、词表、视觉处理、MTP 禁用和生成终止规则。保留原始 HF 基线。若只在 Megatron 解码，首版用无缓存前缀重算，各参与 rank 共同判断结束，已经生成终止符的 rank 保持占位计算直至通信组全部结束。
- [ ] 每个 case 从只有 user 的完整输入启动，`reasoning_effort="off"`、贪心、无真实答案前缀，遇 248046 停止，超出回答预算算失败。保存生成 token 数、终止原因和解析错误。teacher-forcing 的 CE 与数字准确率单列。
- [ ] 先跑拟合样本、三类代表源和每源至少一个可监督段。对未知答案不能用参考表头、有效维、时间戳或前段真实动作补全。给定行范围的条件生成只衡量该条件下的表现。后续整窗盲评要先定义空段和请求时域。
- [ ] 独立评估时使用 P1 的物理轨迹留出方案重新训练对应版本。若只跑了原 58src 复现训练，标注“训练集诊断”，即使挑选未消费的窗口也不宣称独立泛化。

| 指标 | 计算口径 |
|---|---|
| 格式可解析率 | 结构完全合法且有正确终止的回答数 / 全部请求数，超长和空输出计失败 |
| 结构精确率 | 完整行号及每行维度集合都与参考一致的请求占比，另报整段数值完全匹配率 |
| 维度召回与精确率 | 在 `(行号,维度)` 上算交集 / 参考数与交集 / 生成数，错维和漏维必须分别报告 |
| 时间偏差 | 匹配行时戳的绝对误差分位数，另报丢行、逆序和超出目标区间 |
| 数值误差 | 仅在共同有效元素上算归一化 MAE/RMSE，另报误差所覆盖的参考标量比例，防止少输出获得更低 MAE |
| 物理误差 | 逐域按原变换反解，按单位或位置/旋转/手指等语义分组，单报裁剪与量化基线，不跨单位求均值 |
| 推理成本 | 首 token 时间、每段生成 token、完整段时延 p50/p95、K 和实际动作频率，不能用短回答宣称满足实时控制 |

训练集过拟合至少要出现一条可用的完整动作文本。其余任务指标在首版建立基线，按源和汇总分别展示，保留失败样本的匿名键。出现大量结构正确但数值恒零时，检查掩码、归一化、输入可达性和数字 token 的损失占比，按真实生成结果决定后续策略。

## 12. P10　复跑入口、故障定位和扩展

### 12.1 实现后提供的复跑命令

以下 CLI 是**待实现的接口约定**。在新仓库根目录运行，`T`、`M` 取 P0 的路径，`OUT` 指本次作业目录，`INIT` 指 P5 通过回读验证的初始 Megatron checkpoint。单机示例只在分配到的资源中运行。参数、退出码、输出路径和最终配置都要能从日志重建。

```bash
python tools/inspect_58src.py --toml "$T" --check-all-roots --out "$OUT/preflight"
python tools/check_windows.py --toml "$T" --all-sources --media-policy causal_first \
  --compare-legacy --out "$OUT/windows"
python tools/profile_text.py --toml "$T" --hf "$M" --windows-per-source 128 \
  --chunk-rows 1 2 4 --include-whole --real-images --out "$OUT/profile"
python -m pytest tests/unit tests/contract

torchrun --standalone --nproc-per-node=8 -m qwen4_train.train \
  --config configs/run/debug8.toml --init "$INIT" --out "$OUT/debug8"
torchrun --standalone --nproc-per-node=8 -m qwen4_train.train \
  --config configs/run/coverage8.toml --init "$INIT" --out "$OUT/coverage8"
torchrun --standalone --nproc-per-node=8 -m qwen4_train.train \
  --config configs/run/weighted8.toml --init "$INIT" --out "$OUT/weighted8"

torchrun --standalone --nproc-per-node=8 -m qwen4_train.train \
  --config configs/run/weighted8.toml --init "$INIT" --stop-after-save 20 --out "$OUT/restart8"
torchrun --standalone --nproc-per-node=8 -m qwen4_train.train \
  --config configs/run/weighted8.toml --resume "$OUT/restart8" --stop-after-step 30 --out "$OUT/restart8"
python tools/compare_runs.py --baseline "$OUT/weighted8" --resumed "$OUT/restart8" \
  --from-step 21 --to-step 30 --out "$OUT/resume_check"
python tools/eval_action_text.py --hf "$OUT/exported_hf" --cases "$OUT/eval_cases.jsonl" \
  --generation greedy --out "$OUT/free_generation"
```

`debug8`、`coverage8` 和 `weighted8` 的模型设置共用 `model/qwen4_35b_a3b_vl.toml`。`--init` 与 `--resume` 互斥。`--stop-after-save` 和 `--stop-after-step` 只控制退出时点，不能改变原训练 horizon。`--compare-legacy` 可读取预先在旧环境生成的对照摘要。生成评估依赖先把训练后选定 iteration 导出为 `exported_hf`，另存 `eval_cases.jsonl` 与清单摘要。

### 12.2 故障优先排查表

| 现象 | 先检查 | 处置或停止条件 |
|---|---|---|
| 外层文件存在但组装失败 | 25–43 内层 root、绝对软链、缓存中的原始路径、每节点挂载一致性 | 修复读取环境，重跑全节点预检，不修改原始数据 |
| 训练启动要求 Qwen3-VL 或 VAE | `get_item` 旧硬编码、工厂顶层 import、旧 collator | 在数据模块拆出原始读取接口，新增无旧模型依赖的导入测试 |
| 某些源无 state 或被大量跳过 | 全局覆盖、当前时刻掩码、v1 兼容、control-only 开关 | 缺状态显示 none，按真正有效动作判断是否跳过 |
| 首帧明显位于未来 | 最近邻、帧时间基、seek 返回位置、重复应用 Ego time_scale | 输出每视角映射与实际 PTS，无法核实则隔离，禁止未来替代 |
| 视觉槽数不符 | return_dict、merge_size、重复展开、截断、输入图片顺序 | 回到单图固定样本逐 ID 对账，禁用自动截断 |
| 低 loss 但无有效生成 | state 是否误监督、两次 shift、数字丢失、只学表头、错误停止符 | 对照手算标签与自由生成，检查数字与格式分项 CE |
| EP rank 卡住 | 数据等待、空流、各 rank 前向次数和长度、提前 EOS、错误跳过 | 先固定批复现，收集 rank 时间线与通信序号，整组失败退出 |
| PLE 或权重读回错误 | HF revision、TP→EP 表重排、专家编号、分片数量或键前缀 | 按原始张量分块重建，完整回读前不放行正式训练 |
| OOM | 区分导入、首步 optimizer、CE、保存与预取 CPU 内存 | 依 P7 的顺序降开销，保存失败容量点和下一档资源需求 |
| 重启后源相同但轨迹不同 | 候选游标、轮转、预取未提交、epoch、路径别名、超时重试 | 比较首个不同字段，关闭墙钟替换，以最后完整断点重试 |
| HF 重放通过但原生差异大 | 首个路由分歧、top-k 边界、精度、选块路径 | 保存分层诊断，仅报告已验证的工程范围，禁止宣称数值等价 |

### 12.3 可选的多机与 192 卡扩展

1. P8、P9 有稳定基线后，先做 2 节点 16 卡，EP8 与 EP16 对照，观察跨机带宽、专家通信与数据并行归约。保持单机同样的每卡 MBS，性能对照时固定单步 token 分布，并明确全局 batch 的变化。
2. 4 节点 32 卡与上游规模对照，试 TP1/PP1/CP1/EP32/ETP1 和 EP8。单列当前部分解冻、扩大解冻和优化器卸载三组实验。通过长样本、保存、恢复和通信压力测试再扩。
3. 24 节点 192 卡只作为容量候选。确认每源每个 DP 流均有数据、EP 分组符合实际节点拓扑、共享盘能承受解码与同步保存峰值。EP32 时专家 DP6，EP8 时专家 DP24，普通数据 DP 均为 192。使用 GA3 时每步 576 条问答，需重新验证学习率与有效回答 token 预算。
4. 新拓扑另开运行记录。模型权重重新分片要独立校验，训练数据游标跨拓扑迁移单独设计，不能把改变 world size 后的新起点写成严格续训。若数据等待、长序列 OOM 或原生路由仍未解决，明确当前最大已验证规模。

### 12.4 最终复盘模板

每项保留 `PASS / FAIL / NOT_RUN`、实验 ID、配置摘要、提交、节点资源、复跑命令、证据路径、偏差与结论。禁止把未运行的实验标绿。

| 证据包 | 必备内容 |
|---|---|
| `00_versions` | 镜像和包版本、旧仓抽取、固定 Megatron 补丁、HF 键与完整校验、输入 TOML 指纹 |
| `01_data` | 58 源检查表、路径与物理时钟、归一化与掩码对照、缺失率、覆盖与坏样本明细 |
| `02_text` | 协议版本、往返误差、原生前缀和损失掩码测试、真实长度分布及溢出策略 |
| `03_model` | 权重回读、原生与重放差异、短长计算路径、训练层范围、峰值显存与参数更新 |
| `04_runs` | 固定样本拟合、58 槽覆盖、100 步加权对照、有效吞吐、专家负载与错误记录 |
| `05_recovery` | 20→30 步断点重放逐批对照、错误注入、未完成检查点拒载证据 |
| `06_generation` | 训练集诊断或独立留出标识、自由生成解析率、覆盖和误差、失败集及成本 |
| `summary.md` | 已验证的最小可复现配置、未通过项、可使用的 checkpoint、扩大训练前的具体缺口 |

第一轮实现优先完成 P0 的可复现基线、P1–P3 的真实输入和 P5 的正式权重读回。这三项决定数据能否安全进入 Qwen4、序列预算是否成立、模型是否具备继续投入训练资源的条件。
