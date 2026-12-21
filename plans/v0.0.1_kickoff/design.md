# Qwen4-35B-A3B × Megatron × 58src 训练设计

版本 v0.0.1 · 2026-12-21 · 设计评审稿 · [实施与验收计划](./plan.md)

## 1. 要验证的能力

给定窗口开始时的多视角首帧、任务指令和文本形式的 State128，让 **Qwen4-35B-A3B 的原生语言模型头自回归生成 Action128 文本**。训练使用带图像的监督微调（SFT），只在动作回答及其结束符上计算语言建模损失。模型读到的 state 和写出的 action 都是普通字符，经原版 Qwen4 tokenizer 编码。无新增动作头、状态编码器、动作专用词表或连续回归损失。

| 已确定的边界 | 本版落实方式 |
|---|---|
| 模型使用正式 Qwen4 MoE 35B-A3B | 从完整图文权重初始化，保留视觉塔、视觉合并、混合解码器、MoE 和已有 LM head |
| 训练使用 Megatron | 使用 Megatron-LM 仓内 Bridge、Megatron Core 和原生训练循环。ms-swift 与 Relax 仅供阅读，不进入依赖、转换、启动或运行路径 |
| 数据以指定 192 GPU TOML 为准 | 固定 58 个 catalog、顺序、权重、训练集筛选、2 秒窗、单帧状态和发布方变换。小规模试跑也读同一份清单 |
| 首版目标是训练测试 | 要看到真实图文前反向、Qwen 参数更新、可解析的动作输出、按源计账和同拓扑续训。机器人闭环效果、部署实时性与 192 卡吞吐均需另测 |

**本设计提出的可调默认值**为三位小数精度的定点文本、每个问答请求连续 2 个原生动作行、单图约 256 个视觉 token、初始序列上限 2,048、每卡每微批 1 个问答。每个样本仍从完整 2 秒窗构造，先验证全部分段能无遗漏地还原目标，再抽段做训练测试。一次回答整窗是独立长序列实验。分段训练只学习给定时间范围的回答，不等价于一次自回归生成 2 秒，也不会自动学习段间依赖。

### 当前证据与首要风险

- 本次只读核对了 58/58 份单行 catalog、根目录与发布元数据，并为每个源取了一个真实训练窗口的数值列做文本长度探针。整窗动作文本有 **35/58 超过 4,096 token，6/58 超过 16,384**。这 6 个恰为配方中的 Ego 源，合计占 40% 调度权重。直接截断会系统性地丢失长动作。
- 19 个源的内部根路径依赖当前环境缺少的 `/share/mixed`，占权重 29.85%。只读探针在内存中换用对应前缀后可读。正式作业必须逐节点检查别名、媒体链接和解码。
- 已核对本地模型配置、下载版本记录、权重索引和 33 片 safetensors 的头部。Megatron 正式模型适配依赖一个未合并的草稿 PR，原生路由数值一致性仍有缺口。**尚未运行视频解码、权重转换、GPU 训练或断点恢复**。下文的训练参数和验收线是实施建议。
- 成功标准分开记录。数据可读、模型计算正确、训练链路可用、生成结果有效、可扩至生产规模分别出具证据。任何一项都不能代替其余结论。

## 2. 系统边界与模型支持

```text
指定 TOML → 58 个 catalog → 全局域注册表 + 分域 action/state 变换
          → 源调度 → DP 分片 → episode / 2 s 窗口 → 原始数值、相机和命令
          → 首帧拼图与增强 + State128 文本 + 行范围请求  ─┐
          → 有监督的 Action128 行 → 稀疏数值文本 ──────┤
                                                      ↓
Qwen4 Python 对话编码 + 图像处理 → 展开视觉占位、同步扩展标签 → 只移位一次
                                                      ↓
Megatron external iterator → 自定义 VL forward_step → 原生 LM head + masked CE
          ↓                                            ↓
每个 DP rank 的已提交游标                  优化器、调度器、RNG、torch_dist 权重
          └──────────────── 同一 iteration 完成后才可恢复 ────────────────┘
```

### 2.1 上游版本决策

| 层 | 选型与依据 | 工程含义 |
|---|---|---|
| HF 源 | [Qwen 官方模型](https://huggingface.co/Qwen/Qwen4-35B-A3B)，本地 `Qwen4MoeForConditionalGeneration` / `qwen4_moe` | 选择图文 Bridge，`text_only=False`，保留 ViT。不可用普通 Qwen3 MoE 或仅文本配置替代 |
| 主线基线 | [Megatron-LM 快照 feb504ba](https://github.com/NVIDIA/Megatron-LM/tree/feb504ba3024c8c9b3f937d3c7c371832b686756/megatron/bridge/models/qwen) 有 `qwen4_exp` | 该快照里的实验架构提供了可复用实现，正式 checkpoint 还需要配置注册、映射和验证 |
| 首选候选 | [NVIDIA/Megatron-LM #10790](https://github.com/NVIDIA/Megatron-LM/pull/10790) 的 [固定源码](https://github.com/yifeis7/Megatron-LM/tree/5c5da125f91bad5503894347972bfd876f38e60d/megatron/bridge/models/qwen/qwen4_moe)，核查时为 open / draft | 将整套相容的 Core、Bridge 和训练代码锁到同一 SHA，保存补丁及基线。合入新版前重跑门禁。避免另外安装同名的独立 Bridge 覆盖导入 |
| 本仓职责 | [正式 Bridge 注册](https://github.com/yifeis7/Megatron-LM/blob/5c5da125f91bad5503894347972bfd876f38e60d/megatron/bridge/models/qwen/qwen4_moe/qwen4_moe_bridge.py)、[公共配方](https://github.com/yifeis7/Megatron-LM/blob/5c5da125f91bad5503894347972bfd876f38e60d/megatron/bridge/models/qwen/qwen4_moe/recipes/common.py)、[VL 前向](https://github.com/yifeis7/Megatron-LM/blob/5c5da125f91bad5503894347972bfd876f38e60d/megatron/bridge/models/qwen/qwen4_exp/modeling/vl_model.py#L98-L170) | 复用图文权重映射和计算模型。自有配方接外部迭代器、对话编码、前向、检查点与评估。无需从零实现 Qwen4 |
| 实现参考 | [ms-swift 的 Qwen4 Megatron 示例](https://github.com/modelscope/ms-swift/blob/main/examples/v4/models/qwen4_moe/megatron_sft.sh) 和 [Relax #1007](https://github.com/redai-studio/Relax/pull/1007) | 仅比对参数、模板和数值测试思路。导入测试、训练任务在未安装二者的环境中通过 |

**固定版本的限制。** [配置校验](https://github.com/yifeis7/Megatron-LM/blob/5c5da125f91bad5503894347972bfd876f38e60d/megatron/bridge/models/qwen/qwen4_exp/qwen4_exp_config.py#L98-L153) 要求 PP=1，视觉语言模式 CP=1，EP 分片的 PLE 表冻结且 ETP=1。关闭 VPP、激活重计算、FP8、CUDA Graph 和 MTP。解码器要求保留原始 token ID，拒绝非空 `padding_mask` 与缓存推理，见 [model.py](https://github.com/yifeis7/Megatron-LM/blob/5c5da125f91bad5503894347972bfd876f38e60d/megatron/bridge/models/qwen/qwen4_exp/modeling/model.py#L189-L236)。[GB300 的文本配方](https://github.com/yifeis7/Megatron-LM/blob/5c5da125f91bad5503894347972bfd876f38e60d/megatron/bridge/models/qwen/qwen4_moe/recipes/gb300/qwen4_35b_a3b.py#L215-L267) 使用纯文本并构造 padding mask，不能直接用来训练本任务。公共工厂是私有接口，借用其字段时要显式覆盖 revision、EP、数据、真实 tokenizer、checkpoint、验证与步数，避免继承 mock 数据和关闭保存的默认设置。

**上游验证的边界。** PR 描述报告了 32 张 H100、长度 1,024、20 步和合成图像，80 GB 卡在该实验的 4,096 长度下 OOM。图文权重导入再导出报告 1,435/1,435 张量一致。在 4,096 token 比对中，重放 HF 路由的 FP32 logits 相对 L2 为 0.139%，原生路由 FP32 为 10.83%，BF16 为 16.6%，后两者超过上游 1% 目标。PR 描述与固定提交上的示例可能有变动。应复现实验并保存路由差异，原生未达标时只允许标记为链路测试，通过重放不得宣称原生等价。

### 2.2 本地模型清点

模型目录 `M=/share-mixed/project/eai_pwm/models/Qwen4-35B-A3B`。本机 `/share-mixed/projset/eai_pwm/models/Qwen4-35B-A3B` 解析到同一目录。下载记录对应 `849378c8db0d4537b7c6731738147378729d8920`，PR 工厂常量为 `c93e56b88723044caa5fb44d752795e41f7a0cc8`。采用本地版本作为候选，转换和 HF 对照都读同一快照。官方模型卡说明有 MTP 更新，两版未做全量张量比对。版本切换需重新生成清单与转换产物。

| 本地证据 | 核对值 | 影响 |
|---|---|---|
| `M/config.json` 文本 | 40 层，隐藏宽度 2,048，30 层线性注意力与 10 层全注意力配置，4 路残差流，词表 248,320 | 保留 Gated DeltaNet、QSA、门控残差和 PLE 的原生实现。短序列通过后还要独测稀疏选块路径 |
| MoE 与 PLE | 256 路由专家，每 token 选 8 个，另有共享专家。`ple_layer_ids=[2]`，ngram 表 128 片 | EP 组承担路由和表查询。`A3B` 描述激活规模，显存预算仍须包括本地持有的所有专家与表 |
| 视觉 | 27 层，patch 16，空间合并 2，时间 patch 2，输出宽度 2,048，三轴 MRoPE | 输入一张 RGB 拼图，使用原生图像处理器和位置计算。无需 Wan VAE |
| `M/model.safetensors.index.json` 与各片 header | 共 1,466 个条目，数据区 113,646,523,896 B。语言主体 973、视觉 333、PLE 表 128、LM head 1、MTP 31 | 首版白名单仅跳过 31 个 MTP 条目，余 1,435 个都要解释去向。头部核验无法保证权重内容完全无损 |
| PLE 表 | 40,960,917,504 B，约 38.15 GiB，均分 EP8 仅表约 4.77 GiB/卡 | 冻结、EP 分片并单独校验。转换中间内存可能远高于训练常驻量 |

记录 SHA-256 便于定位变更。实现期还要对 tokenizer 与 processor 的 Python 文件、预处理配置、模型分片及本地补丁建立制品清单。

```text
config.json                   14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba
model.safetensors.index.json  0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947
tiktoken.model                0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315
```

## 3. 58src 数据契约

### 3.1 唯一输入和可复现性

下文用 `C` 表示 `/share-mixed/project/eai_pwm/home/hcr/repos/cosmos-framework-pwm`，用 `G` 表示 `C/cosmos_framework/data/generator`。旧仓库 HEAD 为 `d93c8991933d1277b5e051bebfdc3f69fcf125a4`，核查时工作树有本地改动，行号对应当时可见文件。正式抽取需固定实际用到的源码及 diff，尤其是 `G/action/unified_action128.py`。所有相对行号均可用 `nl -ba` 定位。

```text
T = /share-mixed/project/eai_pwm/home/hcr/repos/cosmos-framework-pwm/examples/toml/sft_config/action128_pretrain_state_h1_58src_192gpu.toml
SHA256(T)             = 68c7c039e26e0a7f5e2a4a439d2b95d34bf41932b19c0695d6584677688a8440
SHA256(有序路径权重对) = 5f1c2e97378ada897857c29f632bb1f866f1814472e36c95fba223750a73690b
```

清单摘要计算使用 `hashlib.sha256(json.dumps([[d["path"],d["ratio"]] for d in ds], ensure_ascii=False, separators=(",",":")).encode()).hexdigest()`。`ds` 直接取 `tomllib` 读出的 `dataloader_train.datasets`，在解析环境变量和路径别名前计算。只读取所需数据字段，避免为了读取 TOML 而要求旧模型的 VAE、训练目录和 W&B 变量。源的稳定身份沿用 `dataset:position`，位置从 0 开始。附录是审计快照，运行时只读 T。

| 位置 | 源组 | 权重 | 调度占比 |
|---|---|---:|---:|
| 0–9 | InternData-A1 的 5 个子集，各有 eef、joint | 9,000 | 9.00% |
| 10–19 | AgiBotWorld-Beta 的 5 个子集，各有 eef、joint | 10,200 | 10.20% |
| 20–24 | OpenNeoData | 4,200 | 4.20% |
| 25–43 | RoboCasa365 至 libero | 29,850 | 29.85% |
| 44–51 | legacy 至 univtac | 6,750 | 6.75% |
| 52–57 | Ego 六源 | 40,000 | 40.00% |
| 0–57 | 合计 | 100,000 | 100.00% |

1. `T:67–102,104–392` 规定数据与权重。相邻的 8 卡配置中 EgoDex 和 Lightwheel 的 catalog 文件不同。本版始终使用 T 的 `egodex_media1024_g16.parquet` 与 `lightwheel_media1024_g16.parquet`。
2. 58 个 catalog 各一行，`type=action`，`adapter=unified_action128`。57 个 v2，位置 27 的 Cosmos3-DROID-eef 为 v1。全部 `data_role=training && training_eligible`，无额外 `split=train` 限制。窗口长度和步幅均 2 秒，尾窗 `pad_mask`。39 份原始 `use_state=false`，19 份为 true，**全局 `action_use_state=true` 覆盖全部源**。允许个别窗口没有可用状态。
3. 58 个外层 parquet 路径均存在。位置 25–43 的内部 `data.root` 使用 `/share/mixed/...`。内存替换为 `/share-mixed/...` 后，58 份 `manifest.json`、`meta/info.json`、`meta/{action,state}_normalization.json` 和 `meta/episodes` 路径可见。正式优先由作业容器提供与 `C/examples/_pretrain_state_paths.sh:5–38` 等价的只读挂载，检查 `project`、`projset` 和绝对软链。禁止在训练 worker 内修改共享挂载。保留原始身份与实际读路径，改变映射时重新校验指纹。
4. `T:12–65,394–422` 中的三塔、FSDP2 布局、Wan VAE、矩形流、固定 UND/GEN/ACTION 长度、92 样本上限、旧学习率和从 52 源扩展的断点不继承。74,368 是旧布局预算。旧模型将文本作为条件，同时监督视频与连续动作，见 `C/cosmos_framework/model/generator/omni_mot_model.py:1879–1927,2356–2379`。新任务的监督位于回答文本。

### 3.2 复用边界

| 旧仓库定位 | 保留的行为 | 本仓接法 |
|---|---|---|
| `G/catalog_processors.py:593–641,656–842` | 读 catalog、全局覆盖、跨全部根建立 spec、按源装配 | 固定旧代码版本，抽取数据侧最小模块及依赖，保留来源清单和许可证。新 builder 注入无旧 tokenizer 的 dataset 工厂 |
| `G/action/unified_action128.py:64–278,711–740` | 发布契约、稳定域名排序、全局 registry、变换和指纹 | 首次遍历 **全部 58 源** 再选调试子集，拒绝同域变换冲突。保留原始域名、归一化域、embodiment、旧投影编号供审计 |
| `G/action/episode_metadata_cache.py:23–43,72–94`、`C/docs/pretrain58src_episode_cache.md:1–54` | 合格 episode、索引、stride、缓存签名和原子发布 | 可复用 `ACTION128_EPISODE_CACHE_DIR=/share-mixed/project/eai_pwm/cache/action128_episode_metadata_v1`。缓存不含媒体正文、训练游标或模型状态 |
| `G/catalog.py:319–333,457–547`、`G/dataflow/loader.py:41–54,327–331,379–396` | episode 分片、周期调度、候选跳过 | 注入 Megatron 的真实 DP 坐标，禁止再套 DistributedSampler |
| `G/action/unified_action128.py:392–510,852–1046` | 数值读取、时间、掩码、State128、媒体、命令 | 提取 `read_window` 共用原始路径，跨过 `962–967` 对 Qwen3-VL 的硬依赖，并保留后面的状态逻辑。单换 collator 仍会触发旧 tokenizer |
| `G/first_frame_color_jitter.py:23–73`、`G/dataflow/batchers.py:34–52`、`G/dataflow/loader.py:171–190` | 首帧增强、简单批处理、交付元数据 | 首版保持兼容的首帧与 plan 结构至增强结束，`SimpleBatcher(1)` 加独立 collator。返回新对象，避免上游清空 list 影响下游 |
| `G/dataflow/collators.py:182–225,247–270`、`G/sequence_packing/static_layout.py:294–307` | 用作旧结果对照 | 跳过 VFMListCollator、VAE latent、三塔排布，交给 Qwen4 编码器 |

依赖方式建议在新仓内维护可追溯的最小数据实现，旧仓只作对照环境。先做源文件和依赖审计，直接可复用的纯模块按固定版本引入，混有模型引用的部分显式拆出。禁止训练时把用户当前可变的旧仓工作树加入 `PYTHONPATH`，也不在旧仓原地打补丁。数值和相机行为用双读测试约束，优先复用已有的多种媒体解码与时间轴逻辑。

### 3.3 从 episode 到窗口

设 `w` 为从零开始的窗口号，`t0=2w`，`end=min(t0+2, episode_duration)`。按旧窗口边界 `timestamp >= t0-1e-8` 且 `timestamp < end-1e-8` 选真实行，保留原始时间戳与相对时间。`n` 为真实行数，`Tpad=max(n,ceil(2*episode_fps-1e-8))`。尾部仅为内部对齐，**文本不输出 pad 行**。对时间戳非有限、非严格递增、跨 episode 或行号不连续的记录报错。

建议使用以下中间对象，worker 结束时只保留首帧，样本身份与元数据放在 CPU。

| 字段 | 形状或含义 | 不变量 |
|---|---|---|
| `key` | 清单摘要、source position、episode_index、window_index、epoch | 旧 `__key__` 可跨源冲突，不能单独作为主键 |
| `image, camera_valid, layout` | RGB uint8 `[3,H,W]`、首帧有效位、布局 | 原始拼图只取 `video[:,0]`，真实视角至少一个可用，记录缺相机 |
| `command, embodiment, domain, hz` | 可在任务开始时提供的命令与静态机器人规格 | 不携带未来帧、目标维掩码、成功标志、未来子任务、源路径或 episode ID |
| `state, state_mask, state_dt` | 可选 `[128]`、bool `[128]`、相对秒 | 最多一个观测，时间不晚于起点，维度集可与 action 不同 |
| `actions, dim_mask, control_mask` | float32 / bool `[Tpad,128]` | 原生行顺序，`control_mask ⊆ dim_mask` |
| `time_s, temporal, valid, loss_mask` | float64 `[Tpad]`、两个 bool 向量、bool `[Tpad,128]` | 仅 `loss_mask` 为真的元素进入动作文本 |
| `norm_id, spec_hash, loader_meta` | 全局归一化索引、契约指纹、候选与提交信息 | 保存到审计和恢复记录，不传给模型 |

**状态。** 按 `G/action/pretrain_state.py:84–107` 取 `timestamp <= t0 + max(1e-8,abs(t0)*eps_float32)` 的最后一行。无行或最后一行全掩码就写 `state=none`。不能向前找更早的有效行、取未来状态或填全零。旧样本可能把状态放在第 0 行，须按 `sequence_plan.robot_state_frame_indexes` 的 `[0]` 或 `[]` 分离，不能靠时间等于零或无损失猜测。状态与首动作可以同一时刻。无状态时旧 `domain_id` 可能是单元素向量。

**动作。** `loss_mask = temporal[:,None] & action_valid[:,None] & action_dim_mask`。维持 `control_only=false`，单独保留控制掩码。比如另行抽查的 EgoDex episode 119890 首窗，控制维全空但存在 60 × 89 = 5,340 个监督元素。有效零值仍输出，缺维直接省略。整窗无监督使用旧 DROP_SAMPLE 分类并在同一源补位。序列化前核对有监督值均有限。

**归一化。** 磁盘保存物理或源单位。按 `action_domain` 分别取 action 与 state 的 transform，在 FP32 对 `normalization_mask` 选中的维做 `x*scale+bias`，仅按发布契约裁剪，然后清零无效维。见 `G/action/physical_normalization.py:69–78`。来源 45 的 no-clip 允许值超过 ±1。旧 `domain_id` 对应投影槽，`normalization_domain_id` 才是全局变换索引，不能用本地整数 ID 或投影槽查表。文本保留域字符串来区分 eef、joint、Ego 等含义，无需旧路由头。

**视觉和命令。** 按 `G/action/unified_action128.py:532–609,1048–1072,1118–1225`、`G/action/media_timeline.py` 与 `C/docs/ego_r2_training.md:7–36` 复用时间轴。主视角优先，其次左右腕，再补辅助，最多 3 路，使用旧单画布与黑缝。相机采样上限 30 FPS，不改动作频率，不对 Ego 重做时间伸缩。先按原解码链取首帧作为对照。旧 `G/action/media_timeline.py:26–29,77–99,120–127` 在行和相机时间轴上可能选最近点，等距取右，可能晚于起点。正式采用 `causal_first`，从发布时钟中取不晚于 t0 的最后一行，映射到各自相机时钟，再取不晚于映射时刻的最后一帧。对齐 source_clock_origin、time_scale、PTS 列或冻结的帧索引，检查实际解码帧的时间。缺失或无法核实的视角遮黑并记账，全部不可用则失败或同源补位。记录与旧帧的差异，只有选中同一帧时才要求相同像素。禁止用未来画面补齐。训练保持首帧亮度、对比度、饱和度系数 0.8–1.2 与色相 ±0.05，保留原始 URL、key、epoch 的种子与 4 像素黑缝复原。评估关闭增强。

旧 `ai_caption` 是 JSON。仅取 `command` 即 `source_task_description` 与核准的静态字段。原代码约 90% 加入 `task_plan`，部分加入 `current_subtask`，本版不放入提示。命令本身也可能是事后描述，抽查并标记这一偏差，暂不声称部署时可直接复现该指令分布。

## 4. State 输入与 Action 输出的文本协议

### 4.1 `act128-v1`

这是本仓拟定的数据格式。采用**十进制定点数文本**，每个值仍由 Qwen4 原词表中的数字和符号组成。以 1,000 为尺度能省掉重复的小数点和前导零。该精度有损，后续根据反变换后的误差和长度分布决定是否提高精度。模型不会收到浮点 state 张量，也不会产生独立的数值向量。

下面是一个构造的 3 个有效维的问答。图像是 user 的第一个内容块，以下是第二个内容块。示例域名仅用于说明语法。

```text
format=act128-v1 scale=1000 time=us
command="把积木放到托盘中"
embodiment=example_arm
domain=example_arm/joint128/absolute
hz=30 window_ms=2000
rows=0..1
state_d=0-1,7
state=125,-50,0
```

assistant 只写下列正文，结束符由 Qwen4 对话协议添加。

```text
d=0-1,7
0@0 130,-47,0
1@33333 135,-45,1000
```

- 清单、协议版本、量化尺度、精度、角色模板和分段规则均进入数据指纹。`command` 使用单行 JSON 字符串，UTF-8，保留原文并转义换行和引号。域名与本体从静态注册表获得，禁止内嵌换行。`hz` 使用 `.6g`，仅描述原生标称频率。
- 输入的 `rows=a..b` 表示请求 2 秒窗口中从零开始、左右闭合的原生行号范围。保持固定请求宽度，最后一段也不透露真实尾窗长度。动作正文中的 `i@t` 使用该窗口的原行号和相对 `t0` 的微秒，按最近偶数取整，边界浮点负误差归零。保留真实时间，不用 `i/hz` 代替。若时间相同仍以行号定位。
- `state_d` 与 `d` 分别编码有效列，范围 0–127，升序、无重复、连续区间压成 `lo-hi`，孤立列写下标。无状态仅写 `state=none`。动作每段以 `d=` 开头，后续只有有效列集合变化时再写新表头。每行数字个数必须匹配当前表头。未来动作的表头只在 assistant 中出现。
- 对已变换的 FP32 标量做 `q = round(float(x) * 1000)`，乘法采用双精度，最近偶数舍入。输出普通带可选负号的整数，禁用正号、科学计数、前导零和负零。反解 `q/1000` 的**归一化空间**绝对误差上界为 0.0005 加浮点容差。对有裁剪的变换只能复原发布变换后的数值。报告饱和率和按域逆变换误差，禁止把裁剪前物理值写成无损可恢复。
- 无有效列的时间行省略，后续行号不前移。行间只用 LF，正文不加末尾换行。解析器拒绝越界、重复、倒序、无表头、数量不符、空回答、非整数、缺结束符及多余正文。返回稀疏 `(i,t,d,q)`、布尔掩码和错误码。已知原始 `Tpad` 时可还原密集张量，未知时不得假设未生成的维度为有效零。
- 训练端将实际 `loss_mask` 转成文本，**不能把它作为生成时的先验传给 prompt 或解析器**。评估可用参考掩码算漏维率、错维率、时序误差。首版生成只做离线训练诊断，不能直接用于控制下发。

### 4.2 分段、采样与长度

按原始行号将每窗划成 `[0,K), [K,2K), ...`。每段独立使用窗口起点同一张图和同一个 state，不把中间时刻的状态、真实前段动作或未来图像作为输入。按 `loss_mask` 过滤段内元素，空段不训练。保留下列三种模式，模式变更产生新配置摘要。

| 模式 | 用途 | 选择规则 |
|---|---|---|
| `all_chunks` | 离线对账与生成评估 | 对一个窗口枚举全部非空段，按行号合并。所有有效元素必须恰好出现一次。分别统计整窗和单段误差 |
| `sample_chunk` | 首版加权 SFT | 先抽源和窗口，再在其非空段中确定性选择一个。一个源槽消费一个窗口并生成一个问答，避免高频数据因段数更多被重复加权 |
| `whole_window` | 长序列对照 | 使用固定的 `rows=all` 请求窗内所有有效行，独立验证完整回答。不可混入短段实验冒充等价训练 |

选择第 `(u+epoch) mod m` 个非空段，`m` 为非空段数，`u` 取 `BLAKE2b-64` 对紧凑 UTF-8 JSON 数组 `["act128-v1",seed,source_position,episode_index,window_index]` 的大端无符号整数值。原始窗口键不含进程号或预取完成顺序。同一窗跨 epoch 轮换，单个 epoch 只监督一个段。空段过滤可能改变被请求行范围的分布，记录跳空率。本版只报告已知有效请求区间的条件生成，枚举所有非空段仅验证数据往返。盲测整窗还需定义与真值无关的请求时域、空段回答协议及多报漏报指标。

**长度探针。** 取每个源按相对文件名和行序遇到的首个合格 episode 的第 0 窗。按第 3 节读数值、变换和命令，按上例编码。普通字符使用本地 `tiktoken.model` 与 `M/tokenization_qwen4.py:32–40,62–75` 的正则，数字逐位切分。对话用 `M/encoding_qwen4.py` 的原生编码器加 `tokenize_segment` 等价适配，关闭思考。逐段核过训练回答前缀与推理前缀一致，训练标签等于动作正文 token 加结束符。图像用一个占位符替代，**按 256 个视觉 token 估算**。全序列长度按 `len(ids)+255-1` 计算，最后减一来自 next-token 移位。未实际运行图像处理器或 GPU 模型。

| 每源取一窗，共 58 窗 | 最短 | 中位数 | 最长 | 所示上限的超长数 |
|---|---:|---:|---:|---:|
| 整窗动作正文，不含输入 | 1,260 | 4,398.5 | 20,062 | 35 超过 4,096 |
| State 文本，含缺失标记 | 3 | 77 | 372 | 0 超过 512 |
| K=2，取窗内最长问答，含预估视觉和输入 | 521 | 689.5 | 1,475 | 0 超过 2,048 |
| K=4，取窗内最长问答，含预估视觉和输入 | 603 | 839.5 | 2,155 | 5 超过 2,048 |

抽样对每个源赋予相同权重，训练分布要另算。例子中 RoboMIND2.0-eef 的窗口有 207 条真实行，说明不能硬编码每窗 60 行。univtac 的样本有 57 条真实行、56 条带有效监督。`K=2` 给图像大小和命令长度留有余量，仍需正式扫描决定是否适合正式训练。逐源值见附录。

**超长处理。** 用原生处理器按纵横比和 32 像素整倍数控制图片预算，以实际 grid 复核。K、图片预算和回答预留量在一次实验中固定，训练与推理共用。先用输入侧信息算 `prompt_len + reserved_answer <= Smax`，再校验实际回答。预留量候选为 896 token（含结束符），在正式扫描后锁定。若输入或回答越界就记录源和分项长度，资格测试失败。按全局或静态域重定新档，例如 K=1、视觉预算 128 或更大 Smax，重新扫描并更新版本，禁止按某条真实答案的长度改变图片或请求范围。禁止截掉坐标、维表、数字、视觉块、指令或结束符，禁止通过删源过关。

### 4.3 原生 Qwen4 对话、图像与损失

使用审计并锁定的本地 Python tokenizer、processor，离线加载。参考 `M/README-tokenizer.md:1–25,90–128`、`M/encoding_qwen4.py:120–196,326–352,393–453`、`M/processing_qwen4.py:355–400,423–491`。`tokenizer-compat` 的 Jinja 字符串再分词可能产生不同 ID。实现遵循以下顺序。

1. 一条 user 消息含 `image` 和 `text`，一条 assistant 消息只含动作正文。`reasoning_effort="off"`、空工具、无推理文本，训练 `add_generation_prompt=False`。用 `Qwen4ChatEncoder.render_tokens_and_labels` 取得未展开的 `ids, targets`，上下文和空思考块为 `-100`，动作正文与 `<|im_end|>` 受监督。用户数据按普通文本编码，不能注入协议控制符。
2. 同一消息用原生 processor 的 `tokenize=True, return_dict=True` 取得展开后的 ID、`pixel_values`、`image_grid_thw`。也可以向 processor 传入已经渲染的未展开 ID 并单独传图。视觉块仅展开一次，单张图 `Nimg=prod(image_grid_thw[0]) // 4`。未展开的图像占位 ID 248056 同步扩为 `Nimg` 个 ID 和 `Nimg` 个忽略标签。断言结果逐 ID 等于 processor 输出，视觉起止 248053/248054 完整，所有图像 token 都屏蔽。不得直接套用原始未展开的标签索引。
3. 移位一次。保证每个非忽略标签对应完整序列的下一个 token。末尾角色换行不监督，结束符 248046 要监督。`config.json` 的文本 eos、tokenizer 的 pad 与聊天结束符可能不同，显式核对 ID。推理用同一 user 加 `add_generation_prompt=True`，前缀逐 ID 对齐训练的首个动作标签之前部分。
4. `forward_step` 用原始 `input_ids`、`pixel_values`、`image_grid_thw` 和安全标签调用 VL 模型，由原生逻辑算三轴位置并在图像槽合并 ViT 输出。显式保留原始 ID 给 PLE。无需视频输入、普通二维位置或外部稠密因果矩阵。取逐 token CE，损失函数再乘掩码。规范参考 [SFTDataset](https://github.com/yifeis7/Megatron-LM/blob/5c5da125f91bad5503894347972bfd876f38e60d/megatron/training/datasets/sft_dataset.py#L209-L220) 和 [masked_next_token_loss](https://github.com/yifeis7/Megatron-LM/blob/5c5da125f91bad5503894347972bfd876f38e60d/megatron/training/forward_steps/llm_step.py#L173-L205)。

```python
# 伪代码，x 和 y 已同步展开视觉位置，尚未移位
def action_step(model, x, y, pixels, grid):
    tokens = x[:-1]                          # [S]
    target = y[1:]                           # [S]
    mask = target.ne(-100)
    assert mask.any() and torch.equal(target[mask], x[1:][mask])
    labels = target.masked_fill(~mask, 0)    # CE 只接收合法索引，是否监督由 mask 决定
    output = model(input_ids=tokens[None], labels=labels[None],
                   pixel_values=pixels, image_grid_thw=grid,
                   position_ids=None, attention_mask=None, padding_mask=None)
    return output, partial(masked_next_token_loss, mask[None].float())
```

全局优化目标为 `sum(mask * CE) / sum(mask)`，分子分母覆盖一次更新的 DP 和梯度累积微批。采用 `calculate_per_token_loss=True`、`ddp.average_in_collective=False`，由框架统一归一，禁止在各 rank 先取均值后再平均。先关闭附加路由损失或确认系数为零，单独记录负载，后续启用时另报辅助项。动作格式、列头、行号、时间、数值和结束符均有损失，state、用户文本和图像自身没有标签。输入会通过因果注意力影响梯度。

与旧 `C/cosmos_framework/model/generator/algorithm/loss/flow_matching.py:67–82,99–104` 的逐样本连续损失不同，按 token 计权会让数字更多的样本在同一更新内贡献更多梯度。按源同时报告调度槽、窗口、动作维元素和监督 token 四种占比。不能把 Ego 的 40% 调度比例解释为恰好 40% 梯度。

## 5. Megatron 训练集成

### 5.1 原生入口与 batch

使用 [`megatron.training.api.pretrain`](https://github.com/yifeis7/Megatron-LM/blob/5c5da125f91bad5503894347972bfd876f38e60d/megatron/training/api.py#L19-L86) 和本地配方，传入 `PretrainConfigContainer`、`action_vl_forward_step`、训练回调。定义 [`CustomDatasetConfig`](https://github.com/yifeis7/Megatron-LM/blob/5c5da125f91bad5503894347972bfd876f38e60d/megatron/training/datasets/base.py#L20-L85) 子类并注册到 `DATASET_PROVIDERS`。`cfg.data.dataloader.dataloader_type="external"`，按 [provider 约定](https://github.com/yifeis7/Megatron-LM/blob/5c5da125f91bad5503894347972bfd876f38e60d/megatron/training/datasets/providers.py#L136-L182) 返回 `(train_iterator, None, None)`，首版评估单独跑。external 路径由项目管理取数、分片和迭代，参考 [training.py](https://github.com/yifeis7/Megatron-LM/blob/5c5da125f91bad5503894347972bfd876f38e60d/megatron/training/training.py#L6259-L6324)。不叠加 GPT dataset builder、第二套 shuffle 或 worker。

| 训练端字段 | 类型和形状 | 备注 |
|---|---|---|
| `tokens, labels` | int64 `[1,S]` | 保留 ID，已移位，所有 CE 索引均合法 |
| `loss_mask` | float32 `[1,S]` | 表示预测下一 token 的位置，至少一个动作正文 token 加结束符 |
| `pixel_values` | 浮点 `[P,3×2×16×16]` | 以 processor 实际输出为准，送视觉塔前核对 dtype 和归一化 |
| `image_grid_thw` | int64 `[1,3]` | `P=prod(grid)`，合并后占位数为 `P/4` |
| `meta` | 留在主机 | key、source、global_id、epoch/position、段范围、长度、变换与游标信息。不可把标签元数据拼进 prompt |

**长度与 EP。** 单样本、无填充、无跨样本 packing 是数值对照。先在 EP>1 上专测同一步不同 rank 的真实长度和不同视觉 grid。若所选内核要求对齐，则使用同一物理长度档，先以 2,048 验证。短输入在完整会话末尾右补无损失的普通结束填充 ID，保持 `padding_mask=None`，上下文不截断。此时补位仍参与路由与计算，必须使用无丢 token 的路由、禁用会受补位影响的辅助目标或状态更新，验证有效前缀 logits、梯度与无填充基准一致，并单报浪费量。没有通过这项对照就不得用补位路径。另一路是为固定快照补齐显式 padding 支持并重新验收。THD packing 留到后续，须证明 GDN 状态、PLE 历史、QSA 边界与三轴位置不会跨样本泄漏。

### 5.2 源调度、DP 分片与跳过

保持旧的 `exact_periodic`。以 `global_id` 表示跨各 DP rank 共同推进的微批槽位，从 0 开始。每个 rank 在同一槽选择同一源，从不同 episode 分片取样。旧系统按一个 packed microbatch 计一次权重，首版改为一个窗口的一段计一次。原始配比保留在槽位层，实际看到的动作秒数与 token 比例会改变。

```python
# T 中的 ratio 最大公约数为 1。每个周期只洗牌一次并缓存
base = [i for i, d in enumerate(ds) for _ in range(d["ratio"])]
cycle, offset = divmod(global_id, len(base))
h = hashlib.blake2b(digest_size=8, person=b"cosmosdl")
h.update(f"microbatch\0{seed}\0{cycle}".encode())
order = base.copy()
np.random.RandomState(int.from_bytes(h.digest(), "big") % 2**32).shuffle(order)
source_position = order[offset]
```

本次独立重算 `seed=42` 首周期的 NumPy 种子为 `4157524758`。前 16 个位置是 `39,55,36,33,12,44,31,55,53,53,31,0,55,12,11,51`。前 100 槽覆盖 35 个源，Ego 36 槽，前 300 槽覆盖 48 个源，Ego 115 槽。首周期 `SHA256(bytes(order))=72bb548be0239105d0eb60ef8edc87060fd3facd31383213232b11ab3efa60bd`。全周期各源计数必须逐个等于 ratio。另设 `coverage` 固定按 0–57 取源，隔离游标与产物，只用于证明每个源可训练。

- 注入 `dp_coord=(dp_rank,dp_size)`，取普通模型数据并行组，不含 CP，不能用 global rank 的默认回退或 expert-DP。TP=PP=CP=1 时 DP=world。EP 是专家权重与通信分组，不能再次把独立样本数除以 EP。若扩到 TP>1，只有 TP reader 取样，向同组广播张量形状及数据。
- 每源 `logical_workers=0` 的旧约定是按 `W=max(1,logical_workers)` 个逻辑流执行。episode block 按 `_stable_seed("action-block",seed,epoch,block)` 排序。第 `offset` 个 block 归 `offset % (dp_size*W) == dp_rank*W+worker_id` 的流，块内按时间顺序取窗。上线前检查每个源的有效 block 数足够全部流，防止空流无限等待。
- `shared_prefetch` 的原配置是每个 rank 16 个物理 worker、总预取窗口 8、`pin_memory=false`。试跑先同步逐条，再 2 worker / 2 预取，复验顺序后才扩。解码线程 4、row group 上限 2 GiB、复用 seek group。worker 不使用 CUDA，隔离旧 fork 行为和 GPU 训练进程，监视文件描述符、共享内存、RSS 和解码队列。
- 原配方媒体失败跳过、连续上限 100、解码超时 300 秒、微批超时 120 秒、训练端等待 450 秒。`microbatch_timeout_max_skips=0` 在开启超时时表示不按重试次数封顶，见 `G/dataflow/shared_prefetch.py:75–113,382–406`。回归测试禁用墙钟替换，覆盖测试默认遇错即报。正式重试只能在同一源、同一 global_id 取后续候选，记录原因与推进位置。配置错误、维度错误、损失异常不得伪装成媒体错误。

### 5.3 资源与训练范围

| 试验 | world | TP / PP / CP | EP / ETP | 普通 DP / 专家 DP | MBS × GA | 每次更新的问答数 |
|---|---:|---|---|---|---|---:|
| 单机小步与覆盖 | 8 | 1 / 1 / 1 | 8 / 1 | 8 / 1 | 1 × 1 | 8 |
| 单机加权与恢复 | 8 | 1 / 1 / 1 | 8 / 1 | 8 / 1 | 1 × 3 | 24 |
| 多机容量候选 | 32 | 1 / 1 / 1 | 32 / 1 | 32 / 1 | 1 × 1 | 32 |
| 24 节点测算候选 | 192 | 1 / 1 / 1 | 32 / 1 | 192 / 6 | 1 × 3 | 576 |

`GBS=MBS×DP×GA`。最后两行需要跨机 all-to-all 测试，可对比 EP8、16、32 的峰值与带宽。192 来自输入文件的历史规模，本轮不预设要申请该规模，更不能把 576 个问答解释成旧配方的样本吞吐。

1. **转换单独规划。** 先试 8 卡 GPU 导入 TP2/EP4/ETP1，参考 [早期 H100 配方](https://github.com/yifeis7/Megatron-LM/blob/3584cf49feab6ea31f0d1f1dc50bcbffedff2ea3/megatron/bridge/models/qwen/qwen4_moe/recipes/h100/qwen4_35b_a3b.py#L15-L42)。训练按 TP1/EP8 读回，检查 PLE 的 TP→EP 重分片、专家编号和视觉映射。若版本不支持直接重分片，显式离线重排，整表分块比对后再训练。
2. **单机训练测试建议先部分解冻。** 正式模型完整前向，冻结视觉塔、输入 embedding、PLE 大表、前 39 个 decoder block、已有 LM head 和固定 QSA indexer。训练最后一个 decoder block 中允许训练的注意力、MoE、归一化等参数及最终归一化，按实际名称和全局层号核对清单。在 DDP 包装和 optimizer 分组前设置。已有 LM head 仍计算 CE 并把梯度传回。要求看到非零梯度和参数变化，纯前向不足以验收。
3. **扩展训练单独评估。** 可逐步解冻更多解码层，再决定是否训练视觉塔。全语言侧用 BF16 参数、FP32 梯度、分布式 AdamW 的粗估为每个可训参数 `6+12/d` B，`d` 取该参数组的副本数，见 [Megatron 分布式优化器](https://docs.nvidia.com/megatron/dist-optimizer)。仅 32,212,254,720 个路由专家参数在 EP8、专家 DP1 下，其参数、梯度、优化器状态约 67.5 GiB/卡，另有非专家参数、PLE、视觉、激活、词表投影和工作区。8×80 GB 不应预设能全参训练。优先部分解冻或增大 EP 与资源，其次评估受支持的 optimizer offload。每条路线独立量峰值。
4. 首试 BF16、AdamW、学习率 `1e-5`、warmup 10 次更新、最小学习率 `1e-6`、梯度裁剪 1.0，先固定随机种子。小样本过拟合可单独调参，不用该曲线推断正式学习率。记录有效训练量、冷启动与稳态显存。真实短样本通常覆盖不到稀疏 QSA 选块，另用 [代理配置](https://github.com/yifeis7/Megatron-LM/blob/5c5da125f91bad5503894347972bfd876f38e60d/megatron/bridge/models/qwen/qwen4_moe/validation/proxy.py#L225-L252) 及可容纳的长真实序列验证，采集实际命中计数。

### 5.4 检查点与恢复

初始化用导入后的 Megatron 权重，优化器、调度和源游标从零开始。恢复用本次训练自己的 `torch_dist` 权重、优化器、学习率、训练 RNG、iteration 及每个 DP rank 的 loader 状态。禁用 `finetune` 式重置和静默退回开头。旧 `T:413–422` 的 `extend` 只适用于旧模型的数据源扩充，不能加载旧 FSDP2 的 optimizer 或三塔权重。

- 参考 `C/cosmos_framework/callbacks/cosmos_dataloader_state.py:196–219,240–294` 与 `G/dataflow/shared_prefetch.py:490–507,548–603`。维护候选、已交付、已提交三种位置。取数时仅缓存本次更新的 loader 元数据，消费 GA 个微批后在成功更新回调中按序 `commit_batch`，同步每源逻辑流的 epoch/position。预测性预取不得推动持久游标。
- 采用 [on_train_step_end](https://github.com/yifeis7/Megatron-LM/blob/5c5da125f91bad5503894347972bfd876f38e60d/megatron/training/training.py#L5328-L5344) 和 [save_state / restore_state](https://github.com/yifeis7/Megatron-LM/blob/5c5da125f91bad5503894347972bfd876f38e60d/megatron/training/checkpointing.py#L1734-L1778) 接口。`dataloader_save/load` 显式指向本次作业，`strict_dataloader_state_load=True`。每 DP rank 的状态不同，不能开启 rank-independent 保存。恢复必须在启动 worker 前完成。
- 保存 `committed_global_id`、`__schedule__`、`__fingerprints__`、`__execution__`、worker 轮转和 RNG、模型与数据版本、拓扑、GA、分段及图像策略、跳过日志水位。首版同步写入，各 rank 文件与模型状态全部确认后，发布同一 iteration 的完成标记。只从已完成标记恢复。
- 发现 NaN、跳更新、回调缺失或部分 rank 失败，首版全组停止，放弃本批提交并从上一完整检查点重放。若后续支持在线重试，则整组缓存重放相同微批，禁止重复提交。换 DP、逻辑分片、源顺序、文本格式或模型版本拒绝严格恢复，另建新实验。真实墙钟超时会影响候选替换，精确重放测试固定候选、禁用超时替换或使用记录的替换轨迹。

## 6. 验收与扩展边界

| 能力 | 最低证据 | 仍不能推出的结论 |
|---|---|---|
| 数据与文本 | 58/58 可解码、无未来信息、所有有效标量可在协议精度内还原，训练和推理前缀一致 | 全量数据无坏媒体 |
| 模型链路 | 真实图文、非空回答 CE、被选 Qwen 层有梯度与更新、冻结参数无变化 | 全参数或 192 卡容量达标 |
| 数值等价 | 同权重 HF/Bridge 的映射、原生路由和重放路由分别报告，门槛见计划 | 单靠 loss 下降无法消除原生路由差异 |
| 可恢复 | 训练中断对照的下一批 key、段号、token、mask 和调度一致，loss 与参数误差在门槛内 | 任意拓扑或异步超时下逐位重现 |
| 生成 | 从只有图像、命令、规格和 state 的提示自由生成，单独报告解析率、维覆盖、误差和时延 | 控制策略可直接部署 |

首选导出训练后权重到独立 HF 环境做短回答自由生成，核对该步权重、协议、MTP 未参与及路由差异。另可在 Megatron 逐 token 重算前缀，所有参与通信的 rank 同步 done，已结束者继续占位前向直到整组退出，防止 EP all-to-all 死锁。teacher-forcing 的 argmax 只做诊断。训练集复现题只证明拟合。评估泛化时要在切窗前按原始物理轨迹分组，同一轨迹的 eef、joint 和重叠子集禁止跨集合。划分清单单独固定，保持原配方复现测试不变。具体测试与失败处置见 [plan.md](./plan.md)。

## 附录 A　58 个源与窗口长度核查快照

表中位置为 0 基，行号指 T 中的 `path`。`原S` 是 catalog 原始 `use_state`，运行时全部覆盖为 true。`根` 的“旧”表示使用旧前缀，“直”表示本次无需替换。策略为两个归一化文件的 policy_version 类别，同类别也必须分别读取 action 和 state 的参数。

| 代码 | policy_version | 源数 |
|---|---|---:|
| A | `domain-slot-q01-q99-v1` | 42 |
| B | `eef-local-delta-state-action-separate-q01-q99-20261029-v1` | 8 |
| C | `domain-slot-separate-state-action-q01-q99-v1` | 7 |
| D | `robot-limit-affine-no-clip-v1` | 1 |

`ep` 为样本 episode_index，`n` 为首窗真实行数。`S` 表示 state 文本 token，`A全` 是整窗动作正文，`A2` 是两行分段最大正文长度，`总2/总4` 分别为 K=2/4 时计入实际指令、原生聊天模板和预留 256 个视觉 token 的最大移位后长度。抽样未读媒体，不能使用这些数字替代真实 processor 的分布。

| 位置 | 行号 | dataset | ratio | 版本 | 原S | 策略 | 根 | ep | n | S | A全 | A2 | 总2 | 总4 |
|---:|---:|---|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 106 | InternData-A1-eef--household_daily | 2400 | v2 | 0 | A | 直 | 74 | 60 | 44 | 2576 | 97 | 537 | 629 |
| 1 | 111 | InternData-A1-joint--household_daily | 2400 | v2 | 0 | A | 直 | 74 | 60 | 43 | 2384 | 90 | 548 | 630 |
| 2 | 116 | InternData-A1-eef--functional_cooperation | 1350 | v2 | 0 | A | 直 | 59402 | 60 | 41 | 2698 | 99 | 561 | 655 |
| 3 | 121 | InternData-A1-joint--functional_cooperation | 1350 | v2 | 0 | A | 直 | 59402 | 60 | 42 | 2452 | 92 | 574 | 658 |
| 4 | 126 | InternData-A1-eef--basic_transfer | 600 | v2 | 0 | A | 直 | 87 | 60 | 44 | 2552 | 97 | 548 | 639 |
| 5 | 131 | InternData-A1-joint--basic_transfer | 600 | v2 | 0 | A | 直 | 87 | 60 | 42 | 2341 | 90 | 558 | 640 |
| 6 | 136 | InternData-A1-eef--target_tracking | 60 | v2 | 0 | A | 直 | 19758 | 60 | 43 | 2639 | 97 | 584 | 676 |
| 7 | 141 | InternData-A1-joint--target_tracking | 60 | v2 | 0 | A | 直 | 19758 | 60 | 40 | 2449 | 94 | 597 | 683 |
| 8 | 146 | InternData-A1-eef--other_unclassified | 90 | v2 | 0 | A | 直 | 119 | 60 | 44 | 2461 | 91 | 537 | 623 |
| 9 | 151 | InternData-A1-joint--other_unclassified | 90 | v2 | 0 | A | 直 | 119 | 60 | 42 | 2250 | 85 | 548 | 623 |
| 10 | 156 | AgiBotWorld-Beta-eef--household_appliances | 3240 | v2 | 0 | A | 直 | 1631 | 60 | 84 | 4504 | 162 | 700 | 856 |
| 11 | 161 | AgiBotWorld-Beta-joint--household_appliances | 2160 | v2 | 0 | A | 直 | 1635 | 60 | 88 | 5189 | 192 | 745 | 919 |
| 12 | 166 | AgiBotWorld-Beta-eef--deformable_textiles | 1980 | v2 | 0 | A | 直 | 507 | 60 | 84 | 4331 | 156 | 693 | 842 |
| 13 | 171 | AgiBotWorld-Beta-joint--deformable_textiles | 1320 | v2 | 0 | A | 直 | 511 | 60 | 86 | 5076 | 190 | 740 | 912 |
| 14 | 176 | AgiBotWorld-Beta-eef--precision_tools | 720 | v2 | 0 | A | 直 | 41731 | 60 | 76 | 4285 | 152 | 653 | 798 |
| 15 | 181 | AgiBotWorld-Beta-joint--precision_tools | 480 | v2 | 0 | A | 直 | 41998 | 60 | 91 | 5249 | 194 | 721 | 897 |
| 16 | 186 | AgiBotWorld-Beta-eef--retail_industrial | 144 | v2 | 0 | A | 直 | 299 | 60 | 82 | 4713 | 176 | 718 | 884 |
| 17 | 191 | AgiBotWorld-Beta-joint--retail_industrial | 96 | v2 | 0 | A | 直 | 303 | 60 | 92 | 5491 | 202 | 765 | 949 |
| 18 | 196 | AgiBotWorld-Beta-eef--other_basic | 36 | v2 | 0 | A | 直 | 49693 | 60 | 81 | 4638 | 181 | 729 | 901 |
| 19 | 201 | AgiBotWorld-Beta-joint--other_basic | 24 | v2 | 0 | A | 直 | 50481 | 60 | 87 | 5302 | 196 | 761 | 939 |
| 20 | 206 | openneodata--household_storage_cleaning | 2400 | v2 | 1 | B | 直 | 1031 | 60 | 80 | 4413 | 158 | 685 | 834 |
| 21 | 211 | openneodata--textiles_deformable | 480 | v2 | 1 | B | 直 | 1297 | 60 | 89 | 4741 | 175 | 692 | 859 |
| 22 | 216 | openneodata--precision_assembly_tools | 840 | v2 | 1 | B | 直 | 353 | 60 | 77 | 4415 | 161 | 683 | 837 |
| 23 | 221 | openneodata--repetitive_tabletop | 360 | v2 | 1 | B | 直 | 998 | 60 | 84 | 4449 | 161 | 701 | 852 |
| 24 | 226 | openneodata--other_workbench | 120 | v2 | 1 | B | 直 | 1092 | 60 | 79 | 4402 | 162 | 696 | 843 |
| 25 | 231 | RoboCasa365-eef | 6245 | v2 | 0 | A | 旧 | 2125 | 40 | 45 | 1742 | 95 | 565 | 655 |
| 26 | 236 | RoboCasa365-joint | 1625 | v2 | 0 | A | 旧 | 2125 | 40 | 75 | 2491 | 144 | 671 | 797 |
| 27 | 241 | Cosmos3-DROID-eef | 3000 | v1 | 0 | A | 旧 | 0 | 30 | 47 | 1260 | 91 | 575 | 661 |
| 28 | 246 | FastUMI-eef | 2400 | v2 | 0 | A | 旧 | 34 | 40 | 77 | 3066 | 170 | 697 | 858 |
| 29 | 251 | RoboDojo-eef | 750 | v2 | 0 | A | 旧 | 6 | 60 | 77 | 4395 | 163 | 720 | 874 |
| 30 | 256 | RoboDojo-joint | 750 | v2 | 0 | A | 旧 | 6 | 60 | 77 | 3936 | 148 | 724 | 856 |
| 31 | 261 | Galbot-joint | 3900 | v2 | 0 | A | 旧 | 810 | 60 | 62 | 4410 | 156 | 684 | 834 |
| 32 | 266 | Galaxea-joint | 2400 | v2 | 0 | A | 旧 | 0 | 124 | 60 | 7769 | 144 | 704 | 832 |
| 33 | 271 | InternData-M1-eef | 2100 | v2 | 0 | A | 旧 | 1083 | 60 | 38 | 2401 | 91 | 557 | 641 |
| 34 | 276 | AgiBotWorld2026-eef | 750 | v2 | 0 | A | 旧 | 6 | 60 | 82 | 4338 | 158 | 668 | 815 |
| 35 | 281 | AgiBotWorld2026-joint | 750 | v2 | 0 | A | 旧 | 6 | 60 | 131 | 7086 | 263 | 852 | 1090 |
| 36 | 286 | RoboMIND2.0-eef | 990 | v2 | 0 | A | 旧 | 0 | 207 | 79 | 15476 | 168 | 691 | 852 |
| 37 | 291 | RoboMIND2.0-joint | 2010 | v2 | 0 | A | 旧 | 312 | 128 | 55 | 6948 | 126 | 678 | 794 |
| 38 | 296 | RoboMIND-v1-eef | 162 | v2 | 0 | A | 旧 | 1539 | 60 | 41 | 2537 | 97 | 552 | 642 |
| 39 | 301 | RoboMIND-v1-joint | 738 | v2 | 0 | A | 旧 | 80 | 60 | 38 | 2241 | 84 | 571 | 647 |
| 40 | 306 | RoboTwin2.0-eef | 630 | v2 | 0 | A | 旧 | 2149 | 60 | 76 | 4665 | 168 | 688 | 847 |
| 41 | 311 | RoboTwin2.0-joint | 620 | v2 | 0 | A | 旧 | 2149 | 60 | 3 | 4148 | 156 | 597 | 737 |
| 42 | 316 | libero-eef | 18 | v2 | 0 | A | 旧 | 518 | 40 | 40 | 1739 | 95 | 573 | 662 |
| 43 | 321 | libero-joint | 12 | v2 | 0 | A | 旧 | 437 | 40 | 39 | 1521 | 88 | 543 | 623 |
| 44 | 326 | legacy | 4890 | v2 | 1 | A | 直 | 0 | 60 | 325 | 14938 | 586 | 1320 | 1821 |
| 45 | 331 | bench2dex | 300 | v2 | 1 | D | 直 | 0 | 27 | 200 | 2963 | 260 | 870 | 1088 |
| 46 | 336 | hrdexdb | 180 | v2 | 1 | A | 直 | 0 | 67 | 120 | 6544 | 226 | 742 | 938 |
| 47 | 341 | psibot_glove | 600 | v2 | 1 | C | 直 | 0 | 20 | 360 | 5750 | 657 | 1431 | 2006 |
| 48 | 346 | omnivitac | 300 | v2 | 1 | B | 直 | 0 | 30 | 44 | 1299 | 97 | 574 | 659 |
| 49 | 351 | openloong | 240 | v2 | 1 | B | 直 | 1 | 61 | 156 | 7899 | 296 | 918 | 1178 |
| 50 | 356 | tacverse | 210 | v2 | 1 | B | 直 | 0 | 60 | 87 | 4344 | 157 | 683 | 833 |
| 51 | 361 | univtac | 30 | v2 | 1 | A | 直 | 0 | 57 | 41 | 2208 | 90 | 521 | 603 |
| 52 | 366 | egodex | 2637 | v2 | 1 | C | 直 | 0 | 60 | 363 | 19861 | 713 | 1469 | 2141 |
| 53 | 371 | egolive | 10404 | v2 | 1 | C | 直 | 0 | 60 | 348 | 18455 | 651 | 1393 | 2010 |
| 54 | 376 | egopro | 3733 | v2 | 1 | C | 直 | 0 | 60 | 350 | 19316 | 688 | 1432 | 2089 |
| 55 | 381 | egostandard | 16176 | v2 | 1 | C | 直 | 0 | 60 | 357 | 19193 | 688 | 1437 | 2092 |
| 56 | 386 | egoverse | 1226 | v2 | 1 | C | 直 | 0 | 60 | 372 | 20062 | 710 | 1475 | 2155 |
| 57 | 391 | lightwheel | 5824 | v2 | 1 | C | 直 | 0 | 60 | 354 | 19501 | 686 | 1435 | 2087 |
