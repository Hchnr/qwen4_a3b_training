# 2K GA4 与真实样本 4K：静态优先级

状态：只读分析与配置静态校验，未启动新训练；不使用 `single_4096`、不截断样本。
现有工作量执行证据及 FLOPs 校准不完整，MFU 保持 null，不报告预估 MFU。

## 当前 2K 实测依据与边界

`5eotsg54` 固定样本运行中，双节点 16 rank 前 10 个成功更新的提交 trace 共
160 个物理序列、327,680 个物理 token、227,954 个非 padding token（69.57%）、
73,007 个 CE supervised token。内含 286 个已提交原始窗口样本，观测最大样本长度
1459，样本 trace 内记录的 skip 为 0。固定数据会重复且缓存，这不是全体数据集
长度或丢弃率，也不是未提交/失败样本的统计。

rank0 到采样时的 51 个 `bucket_updates_start` 至 `local_bucket_updates_complete`
区间中位数 10.55 秒；其状态是 `world_committed=false`，不是全局优化器时间、
全步时间或稳定训练吞吐。rank0 已记录的 GPU 历史峰值 allocated 为 61,315 MiB、
reserved 为 78,296 MiB；设备总量 81,559 MiB。reserved 含可重用缓存，不等于活跃
显存，不能直接推导 4K 必然 OOM；当前信息也不足以证明 4K 有足够余量。

## 优先顺序

| 顺序 | 候选 | 每更新物理 token 容量 | 理由与约束 |
| --- | --- | ---: | --- |
| 参考 | 2K / GBS16 / GA1 | 32,768 | 当前配方，16 rank、每 rank 每微批 2048；有效 token 必须由 trace 统计。 |
| 1 | 2K / GBS64 / GA4 | 131,072 | 相同物理形状和 native 数据路径，若每更新 bucket 本地段保持约 10.55 秒，则其算术上分摊到 4 次微批约 2.64 秒/微批；这是单 rank 条件假设，非收益预测。GA4 多次前后向、同步、取数和 CPU staging 的新增开销均待实测。 |
| 2 | native 4K / GBS16 / GA1 | 65,536 | 每更新物理行数翻倍，可能减少 padding 并摊薄每次优化器更新；但真实 pack、视觉数量、QSA 路径与激活规模均可能变化，显存风险高于已观察的 2K，需先验证。 |
| 3 | native 4K / GBS32 / GA2 | 131,072 | 与 2K GA4 物理 token 容量相等，但样本边界、视觉、监督数、注意力计算和实际有效 token 不一定相同，不能仅按容量比较。先验证 4K GA1 再评估。 |

优先级依据现有可归因的信息与风险，不意味着后续吞吐必然提高；完整步时、GA 下
重复通信、D2H/H2D、CPU 和显存压力、视觉与 QSA 的实际开销都尚未知。既有 bucket
计时包括采样和调度扰动，不能把它直接作为每次 GPU 空转时间。上表的物理容量不等于
有效 token；没有完成真实 workload audit 前不能比较可验收 MFU。

## 真实样本 4K 和长度保护

候选继承当前 fixed Action58 三源和 `flash_context_mode="native"`；设定单样本
上限 4096、pack budget 4096、固定 padding 长度 4096。4K 是多个完整编码样本加
padding 的物理行，不要求也不能宣称有单条自然 4096 token 文档。Action58 每个
编码样本是所选窗口和 `chunk_rows=2` 的动作 chunk，不是完整原 episode。

编码器 processor 使用 `truncation=False`。超 prompt、answer 或总预算直接抛错，
不会悄悄裁剪；保持 `reserved_answer_tokens=896`，所以 prompt 加保留量不能超过
4096，实际答案也不能超过 896。贪心 packing 时，下一个完整样本放不下会留给下一个
pack；单样本大于预算则报错。padding 被分段且不承担监督。原始数据无相机等 Drop
与长度错误是不同情况；fixed 模式下候选 Drop 会使该次运行失败。

实验前应对计划输入记录逐样本的非 padding 长度、真实 segment 长度、prompt/answer
预算错误、数据 Drop/媒体错误、图像数量与 grid、所有 trace 内 skip 原因及计数；
尤其把失败或未提交项单独记入分母，不能把成功 trace 的 skip=0 当作总体丢弃率。
缺失输入统计时不要宣称真实数据覆盖率。固定模式反复使用固定窗口及缓存，亦不能将
暖态表现外推为实际全量数据读取能力。

## 对照及前置条件

将 GA1/GA4 和 4K 配置作为独立 fresh 运行，固定 16 rank、数据源、seed、完整样本
身份及顺序、媒体、权重、环境和 proof；按相同已验证非 padding token 与相同源样本
进行比较，并分别统计 physical、CE supervised、MTP supervised 和 image/patch。
自然 packing 边界不同可能使精确匹配无法成立；若不能对齐，直接报告差异而非截断。

均保持 lr=1e-5、min lr=1e-6、warmup 0、60 次更新的 decay horizon 和 clip 1.0，
不自动缩放 LR；GA 或 4K 改变每更新样本量、梯度、clip 频率和按有效 token 的 LR
进度，因此需同时记录按更新和按累计有效 token 的实际 LR、grad norm、是否触发
clip、分项 CE/MTP/QSA loss 与对应分母，不能将结果视为相同训练轨迹。

启动前需完成新的 live runtime/recipe 审核绑定、完整 proof/权重 replay、真实
Action/双节点通信和原始 trace 两端可靠回收验证；当前计时原型的 iterator 边界及
best-effort 归档均未解决。真实测量前先验证每 rank GPU allocated/reserved/重试、
显存水位，两节点 CPU 内存及 memory/I/O PSI；optimizer 和 GA buffer 为 CPU 路径，
GA 增大会预暂存更多 CPU batch，不能忽略主机压力。出现超长样本时保留错误与样本
信息，禁止改成合成上下文或截断来继续实验。

## 静态配置核验

CPU 配置加载器比对 2K GA1 诊断的 resolved settings：

| 候选配置 | 唯一差异 | DP / GA | settings fingerprint |
| --- | --- | --- | --- |
| `flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml` | GBS 16→64 | 16 / 4 | `3ff089dd20b9476879b7b55d7d1939a521477ede2bbcce4308bd110e1e84a780` |
| `flash_next_16gpu_native4k_ga1_diagnostic.toml` | max length 与 pack budget 2048→4096 | 16 / 1 | `5f82e1f9e7b836287576ef53f2d62dd5c6c82e3d254f0e1fbcae08a041802a7d` |
| `flash_next_16gpu_native4k_ga2_diagnostic.toml` | 前述两项，且 GBS 16→32 | 16 / 2 | `55957cd38fb5a31d0709038c9d27306fd5185b136ca76780e5571f86209ffa02` |

静态加载确认三组均为 native、packing、固定 padding；未验证真实数据能通过 4K
长度预算，未测试 GPU 适配、内存、速度或数值。
