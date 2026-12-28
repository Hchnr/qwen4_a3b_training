# 离线多模态 pack 重装箱可行性（2026-12-29）

这是一项 **trace 元数据上的可行性实验**，不是训练实现、数值验证或 MFU 成绩。目标是检查同一个优化器更新中的样本能否重新分配到 32 个完整定长 pack，使每个同步微批的视觉负载更均匀。现有 `src/qwen_sft/data/pack_layout.py::group_visual_packs` 只重排完整 pack，按视觉 patch 总数排序，不能改变包内样本。

## 数据与限制

- 来源：`$b/master-profile-16128-core24-attn8-headag-rank06-1229a-capture/trace-owners`，`$b=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe`。仅使用 8 rank 所有 owner trace 的 **step 5**；原本数据所属 rank 不一定是执行 rank，因此使用每条记录的 `execution_rank`、`execution_microbatch` 重建同步微批。step 6 用于辅助确认原始负载形态，未用于验证求解结果。
- 原 step 5：32 个 pack、628 个完整样本，样本长度合计 505,628 tokens，32×16,128 总容量为 516,096；视觉合计 611,240 patch。逐包校验记录中所有样本的长度之和与有效长度一致，逐样本 grid 顺序拼接与原 pack grid 一致。数据为重复使用的固定样本，不能外推加权线上数据。
- 变量为每种 `(序列长度, patch 数)` 样本放入每个 pack 的非负整数个数。约束每种样本数量不变、各 pack token 数 ≤16,128、各 pack 19–20 个样本；目标为最小化单个 pack 的最大 patch 数。为得到具体验证见证，再将每种样本逐个映射到解中，按视觉 patch 数排序后每 8 包视作一个同步微批。原 pack 顺序和跨卡所有者可以改变；每步样本全集不变。

## 本次求解结果

HiGHS 使用 SciPy 1.17.1、40 秒时间限制，返回可行解及最大 patch 目标 19,376；状态是 **time limit**，相对 MILP gap 约 **0.655%**，下界 19,249，**没有证明最优**。不同时限、求解器版本或机器可能给出不同可行解，见证中的具体排列不保证逐字节复现。

| 同步微批 | 原最大 patch 数 | 见证最大 patch 数 | 原最大每帧 patch² 之和 | 见证最大每帧 patch² 之和 |
|---:|---:|---:|---:|---:|
| 0 | 17,520 | 18,776 | 17,063,808 | 18,567,488 |
| 1 | 17,520 | 19,320 | 17,063,808 | 18,927,360 |
| 2 | 17,520 | 19,376 | 17,063,808 | 18,784,640 |
| 3 | 27,288 | 19,376 | 26,611,776 | 18,784,640 |

patch 最大值之和 79,848 → 76,848，降低 **3.757%**；每帧 patch² 最大值之和降低 **3.521%**。原方案已把重包尽量集中在同一微批，因此单看尾微批 20,440 与 27,288 patch 相差约 33.5% 会高估整体机会。无论如何重装箱，四组 patch 最大值之和都不低于总 patch / 8 = 76,405；相对原 79,848 的极限下降为 **4.312%**。类似地，patch² 总量 / 8 给出 **4.356%** 的极限下降。这些数学下界针对各自的**负载代理**，并非计算时间、端到端吞吐或可达 MFU 的边界；分布式并发、通信及 kernel 形状会改变结果。

候选 pack 里最多 16,124 tokens。`verify.py` 再次检查 628 条样本身份的双射、原来源及每样本 token/label/mask/pixel hash 与 grid，建立逐样本 token、frame、patch 偏移表。它校验的是 trace 中的记录，不是对张量内容重新计算的哈希。

## 可复现和现场证据

```bash
e=/share-mixed/project/eai_pwm/home/hcr/tmp/q35-repack-feasibility-1229
mkdir -p "$e"
cp tools/repack_feasibility_1229/{solve.py,verify.py} "$e/"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python "$e/solve.py" --iteration 5 --limit 40
python "$e/verify.py"
```

运行会覆盖 `$e/result-step5.json` 和 `$e/result-step5-ledger.json`；若需保留本次固定见证，先另存副本。此环境的原始两文件 SHA256 分别是 `22ce16c48c30b23b414b11264a35dba900a71b137720487dfc2bee486ad45c18`、`b88e0df3ab53cc9201b621b7684768cbee0e8f4e5d5dc4b1518131da8f3c1f59`。脚本在原始 8 个 trace 文件上记录并校验 SHA256。需要共享 trace 及 SciPy，整个求解和验证均不使用 GPU，也不修改训练代码。

## 与视觉采样的关系

对应的 [Nsight 分析](/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/master-profile-16128-core24-attn8-headag-rank06-1229a-capture/analysis.md) 仅有 rank 0/6、step 5/6，NVTX 窗口均值为 7,131.66 / 7,177.00 ms。视觉 pre-process 的 GPU 提交跨度为 376.47 / 374.89 ms，约占窗口 **5.28% / 5.22%**；视觉反向从首个 LayerNorm backward 至 patch wgrad 的**部分窗口**为 720.59 / 770.64 ms，约占 **10.10% / 10.74%**。这些是含等待、可夹带异步活动的跨度，不是视觉专属计算、不代表整段可消除，也不能将其乘上 patch 代理降幅来声称实测收益或 MFU。profiling 结果不用于性能排名。

## 真正实施前的门槛

现有 `src/qwen_sft/sft/collate.py::collate_microbatch` 接受独立样本，按相同顺序拼接 token、label、mask、pixel 和 image grid，独立划分文档段并通过 `_packed_mrope_positions` 重新计算位置；`megatron/packing.py::action58_packed_seq_params` 生成 THD 段。静态代码说明有实现路径，**不证明这份离线见证的真实张量结果正确**。实际改动前须物化原/新样本并逐文档验证 token、label、loss mask、图片 placeholder 与 pixel/grid 配对、mRoPE 位置、文档内位置和跨文档隔离；核对总监督权重、数据顺序、RNG、逐参数梯度和多步更新。还要观察不同 frame/segment 形状、编译重图、每 rank allocated/reserved 与重试、真实各 rank phase，最后用相同样本、同节点和不带 profiler 的配对训练实测。改变 pack 可能改变浮点累加次序及调度；现有完整模型基线自身也存在多步数值漂移，不能仅凭 loss 接近声称等价。
