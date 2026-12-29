# Flash-Next 取数与 GPU 时间线测量（候选，默认关闭）

此候选不更改当前运行。原 GA1 配置 `physical_workers=0`、`prefetch_limit=0`，
固定 Action58 采样启用了 fetch cache，测得的取数时间不能代表冷缓存或全量数据。
Flash-Next 在 `on_train_step_start` 中调用 `UpdateBatchBuffer.begin_update`，
在第一个 forward 前依次准备一个更新的全部 GA 微批和分母；不要将 Megatron
forward 内的 `batch-generator` 时长当作此处的真实等待时间。

## CPU staging 采样

仅对专门诊断运行启用，在每个节点的**本地文件系统**准备不同运行的空目录，
所有 rank 继承如下变量（示例采样 10–59 步）。此分支源码变更后必须按实际
部署重新绑定 source/proof 与启动快照；不要在已启动的作业上注入或更换源码。

```sh
export QWEN_FLASH_STAGE_PROFILE_DIR=/tmp/flash-phase-UNIQUE/phase
export QWEN_FLASH_STAGE_PROFILE_WINDOW=10:59
```

目录必须已存在，每 rank 文件独占创建，不会覆盖旧记录。逐更新只在成功
`finish_update` 后写一行，无 fsync；未写出的行不能代表已完成的更新。每个
rank 记录 CPU `perf_counter_ns`，无需跨节点时钟同步，不新增 CUDA 同步。
其中每微批依次记录 loader `next`、视觉输入有效性检查、`batch_loss_counts`；
随后记录分母向量准备、all-reduce 调用、现有 `.cpu().tolist()`，最后记录
每个 batch 从 loader 返回至消费、以及 buffer 成功 finish 前的持有时长。
持有时间不等于 tensor 实际释放时间，也不包含别的引用的生命周期。

NCCL `all_reduce` 返回不保证 GPU 已完成：该调用与后续 host 读取必须分开
报告；后者可包括设备上排队、rank 到达偏差、NCCL 和 D2H 的等待，不能写成
纯通信耗时。`next(loader)` 包括该调用内任何等待、解码与缓存操作；真正的
并行预取重叠尚需跨步骤时间线或 A/B。计时与逐步写日志自身有扰动，须先用
相同数据、权重与配方对比关闭采样的吞吐。

收集两节点文件后，在控制端以只读输入运行：

```sh
python tools/flash_next_stage_profile_summary.py --world-size 16 --ga 4 \
  --first 10 --last 59 node0/stage-rank-*.jsonl node1/stage-rank-*.jsonl
```

工具拒绝重复、缺 rank/step/微批和不合法的本地时序；不会跨 rank 做绝对时间
差。每步最慢 rank 是描述统计，不一定构成全步关键路径。保留两个节点原始
数据和启动/退出状态，某 rank 无结果即报告不完整，不能自行补零。

## GPU Nsight Systems（下一次新进程，未对真实训练验证）

节点 `/usr/local/cuda/bin/nsys` 为 2026.2；环境检查显示 `perf_event_open`
不可用。后续可针对**独立诊断新作业**在目标节点将原 torchrun 命令包在
`nsys launch --session-new=<唯一名> --trace=cuda,nvtx` 下，在已经进入稳态时
由另一 shell 对同一 session 执行 `nsys start --session=<唯一名> --sample=none
--cpuctxsw=none --output=/tmp/<唯一名>`，采集短窗口后
`nsys stop --session=<唯一名>`。先用 CPU 假进程和两卡 tiny 核对 session
生命周期、子进程 CUDA trace、错误传播、内存用量与 supervisor 行为；新
launcher 必须检查参数/工作目录、源码/proof 绑定、训练进程退出码，不能只
因 profiler 返回 0 称训练成功。此前 live GA4 进程未由 Nsight 启动，不能
假设可以无扰动地直接附加。

可在该新训练中显式设置 `QWEN_FLASH_MOE_NVTX=1`，所有 rank 的选择必须
一致。pre-wrap 对 49 个 Megatron MoE 的 route、preprocess、dispatch、
routed experts、shared experts、combine、postprocess 添加带模块路径的
NVTX 标注，个数不符将拒绝启动。标注覆盖 host 调用；应在 Nsight 用 CUDA
API correlation 找到其派发的 NCCL 与 GEMM kernel，不可把 CPU NVTX 区间
直接当作 GPU 耗时。`routed_experts_compute` 还包含 dispatch 后处理与
combine 前处理，不能把整个区间称为纯 expert GEMM。重算会再次调用这些标注；
任何与 FSDP、checkpoint、CUDA graph 或 compile 的交互必须先在真实 tiny
模型验证，本候选只为当前 compile=false 的诊断设计。

`nsys export --type=sqlite` 导出到节点本地后，可运行：

```sh
python tools/flash_next_nsys_sqlite_summary.py /tmp/<唯一名>.sqlite
```

该工具以每张 GPU 上 kernel 时间区间的并集，计算名称匹配 `nccl`/`rccl` 的
kernel 与其他 kernel 的交集，以及名称匹配 `elementwise`/`pointwise` 的
kernel 时间并集，并输出名称匹配 GEMM 和 CUDA memcpy 的区间统计与耗时最高的 kernel 名称。可以用 `--from-ns` 和
`--to-ns` 限定单一 Nsight 数据库的时间戳范围，时钟不能直接跨节点相减。
kernel 名称匹配会漏掉融合或自定义 elementwise，也可能将等待中的 NCCL kernel
看作通信活动；交集只表示 GPU 上同时存在这些 kernel，不证明有用通信已被
隐藏。memcpy 只有数据库实际包含相应事件时才报告，kind 是未经解释的原始 ID，
截断窗口边界的传输不计 bytes；CPU 工作和未采集进程不包含在统计中。应结合 Nsight
时间线检查事件与 CPU 调用。profiling 会影响性能，MFU 仍以相同配方的无 profiler 窗口为主。
现已提供只包装单 rank 的候选工具和 CPU 假训练端到端测试；使用条件见
`FLASH_NEXT_NSYS_SINGLE_RANK.md`，尚未在真实 CUDA 训练中验证。

## 测试与当前边界

CPU 测试覆盖默认关闭、双微批/窗口、原始分母与数据顺序、重复文件拒绝、
MoE 标注前后的输出及梯度，
还用合成 SQLite 检查 GPU 区间并集、重叠及裁剪。没有真实 16 rank 文件，
没有 Nsight 实际训练 trace；上述工具和命令不构成真实性能结论。
