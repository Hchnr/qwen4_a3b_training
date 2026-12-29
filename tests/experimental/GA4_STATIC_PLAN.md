# Flash Next GA4 对照：静态实验说明

状态：仅设计，未启动、未占用 GPU。现有训练运行和文件不复用、不修改。
这是独立的 fresh、无 checkpoint、不可恢复诊断，不作为模型质量验证或可验收 MFU。

## 配置与语义

| 项目 | GA1 对照 | GA4 候选 |
| --- | --- | --- |
| 数据与序列 | Action58 固定 source 27/30/52，固定 seed 和素材清单；packing，固定 padding，物理长度 2048 | 相同 |
| 并行与精度 | WORLD16、DP16、TP/PP/CP/ETP=1、EP8，BF16，microbatch=1 | 相同 |
| 全局 batch / 梯度累积 | 16 / 1 | 64 / 4 |
| 默认 60-step 诊断 | 960 条 packed sequence 的物理容量 | 3840 条 packed sequence 的物理容量 |
| 学习率 | lr 1e-5，min lr 1e-6，warmup 0，60 更新的 decay horizon | 相同，不做自动线性缩放 |
| 优化器 / 重计算 | 有界 CPU shard AdamW、冻结 Engram、activation recompute 开启；其余沿用基线 | 相同 |

上表的 960/3840 是固定形状下的输入序列数量，不是有效 token 数；实际取数、
视觉占比、mask 和多模态结构必须由真实 trace 确认。GA4 每次更新聚合四倍微批，
梯度、梯度裁剪、更新频率及训练轨迹都可能不同。相同学习率不是优化等价声明。
两个配置均固定 60 次 optimizer 更新时，GA4 的学习率周期覆盖约四倍输入量。

## 相同有效 token 对照

1. 预先定义主口径为各 rank trace 的非 padding token 数，另外分别报告物理 token、
   CE supervised token、MTP supervised token 与图像/patch 结构；四者不能混用。
   必须绑定源数据、样本/窗口标识、seed、模型初始化和真实 16 rank 顺序，核验
   两组输入及视觉工作量相同。`global_id` 是 rank 本地交付槽位，不能单凭它证明
   跨 recipe 的样本完全相同。若无法精确匹配或有效 token 数不同，标记不可直接
   对照，不通过截断样本、补造 token 或把物理 token 冒充有效 token 消除差异。
2. 一个候选质量观察区间是 GA1 前 60 更新与 GA4 前 15 更新：两者理论上各交付
   960 条 packed sequence，但只有逐 rank 真实 trace 核验相同输入、实际有效
   token 和视觉结构后才可称相同工作量。GA1 有 60 次参数更新，GA4 仅有 15 次；
   相同训练数据量不意味着相同学习率或轨迹。若真实 token 不能在更新边界精确
   对齐，报告各自实际计数和差值，不能称“相同有效 token”。
3. 学习率比较按更新序号**和**累计已验证有效 token 列出真实 lr；同时报告每更新
   全局 gradient norm、阈值 1.0、是否实际发生裁剪、skip/NaN、CE/MTP/QSA 的分项
   loss 及各自分母。当前两组都按 60 更新衰减，故 GA4 第 15 更新与 GA1 第 60 更新
   一般不是同一调度位置。若研究按 token 对齐 LR，需另设计并验证 scheduler，
   作为单独实验，不能把它称为本 GA4 配置的现有行为。

## 计时与资源观察

现有候选计时窗口至少 50 个连续成功更新，且最后一步之后必须进入下一步；
60-step 试验可选 6:55（在 56 起始关闭）或 10:59（在 60 起始关闭）。同样 50 次
更新分别包含 800 与 3200 条 packed sequence 的物理容量，不能直接称等工作量窗口；
同输入量的 GA1 60 与 GA4 15 区间则不满足 GA4 侧的 50 更新窗口要求。不能用估计值
补齐，也不能将 15 步结果外推为已测 50 步。若需要统计稳定的同工作量窗口，应另做
设计：50 个 GA4 更新至少对应 200 个 GA1 更新，而现有诊断的 stop-step 上限为 128；
不得绕过上限，需单独审阅策略与测试。

原型的计时边界从第一个 step-start callback 前到末次更新后下一 step-start callback
前，包含 WORLD 同步，漏掉首步 `next_train_iterator` hook 并包含下一步对应 hook。
这不是完整精确步时；仅在独立验证接线、影响与两节点回收后，才可发布带明确边界的
诊断区间时间及通过完整 trace 得到的非 padding token/s。每组分别报告有效计数、
样本/图像结构、更新数、计时范围、均值/分段趋势，不将不匹配工作量归因于 GA。

同时记录 16 rank 的 GPU allocated/reserved 峰值、分配重试与 OOM、设备显存和利用率，
两节点 CPU 内存/可用空间、memory 和 I/O PSI、事件及 DCP 加载阶段；记录单步时间、
loss、grad norm、实际 clip、连续进度和退出状态。运行期间有其他任务竞争或不安全
的资源压力时，不得将其当作纯配置收益。不能把 rank0 单卡指标代替全 rank 极值。

## 启动前检查与当前阻断

- 固定并记录各组完整 source/config hash、依赖与 GPU/节点环境、初始权重/数据资产
  及独立 proof；完整 HF live replay、所有 shard 和既有 checkpoint 防护不可跳过。
  现有 proof 不自动绑定本实验的 live 计时代码，需另行实施明确的审核绑定。
- 两组各用唯一输出目录和一次性 session，节点本地各自保存 rank trace；验证
  两端退出码、清单、逐文件 hash 与完整 rank 覆盖。当前 launcher 的后台 best-effort
  复制不能证明已回收，不能据它判定实验完成。
- 先用真实 pinned Action、单/多 rank 及双节点 NCCL 对新增计时接线、失败传播、
  skip、保存禁止、同步开销、数据顺序和 no-save 语义进行小规模验证；现有测试
  仅为双 rank Gloo、替身 Action 和单机模拟目录，不代表这些验证已完成。
- 检查 16 卡、CPU/内存和节点没有冲突任务，记录资源水位；这是一项未来检查，
  当前文件不触发任何设备或训练操作。
- 当前 QSA 实际 backend/有效几何、视觉与 head 执行路径及 FLOPs 校准仍不完整，
  所以 `MFU = null / INCOMPLETE`。只比较已采集且口径明确的指标，不用估算替代实测。
