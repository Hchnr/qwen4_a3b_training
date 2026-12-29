# MoonEP 与当前 Flash-Next 配方的静态兼容性审查

这是源码审查和显存预算，不是吞吐测量或 GPU 正确性结论。目标 16 卡配方使用
BF16、EP8/EDP2、Megatron FSDP v2、固定 2K、Top-10 和冻结 Engram 表；非表
参数由 CPU AdamW 更新。实跑 GA4 当前使用 all-to-all dispatcher，GroupedTensor
和 fused gradient accumulation 均关闭。

## 已知接口不兼容

- pinned `mcore_adapter_v2.py` 直接拒绝 `moe_virtual_expert_load_balance`；
  还独立拒绝 `gradient_accumulation_fusion=True`。MoonEP 的 TransformerConfig
  恰好要求后者，且要求 flex/HybridEP、indices、GroupedTensor、无 drop、
  BF16，以及专家权重按每个专家独立管理。因此只删除 MoonEP guard 或替换
  dispatcher 不能使这条训练路径正确运行。
- `_runtime_init` 要求首个 forward 前 expert 的 `main_grad` 已分配；
  `_VirtualExperts` 保存 source parameter 与 weight/grad 的地址表并检查地址
  持久稳定。FSDP unshard/reshard、FSDP 完整 gradient 缓冲、每层重算与多个
  GA microbatch 的生命周期须逐项接入；虚拟副本的权重梯度必须先归并回对应
  原生 expert、再由 FSDP pack/reduce-scatter、释放 buffer。
- 重算是额外接口问题。上游 `test_virtual_expert_recompute_offload_scopes`
  有 BF16 MoE/full 等 scope 的 tiny 对照，但使用手动 main_grad、非本项目
  FSDP v2 和非 Flash-Next 自定义重算；不能套用为本配置已通过。
- 两节点当前 Python 环境均可 `find_spec` 到 `deep_ep`、`hybrid_ep_cpp`、
  Triton 与 TE，Triton 版本 `3.6.0+git5d72932fc5.nv26.4`，高于源码要求的
  3.5；这不是模块 import、二进制链接、NVLink/NCCL symmetric-memory 或
  HybridEP 实际执行通过。上游测试对 H100 支持 8-rank 非 MXFP8 case；用户
  禁用 FP8，应只运行 BF16 case。当前 GA4 训练不可干扰。

## 每卡额外 arena 的几何预算

按 HF 配置 hidden=2560、MoE 中间层=640、GLU 的 FC1 宽=1280、EP8 将 512
个专家分成每卡 64 个，单个 FC1+FC2 的 virtual slot 为
`64 × (1280 × 2560 + 2560 × 640) = 314,572,800` 元素。假设 BF16 weight
和 FP32 main-grad 的单一 arena 布局分别为 **600 MiB + 1200 MiB**，合计
**1800 MiB（约 1.758 GiB）/卡**。这不是实测；同一个 layout 的层在进程内
共享 arena，不应乘 49。若 MTP 或其他层的形状、dtype、拓扑不同，则按不同
layout 另分配。还需计算 HybridEP 激活/输出/容量缓冲、planner scratch、
FP32 参数归并、CUDA allocator 和 NCCL 对称内存，不包含在上述数值里。
旧 GA1 峰值 reserved 76.46 GiB 包含可复用缓存；不能仅据此断言能放下或 OOM。

## 正确性推进和更短路径

不绕开任何 guard。若评估 MoonEP，先在训练空闲时运行 pinned 上游纯 BF16
8 卡 synthetic routing parity 和 recompute 用例，验证 HybridEP/NVLink/TE/Triton
可用，并记录 peak allocated/reserved、参数/梯度误差和耗时。此结果只说明
DDP/tiny 路径。随后单独设计 FSDP adapter，使权重 unshard 完成后重绑定并
在每轮验证权重/梯度地址与 stream 依赖；待每个虚拟副本归并完成再允许 FSDP
reduce-scatter。先做单层 FSDP、再多层+重算、GA>1、EP8/EDP2 的梯度/优化器
对照及故障注入；最后才是全模型资源和稳定吞吐 A/B。该工程量和预计收益均
未实测，不能当作现成可启用的优化。

若离线观察显示专家位置存在稳定的跨样本偏斜，静态专家位置重排的改动通常
较小：保留原 router 语义、将 Top-K 原专家 ID 显式映射到物理位置，按映射
同步调整各层 expert 权重与其 optimizer state，要求同一 EDP 组的副本使用
一致映射，导入导出和恢复时有可逆映射。不得只重排 router rows 而假设 Top-K
并列时行为不变。MTP、每层独立映射、重复参数和 checkpoint 均需覆盖；固定
小样本的负载均匀化不代表动态流量和真实总步时收益。
