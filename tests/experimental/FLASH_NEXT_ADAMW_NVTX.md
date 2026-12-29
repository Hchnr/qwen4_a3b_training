# 可选 optimizer NVTX 分解候选

本分支基于双缓冲候选，仅供后续独立 no-save 诊断，默认关闭。所有 rank 设置
`QWEN_FLASH_ADAMW_NVTX=1` 和同一 `QWEN_FLASH_ADAMW_NVTX_RANK=15` 时，
仅 rank15 输出 host NVTX；无效配置报错。修改优化器源码须重新固定快照、
证明文件和双节点准入，不得修改正在运行的作业。

范围覆盖 WORLD shape/allocation preflight、producer CUDA sync、逐桶 D2H
排队/等待、CPU Adam、H2D 排队，串行还有逐桶 H2D wait；双缓冲最终标注
D2H/H2D stream drain。NVTX 不增加 CUDA 同步。enqueue 是 CPU 提交，不等于
传输完成；wait 包含排队及调度，CPU Adam 范围是调用墙钟而非纯计算。双缓冲
的 D2H 与 CPU 更新可重叠，不能把这些范围直接相加为关键路径。结合 CUDA API
correlation、CUPTI memcpy 时间线和依赖关系分析；不能凭 GPU 上同时出现的
kernel 声称通信已被有效隐藏，不能跨节点直接相减时间戳。

CPU 定向单测 33 项与双 rank Gloo 1 项通过，覆盖默认关闭、目标 rank、范围、
梯度/参数/状态和故障预检。尚未验证真实 CUDA、Nsight、FSDP、异步失败以及
采样扰动；下一步先做空闲 GPU 的两卡 tiny 对照，然后再考虑 180B。单 rank
时间线不代表 WORLD 最慢 rank，也不是 MFU。
