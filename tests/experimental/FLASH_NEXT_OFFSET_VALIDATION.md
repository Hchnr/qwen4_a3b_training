# Flash-Next packed offsets：两个独立的实验开关

当前固定 2K 依然可能包含多个 packed segment。每个微批的项目 `forward_step`
使用同一 tensor 存放 Q/KV 的累积边界；`FlashNextLanguageModel` 会将两个边界
分别 `.detach().cpu().tolist()`，核对来自真实 batch 的完整文档长度。两次
读取可能造成 GPU→CPU 等待，是否明显影响整步尚未测量。

两个开关互相独立，默认 `0`，只在独立诊断中设为 `1`，不得改变样本、packing、
padding、监督、QSA、MTP 或训练精度。变更源码后必须使用新快照和绑定该快照
的 proof/recipe；启动前记录两个环境变量，两节点 rank 一致。

1. `QWEN_FLASH_DEDUP_OFFSET_VALIDATION=1`：保留首次原始 GPU→CPU 边界验证；
   仅当 Q/KV 是同一个 Python tensor 对象，跳过紧随其后的第二次读取。不同
   对象仍各自读取核对。不依赖 host 元数据，仍假设两次读取之间没有外部并发
   修改 offsets；原配方本就不应修改已交给模型的 packed metadata。
2. `QWEN_FLASH_HOST_OFFSET_VALIDATION=1`：在项目 `action58_packed_seq_params`
   构造 offset tensor 时记录其 Python 原始整型边界和 tensor 身份、版本、
   dtype、设备、指针；Flash-Next 只对这条受限内部路径复用记录。没标记的
   外部 tensor 回退原始 GPU 读取；普通原位变更、不同 tensor/view、指针和
   设备变化或不匹配文档长度会拒绝。Dynamo 编译中默认回退原 GPU 验证。

第二项有重大适用边界：PyTorch 的 tensor `_version` 无法可靠检测 `.data`
别名或外部 CUDA kernel/raw pointer 改写底层存储。只有在源码与实际运行确认
项目构造至检查之间没有这些未经追踪的写入时才可评估；它是实验候选，不是
通用的安全缓存。显式开关也不构成该证明。QSA 与 MTP 的 mask 使用文档边界，
任何边界差异都可能改变损失或梯度，不可通过跳过验证或截断样本来掩盖。

CPU 测试应覆盖正常/不等长边界、默认关闭、同一对象/克隆、普通原位破坏、
伪造身份、指针不匹配和未标记 fallback；packed VL/MTP/QSA toy 图应逐项比较
输出、所有参数梯度。GPU 空闲后先在真 GPU 上重复损坏注入及逐梯度对照、
含 FSDP/EP 和重算的 tiny，对所有 rank 检查；再以相同真实样本和 batch 做
短 A/B，分别测禁用、dedup、host，每配置独立预热、按相同窗口记录设备
同步与最慢 rank 步时。Nsight trace 可观察 D2H 与同步位置，但会扰动速度；
用户关心的 MFU 必须用相同模型算量口径与无 profiler 的实测时间计算。现无
GPU 结果或可宣称的吞吐收益。
