# 未接线的 final latch / WORLD 报告候选

此分支不是监控修复，不应在真实训练开启。严格 supervisor 仍是默认行为，
`exit_gate.py` 没有接入 launcher、训练 callback 或任何真实 supervisor。
GA4 overlap 实际运行源码仅以 `9b5f726` 原样快照保留，未修改共享仓库。

独立模块展示一个可测试的后续方向：仅在最终 step 已成功提交、loss 和 grad norm
有限、loader/buffer 无待提交项、CPU optimizer audit 确认单一 owner 未 poison 且
没有等待 WORLD commit 的情况下，武装对公共 forward/optimizer/loader/autograd
入口的一次性 latch。所有 rank 再通过 WORLD 收集各自 run ID、rank、host、
PID/starttime、目标迭代和 latch 状态；本节点 local-rank0 以独占硬链接写入
version=2 final marker。任何本地检查失败会传递错误记录，不产生合法 marker。
这不是完整的训练完成、退出 0、checkpoint 或 MFU 验收证明。

关键未完成项：

1. 该模块不生成真实最终 step tracker，也没有接入 Action callback 之后、MFU
   window 最终 callback 之后的正确位置。`_diagnostic_final_update` 仅供测试
   fixture 使用，实际生产 callback 尚无该字段。
2. latch 守卫公共入口，尚未证明旧 graph/低级 autograd/所有 pinned Megatron
   退出路径无绕过；没有真实 GPU、FSDP 或 CUDA teardown 测试。
3. 没有对真实 torchrun 进程树进行预注册和 pidfd 身份绑定，没有完成两节点
   认证 marker 一致性交换，也没有 supervision 中的 peer/rank 活性、有界退出
   进度、memory/GPU/progress 逐项故障处理或实际 wait 退出码联动。
4. `all_gather_object` 的 failure/timeout 及全员退出次序尚未经真实 WORLD16
   Gloo/NCCL 或双节点故障注入。只要任一环节缺失，现有严格监督必须保持。

`tests/unit/test_flash_next_exit_gate.py` 的 8 项 CPU 假 WORLD 测试通过，覆盖
最终 step/skipped、NaN、待提交和 poisoned、缺 rank、重复 marker 及 latch。
此前尝试加载 pinned Megatron 的组合测试因共享盘导入等待而中断，不能计为
通过；未进行真实双节点 fake/Gloo 验证。单 rank 的 step60 日志、单节点 marker
或格式正确的 marker 均不足以授权放宽训练期或收尾期监控。
