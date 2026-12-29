# 单 H100 Nsight CUDA smoke，2026-12-30

仅验证诊断工具基本可用，非 torchrun、FSDP、训练速度或 MFU。Master 物理 GPU0
事前 0 MiB、无 compute-app，`CUDA_VISIBLE_DEVICES=0`，持有 GPU0 与 GPU01 组锁；
cgroup memory headroom 约 1.027 TB，memory / I/O PSI avg10 均为 0。未在
master GPU1–7 或 worker 上分配或执行工作负载。

capture 程序完成 6 步后按设计 exit 17，Nsight rank wrapper 原样返回 17；
按日志观察 step1–4 的 controller/start/stop、nsys 导出和 SQLite 摘要均 exit 0。
采到 CUDA kernel（含名称匹配 GEMM、elementwise）和 2 条 kind=1、2 条 kind=2
的 memcpy；名称与 kind ID 仅为 trace 字段，不视为训练耗时归因。另一独立
CUDA 进程组 TERM 测试中 wrapper 返回 143，目标收到 TERM 并退出。整个 driver
exit 0；事后 GPU0 为 3 MiB / 0%、无 compute-app，两个锁和 Nsight session 均
释放。未测真实 torchrun 进程树、FSDP、NCCL、OOM、其它失败路径或采样扰动。

节点原始数据 `/tmp/flash-nsys-gpu0.Ga9yV6Cn/`，控制端独立复制
`/tmp/flash-nsys-gpu0-archives/flash-nsys-gpu0.Ga9yV6Cn/`，源端清单对控制端
**22/22 文件 SHA256 一致**。大 trace 未提交。输入与代表性输出 SHA256：

| 文件 | SHA256 |
| --- | --- |
| `driver.py` | `b6408f314fea2568397a6bce174d07766b44f5f7f9e91ed2a43de25b51bb3358` |
| `cuda_workload.py` | `67d3c675599ba20758d6b26c79577c9d30954bff2bd7ea6b1a5aaf91cd5fae34` |
| `tools/flash_next_nsys_rank_exec.py` | `a136e34a87b4778b6e8da35685a8a036d978aebb6143fd9bdc439aa2ccd2379b` |
| `tools/flash_next_nsys_capture.py` | `7b90b53712f5b9ac3de458ce14c97b45254e47cb201a1d1b214de3e65ed87741` |
| `tools/flash_next_nsys_sqlite_summary.py` | `c341d06e8e1fa771ab4fa0ac3f2c8d415c91699c7e5ecc9eae51af724b206fd8` |
| `capture/rank0.nsys-rep` | `477971538bf326c71219d0dc8caed01f35ea3608ed9f534a705507a2996a0498` |
| `capture/rank0.sqlite` | `ec575afedc31ccf9eea97e05cc884feffba906989f32ec9cf43645ec83e3ca19` |
| `result.json` | `58f383b9e55f84c138a24dab9cb32ce10643071eedf110d109f3fbf5d83d932f` |

未来仅在空闲 GPU0、经资源协调后，准备一个全新本机空目录，放入本目录两份
脚本及此分支 `tools/flash_next_nsys_{rank_exec,capture,sqlite_summary}.py`
至其 `tools/`；核验目标设备无 compute-app、锁可获得后运行：

```bash
flock -n -E 72 /tmp/qwen-flash-next-gpu0.lock \
  flock -n -E 72 /tmp/qwen-flash-next-gpu01.lock \
  env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  /usr/bin/python3 "$unique_local_dir/driver.py" "$unique_local_dir"
```

`driver.py` 对 GPU0 和 cgroup headroom 再做检查，仅终止自己启动且能核对身份的
测试进程。保留完整输出、两端时间和系统资源，不得用此单卡测试替代下一步的
真实两 rank CUDA/NCCL、supervisor 失效联动或 180B profiling 验证。
