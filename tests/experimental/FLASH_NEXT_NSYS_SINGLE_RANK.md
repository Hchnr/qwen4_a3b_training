# Nsight 单 rank 采集候选

仅供后续**新建** no-save 诊断；当前 16 卡进程不能附加。CPU 假进程已在
master 验证 Nsight 2026.2 session、日志边界、start/stop 和目标退出码，
`CUDA_VISIBLE_DEVICES=''`，未触碰 GPU。真实 CUDA、torchrun、FSDP、两节点
supervisor、异常处理和 profiler 扰动仍未验证，必须先在空闲 GPU 做两卡 tiny。

现有 iteration 日志位于 worker，建议选该节点全局 rank15 捕获，其他 rank 直接
exec 相同训练命令。快照必须包含这两个脚本、源码与 hash；如同时启用 MoE NVTX
或 optimizer NVTX，须合入对应独立候选并重新做 proof、数据和资源预检。

在新 launcher 中将原 `-m qwen_sft.train ...` 替换为：

```bash
"$python" -m torch.distributed.run --nnodes=2 --nproc-per-node=8 \
  --node-rank="$node" --master-addr="$master" --master-port="$port" --max-restarts=0 \
  --no-python "$run/tools/flash_next_nsys_rank_exec.py" \
  --target-rank 15 --session "$unique_session" --marker "$worker_local/target.json" \
  -- "$python" -m qwen_sft.train --config "$run/$config_relative" \
  --out "$train_output" "${diagnostic_args[@]}" "${train_args[@]}"
```

marker 只由目标 rank 独占创建，包含 PID/starttime、session、rank 和命令
SHA，不写命令或环境正文。先在 worker 本地建空目录；同时采样阶段，可设置
`QWEN_FLASH_MOE_NVTX=1`（所有 rank 一致）和 optimizer 对应的 rank15 开关。
要衡量取数还需另启用 `FLASH_NEXT_PHASE_PROFILE.md` 中的 rank staging 采样。

在 **worker 本地**、目标步之前启动：

```bash
"$python" "$run/tools/flash_next_nsys_capture.py" \
  --target-rank 15 --session "$unique_session" \
  --marker "$worker_local/target.json" --log "$worker_local/train.log" \
  --output "$worker_local/rank15" --record "$worker_local/capture.jsonl" \
  --after-step 10 --through-step 12
/usr/local/cuda/bin/nsys export --type=sqlite \
  --output="$worker_local/rank15.sqlite" "$worker_local/rank15.nsys-rep"
"$python" "$run/tools/flash_next_nsys_sqlite_summary.py" "$worker_local/rank15.sqlite"
```

Nsight 2026.2 的 trace 种类须在 launch 时设定，`nsys start` 不接受
`--trace`；控制器设 `--sample=none --cpuctxsw=none --discard-environment=true`，
不采 CPU perf 和环境变量。控制器检查 PID/starttime、可执行文件和 session，
拒绝漏掉起始步或覆盖旧输出；失败时最多停止自己的 session，**不向训练发
信号**。开始/结束依据日志观察，CLI 和采样会有延迟；记录实际 monotonic
时刻，范围可能不等于完整两步。CPU 假进程一次 start/stop 分别约 1.61/1.44 s，
目标返回 17 时 wrapper 返回 17；一次进程组 TERM 时 wrapper 返回 143、
目标收到 TERM。Nsight 为目标另建 PGID，此观察不能代替真实 torchrun 验证。

输出按设备报告 kernel 并集、名称匹配 NCCL、elementwise、GEMM 和 memcpy
时间及交集；匹配不穷尽，kernel 同时执行不证明隐藏通信等待。memcpy 只在
原表存在时报告，kind 为原始 ID，截断事件不计 byte。NVTX 是 host 调用范围，
需用 CUDA API correlation 关联设备事件；CPU perf 不可用。禁止把单 rank
的 CPU 范围相加当整步关键路径，也不应跨节点直接相减时间戳。Profiler 运行
结果不能替代相同配方无 profiler 的 MFU；报告 GPU 内存、时长和扰动。

单元测试覆盖选 rank、参数不经 shell、日志半行、过期身份、start 超时、
memcpy 和 kernel 并集/裁边；CPU 假进程覆盖真实 session，GPU kernel 与完整
训练均未覆盖。下一步 GPU tiny 验证 actual CUDA trace、仅一个 rank 被捕获、
退出码、监控/故障传播、memory 与 profiler overhead，再决定是否进入 180B。
