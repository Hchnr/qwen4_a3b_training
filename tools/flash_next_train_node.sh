#!/usr/bin/env bash
# One node of a two-node Flash-Next run. The caller owns admission and sidecars.
set -u -o pipefail
if [ "$#" -ne 6 ]; then
    echo "usage: $0 RUN_DIR NODE(0|1) STAGE(fresh|resume) PORT CHECKPOINT PROOF" >&2
    exit 2
fi
run=$1 node=$2 stage=$3 port=$4 checkpoint=$5 proof=$6
case "$node:$stage" in 0:fresh|1:fresh|0:resume|1:resume) ;; *) exit 2 ;; esac
case "$port" in *[!0-9]*|'') exit 2 ;; esac
if [ "$port" -lt 1024 ] || [ "$port" -gt 65535 ]; then exit 2; fi
run=$(realpath -e "$run") || exit 2
checkpoint=$(realpath -e "$checkpoint") || exit 2
proof=$(realpath -e "$proof") || exit 2
master=job-7c3019b9-453e-4d8b-8cf6-21aa25efb70a-master-0
python=/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python
if [ ! -f "$run/$stage-admission-node0.ok" ] || [ ! -f "$run/$stage-admission-node1.ok" ]; then
    echo 'both nodes must pass the explicit resource admission before launch' >&2
    exit 2
fi
node_dir="$run/$stage-node$node"
mkdir "$node_dir" || { echo 'stage/node already exists' >&2; exit 2; }
job_pid=
monitor_pid=
finish() {
    rc=$?
    trap - EXIT INT TERM HUP
    if [ -n "$job_pid" ]; then kill -TERM "$job_pid" 2>/dev/null || true; wait "$job_pid" 2>/dev/null || true; fi
    if [ -n "$monitor_pid" ]; then
        touch "$run/$stage-monitor-node$node.stop"
        wait "$monitor_pid" 2>/dev/null || true
    fi
    printf '%s\n' "$rc" > "$node_dir/exit.tmp"
    mv "$node_dir/exit.tmp" "$node_dir/exit"
}
trap finish EXIT
trap 'exit 143' INT TERM HUP
cd "$run" || exit 2
sha256sum -c source.sha256 > "$node_dir/source-check.log" 2>&1 || exit 2
if [ "$stage" = fresh ]; then
    if [ "$node" = 0 ] && [ -e "$run/training" ]; then echo 'fresh training output already exists' >&2; exit 2; fi
    train_args=(--init "$checkpoint" --import-proof "$proof" --stop-after-save 1)
else
    if [ ! -d "$run/training" ] || [ ! -f "$run/fresh-node0/exit" ] || [ ! -f "$run/fresh-node1/exit" ] \
       || [ "$(cat "$run/fresh-node0/exit")" != 0 ] || [ "$(cat "$run/fresh-node1/exit")" != 0 ]; then
        echo 'resume requires successful fresh launchers and original output' >&2
        exit 2
    fi
    train_args=(--resume "$run/training")
fi
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$run/src:/tmp/qwen4-kickoff-megatron" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK MASTER_ADDR MASTER_PORT
unset PET_NNODES PET_NODE_RANK PET_WORLD_SIZE PET_MASTER_PORT PET_MASTER_ADDR PET_NPROC_PER_NODE
"$python" "$run/monitor/node_monitor.py" --node "$node" --output "$run/$stage-monitor-node$node.jsonl" \
    --stop-file "$run/$stage-monitor-node$node.stop" --checkpoint-parent "$run" \
    --abort-file "$run/$stage-monitor-node$node.abort.json" --interval-seconds 1 \
    > "$node_dir/monitor.log" 2>&1 &
monitor_pid=$!
for _ in $(seq 1 30); do
    if [ -s "$run/$stage-monitor-node$node.jsonl" ]; then break; fi
    if ! kill -0 "$monitor_pid" 2>/dev/null; then echo 'monitor exited during startup' >&2; exit 2; fi
    sleep 1
done
if [ ! -s "$run/$stage-monitor-node$node.jsonl" ] || ! kill -0 "$monitor_pid" 2>/dev/null; then
    echo 'monitor failed to produce an initial sample' >&2
    exit 2
fi
printf '%s\n' "$(date -u +%FT%TZ)" > "$node_dir/started-utc"
timeout --kill-after=60s 48h "$python" -m torch.distributed.run --nnodes=2 --nproc-per-node=8 \
    --node-rank="$node" --master-addr="$master" --master-port="$port" --max-restarts=0 \
    -m qwen_sft.train --config "$run/configs/run/flash_next_16gpu_2k_frozen_engram.toml" \
    --out "$run/training" "${train_args[@]}" > "$node_dir/train.log" 2>&1 &
job_pid=$!
peer=$((1-node))
peer_dir="$run/$stage-node$peer"
started=$(date +%s)
while kill -0 "$job_pid" 2>/dev/null; do
    touch "$node_dir/heartbeat"
    if [ -f "$run/$stage-monitor-node0.abort.json" ] || [ -f "$run/$stage-monitor-node1.abort.json" ] \
       || ! kill -0 "$monitor_pid" 2>/dev/null; then
        echo 'resource monitor incident or unexpected exit; stopping this launcher' >> "$node_dir/train.log"
        kill -TERM "$job_pid" 2>/dev/null || true
        break
    fi
    if [ -f "$peer_dir/exit" ]; then
        if [ "$(cat "$peer_dir/exit")" != 0 ]; then
            echo 'peer failed; stopping this launcher' >> "$node_dir/train.log"
            kill -TERM "$job_pid" 2>/dev/null || true
            break
        fi
    else
        peer_time=$started
        if [ -f "$peer_dir/heartbeat" ]; then peer_time=$(stat -c %Y "$peer_dir/heartbeat"); fi
        if [ $(( $(date +%s) - peer_time )) -gt 180 ]; then
            echo 'peer heartbeat missing or stale; stopping this launcher' >> "$node_dir/train.log"
            kill -TERM "$job_pid" 2>/dev/null || true
            break
        fi
    fi
    sleep 2
done
wait "$job_pid"
rc=$?
job_pid=
exit "$rc"
