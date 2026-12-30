#!/usr/bin/env bash
# One node of a two-node Flash-Next run. The caller owns admission and sidecars.
set -u -o pipefail
if [ "$#" -lt 6 ] || [ "$#" -gt 9 ]; then
    echo "usage: $0 RUN_DIR NODE(0|1) STAGE(fresh|resume|diagnostic) PORT CHECKPOINT PROOF [CONFIG_RELATIVE TOKEN [DIAGNOSTIC_STEPS]]" >&2
    exit 2
fi
run=$1 node=$2 stage=$3 port=$4 checkpoint=$5 proof=$6
config_relative=${7:-configs/run/flash_next_16gpu_2k_frozen_engram.toml}
peer_token=${8:-}
diagnostic_steps=${9:-}
case "$config_relative" in configs/run/*.toml) ;; *) echo 'invalid snapshot config path' >&2; exit 2 ;; esac
case "/$config_relative/" in *'/../'*|*'/./'*) echo 'unsafe config path' >&2; exit 2 ;; esac
case "$node:$stage" in 0:fresh|1:fresh|0:resume|1:resume|0:diagnostic|1:diagnostic) ;; *) exit 2 ;; esac
diagnostic_config=0
diagnostic_ga=0
case "$config_relative" in
    configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_diagnostic.toml) diagnostic_config=1; diagnostic_ga=1 ;;
    configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga2_diagnostic.toml) diagnostic_config=1; diagnostic_ga=2 ;;
    configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml) diagnostic_config=1; diagnostic_ga=4 ;;
    configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga8_diagnostic.toml) diagnostic_config=1; diagnostic_ga=8 ;;
    configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga16_diagnostic.toml) diagnostic_config=1; diagnostic_ga=16 ;;
esac
if [ "$stage" = diagnostic ]; then
    if [ "$diagnostic_config" != 1 ] \
       || [[ ! "$diagnostic_steps" =~ ^[0-9]+$ ]] || [ "$diagnostic_steps" -lt 1 ] || [ "$diagnostic_steps" -gt 128 ]; then
        echo 'diagnostic requires its explicit config and 1..128 steps' >&2; exit 2
    fi
elif [ "$diagnostic_config" = 1 ]; then
    echo 'diagnostic configs require the no-save diagnostic stage' >&2; exit 2
elif [ -n "$diagnostic_steps" ]; then
    echo 'diagnostic step count is only valid for diagnostic stage' >&2; exit 2
fi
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
peer_watch_pid=
progress_watch_pid=
gpu_observer_pid=
supervisor_pid=
activity_dir=
local_output_parent=
guard_launched=0
finish() {
    rc=$?
    trap - EXIT INT TERM HUP
    if [ -n "$job_pid" ]; then
        kill -TERM "$job_pid" 2>/dev/null || true
        wait "$job_pid" 2>/dev/null || true
        job_pid=
    fi
    if [ "$guard_launched" = 1 ]; then
        if ! "$control_python" -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get("tree_empty_echild") is True else 1)' "$activity_dir/result.json" 2>/dev/null; then
            printf '%s\n' 'INCOMPLETE: guard did not prove its descendant tree empty; memory observer retained' >&2
            printf '%s\n' 1 > "$node_dir/exit.tmp"
            mv "$node_dir/exit.tmp" "$node_dir/exit"
            exit 1
        fi
    fi
    observer_cleanup_attempted=0
    observer_cleanup_clean=0
    if [ "${QWEN_FLASH_FINAL_GATE_ENABLE:-0}" = 1 ] && [ "$guard_launched" = 1 ] \
       && [ -n "$activity_dir" ] && [ -n "$gpu_observer_pid" ] && [ -n "$progress_watch_pid" ] \
       && [ -n "${gpu_start:-}" ] && [ -n "${progress_start:-}" ]; then
        # The rank guard has already proved its descendant tree empty above.
        # Stop the supervisor and peer monitor before freezing their observers.
        : > "$activity_dir/supervisor.stop"
        if [ -n "$supervisor_pid" ]; then kill -TERM "$supervisor_pid" 2>/dev/null || true; wait "$supervisor_pid" 2>/dev/null || true; supervisor_pid=; fi
        if [ -n "$peer_watch_pid" ]; then kill -TERM "$peer_watch_pid" 2>/dev/null || true; wait "$peer_watch_pid" 2>/dev/null || true; peer_watch_pid=; fi
        observer_cleanup_attempted=1
        if "$control_python" "$activity_dir/observer_cleanup.py" --owner-pid "$$" \
            --root "gpu:$gpu_observer_pid:$gpu_start" --root "progress:$progress_watch_pid:$progress_start" \
            --result "$activity_dir/observer-cleanup.json"; then
            observer_cleanup_clean=1
        else
            printf '%s\n' 'INCOMPLETE: observer identity or descendant cleanup unproven' >&2
            rc=1
        fi
    fi
    if [ "$stage" = diagnostic ] && [ -n "$activity_dir" ]; then
        # Preserve a last-moment memory failure even after the guard has exited.
        if [ "$rc" -eq 0 ] && { [ -z "$monitor_pid" ] || ! kill -0 "$monitor_pid" 2>/dev/null \
             || [ -e "$activity_dir/memory.abort.json" ]; }; then rc=1; fi
        : > "$activity_dir/supervisor.stop"
        : > "$activity_dir/memory.stop"
        : > "$activity_dir/gpu.stop"
    fi
    if [ -n "$progress_watch_pid" ]; then
        if [ "$observer_cleanup_attempted" = 0 ]; then kill -TERM "$progress_watch_pid" 2>/dev/null || true; wait "$progress_watch_pid" 2>/dev/null || true
        elif [ "$observer_cleanup_clean" = 1 ]; then wait "$progress_watch_pid" 2>/dev/null || true
        fi
    fi
    if [ -n "$peer_watch_pid" ]; then kill -TERM "$peer_watch_pid" 2>/dev/null || true; wait "$peer_watch_pid" 2>/dev/null || true; fi
    if [ -n "$supervisor_pid" ]; then kill -TERM "$supervisor_pid" 2>/dev/null || true; wait "$supervisor_pid" 2>/dev/null || true; fi
    if [ -n "$gpu_observer_pid" ]; then
      if [ "$observer_cleanup_attempted" = 1 ]; then
        if [ "$observer_cleanup_clean" = 1 ]; then wait "$gpu_observer_pid" 2>/dev/null || true; fi
      else
        for _ in {1..15}; do
            if ! kill -0 "$gpu_observer_pid" 2>/dev/null; then break; fi
            sleep 1
        done
        if kill -0 "$gpu_observer_pid" 2>/dev/null; then
            echo 'GPU observer did not exit after stop; incomplete cleanup' >&2
            rc=1
            kill -TERM "$gpu_observer_pid" 2>/dev/null || true
        fi
        wait "$gpu_observer_pid" 2>/dev/null || true
      fi
    fi
    if [ -n "$monitor_pid" ]; then
        if [ "$stage" != diagnostic ]; then touch "$run/$stage-monitor-node$node.stop"; fi
        kill -TERM "$monitor_pid" 2>/dev/null || true
        wait "$monitor_pid" 2>/dev/null || true
    fi
    if [ -n "$activity_dir" ]; then
        if [ "$stage" = diagnostic ]; then
            if [ -e "$activity_dir/memory.abort.json" ]; then rc=1; fi
            : # Keep local evidence; collect it independently after verified exit.
        else
            rm -rf -- "$activity_dir"
        fi
    fi
    printf '%s\n' "$rc" > "$node_dir/exit.tmp"
    mv "$node_dir/exit.tmp" "$node_dir/exit"
}
trap finish EXIT
trap 'exit 143' INT TERM HUP
cd "$run" || exit 2
sha256sum -c source.sha256 > "$node_dir/source-check.log" 2>&1 || exit 2
if ! grep -Fqx -- "$(sha256sum "$config_relative")" source.sha256; then
    echo 'selected config is not bound by source manifest' >&2
    exit 2
fi
if [ "$stage" = diagnostic ] && [ "$diagnostic_ga" -gt 1 ]; then
    if [ ! -f "$run/ga_admission.py" ] \
       || ! grep -Fqx -- "$(sha256sum ga_admission.py)" source.sha256 \
       || [ -z "${QWEN_FLASH_GA_AUDIT_ROOT:-}" ] \
       || [[ ! "${QWEN_FLASH_GA_SOURCE_SHA256:-}" =~ ^[0-9a-f]{64}$ ]] \
       || [[ ! "${QWEN_FLASH_GA_NODE0_SHA256:-}" =~ ^[0-9a-f]{64}$ ]] \
       || [[ ! "${QWEN_FLASH_GA_NODE1_SHA256:-}" =~ ^[0-9a-f]{64}$ ]]; then
        echo 'GA diagnostic requires pinned source and node evidence manifests' >&2
        exit 2
    fi
    /usr/bin/python3 "$run/ga_admission.py" --audit-root "$QWEN_FLASH_GA_AUDIT_ROOT" \
        --target-root "$run" --source-manifest-sha256 "$QWEN_FLASH_GA_SOURCE_SHA256" \
        --node0-manifest-sha256 "$QWEN_FLASH_GA_NODE0_SHA256" \
        --node1-manifest-sha256 "$QWEN_FLASH_GA_NODE1_SHA256" --ga "$diagnostic_ga" \
        > "$node_dir/ga-data-admission.json" || { echo 'GA data evidence gate failed' >&2; exit 2; }
fi
train_output="$run/training"
if [ "$stage" = diagnostic ]; then train_output="$run/training-diagnostic"; fi
if [ "$stage" = fresh ] || [ "$stage" = diagnostic ]; then
    if [ "$stage" = fresh ] && [ "$node" = 0 ] && [ -e "$train_output" ]; then echo 'fresh training output already exists' >&2; exit 2; fi
    train_args=(--init "$checkpoint" --import-proof "$proof" --stop-after-save 1)
    if [ "$stage" = diagnostic ]; then
        train_args=(--init "$checkpoint" --import-proof "$proof" --memory-diagnostic --no-checkpoint --stop-after-step "$diagnostic_steps")
    fi
else
    if [ ! -d "$run/training" ] || [ ! -f "$run/fresh-node0/exit" ] || [ ! -f "$run/fresh-node1/exit" ] \
       || [ "$(cat "$run/fresh-node0/exit")" != 0 ] || [ "$(cat "$run/fresh-node1/exit")" != 0 ]; then
        echo 'resume requires successful fresh launchers and original output' >&2
        exit 2
    fi
    train_args=(--resume "$run/training")
fi
if [[ ! "$peer_token" =~ ^[0-9a-f]{64}$ ]]; then
    echo 'a shared fresh 256-bit hexadecimal peer token is required' >&2
    exit 2
fi
activity_dir=$(mktemp -d /tmp/flash-peer-activity.XXXXXXXX) || exit 2
local_activity="$activity_dir/local-seq"
peer_activity="$activity_dir/peer-seq"
control_python=$python
peer_script="$run/peer_watch.py"
peer_ready="$node_dir/peer-ready"
peer_log="$node_dir/peer-watch.log"
progress_script="$run/progress_watch.py"
progress_events="$node_dir/progress-watch.jsonl"
progress_log="$node_dir/progress-watch.log"
training_log="$node_dir/train.log"
if [ "$stage" = diagnostic ]; then
    control_python=/usr/bin/python3
    token_digest=$(printf '%s' "$peer_token" | sha256sum) || exit 2
    token_digest=${token_digest%% *}
    final_supervisor_args=()
    case "${QWEN_FLASH_FINAL_GATE_ENABLE:-0}" in
      0) [ -z "${QWEN_FLASH_FINAL_GATE_RUN_ID+x}" ] || { echo 'unexpected final gate ID' >&2; exit 2; } ;;
      1)
        [ -z "${QWEN_FLASH_FINAL_GATE_RUN_ID+x}" ] || { echo 'unexpected pre-existing final gate ID' >&2; exit 2; }
        [ "$port" -le 65529 ] || { echo 'final peer port unavailable' >&2; exit 2; }
        [ -f "$run/diagnostic-peer-token" ] || { echo 'final peer token file missing' >&2; exit 2; }
        IFS= read -r final_token < "$run/diagnostic-peer-token" || exit 2
        [ "$final_token" = "$peer_token" ] || { echo 'final peer token identity differs' >&2; exit 2; }
        unset final_token
        for file in monitor/final_peer.py monitor/final_grace.py monitor/admission.py monitor/observer_cleanup.py; do
          grep -Fqx -- "$(sha256sum "$file")" source.sha256 || { echo 'final gate source is not pinned' >&2; exit 2; }
        done
        cp "$run/monitor/final_peer.py" "$run/monitor/final_grace.py" "$run/monitor/admission.py" \
           "$run/monitor/observer_cleanup.py" "$activity_dir/" || exit 2
        export QWEN_FLASH_FINAL_GATE_RUN_ID="${token_digest:0:32}"
        ;;
      *) echo 'invalid final gate opt-in' >&2; exit 2 ;;
    esac
    local_output_parent="/tmp/flash-no-save-${token_digest:0:24}"
    mkdir -m 700 "$local_output_parent" || { echo 'node-local output already exists' >&2; exit 2; }
    train_output="$local_output_parent/training"
    if [ "${QWEN_FLASH_FINAL_GATE_ENABLE:-0}" = 1 ]; then
      final_supervisor_args=(--final-run-id "$QWEN_FLASH_FINAL_GATE_RUN_ID" --final-output "$train_output"
        --final-stop-step "$diagnostic_steps" --final-node "$node" --final-peer-host "$master"
        --final-peer-port "$((port + 6))" --final-token-file "$run/diagnostic-peer-token" --final-grace-seconds 90)
    fi
    train_args+=(--diagnostic-local-output)
    cp "$run/monitor/node_monitor.py" "$run/monitor/gpu_observer.py" "$run/monitor/local_supervisor.py" \
       "$run/peer_watch.py" "$run/progress_watch.py" "$activity_dir/" || exit 2
    peer_script="$activity_dir/peer_watch.py"
    peer_ready="$activity_dir/peer-ready"
    peer_log="$activity_dir/peer-watch.log"
    progress_script="$activity_dir/progress_watch.py"
    progress_events="$activity_dir/progress.jsonl"
    progress_log="$activity_dir/progress.log"
    training_log="$activity_dir/train.log"
    printf 'node-local diagnostics: %s\n' "$activity_dir"
    printf 'node-local training: %s\n' "$local_output_parent"
    printf '%s\n' "$activity_dir" > "$node_dir/local-control-path"
    printf '%s\n' "$local_output_parent" > "$node_dir/local-training-path"
fi
diagnostic_omp_threads=${QWEN_FLASH_DIAGNOSTIC_OMP_THREADS:-2}
case "$diagnostic_omp_threads" in 2|8) ;; *) echo 'diagnostic OMP threads must be 2 or 8' >&2; exit 2 ;; esac
if [ -n "${QWEN_FLASH_DIAGNOSTIC_OMP_THREADS:-}" ] && { [ "$stage" != diagnostic ] || [ "$diagnostic_ga" != 4 ] || [ "$diagnostic_steps" != 60 ]; }; then
    echo 'diagnostic OMP threads require local 60-step GA4 diagnostic' >&2; exit 2
fi
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS="$diagnostic_omp_threads" OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$run/src:/tmp/qwen4-kickoff-megatron" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 || { echo 'cannot disable core dumps for diagnostic run' >&2; exit 2; }
diagnostic_args=()
if [ "$config_relative" = configs/run/flash_next_16gpu_2k_frozen_engram_bucketed.toml ] \
   || [ "$diagnostic_config" = 1 ]; then
    diagnostic_args=(--native-fault-diagnostics)
fi
unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK MASTER_ADDR MASTER_PORT
unset PET_NNODES PET_NODE_RANK PET_WORLD_SIZE PET_MASTER_PORT PET_MASTER_ADDR PET_NPROC_PER_NODE
if [ "$stage" = diagnostic ]; then
    "$control_python" "$activity_dir/node_monitor.py" --node "$node" --output "$activity_dir/memory.jsonl" \
        --stop-file "$activity_dir/memory.stop" --abort-file "$activity_dir/memory.abort.json" \
        --no-checkpoint --skip-gpu-query --local-only > "$activity_dir/memory.log" 2>&1 &
    monitor_pid=$!
    "$control_python" "$run/write_monitor_identity.py" "$node_dir/memory-identity.json" "$monitor_pid" || exit 2
    "$control_python" "$activity_dir/gpu_observer.py" --output "$activity_dir/gpu.jsonl" \
        --stop-file "$activity_dir/gpu.stop" > "$activity_dir/gpu.log" 2>&1 &
    gpu_observer_pid=$!
    monitor_sample="$activity_dir/memory.jsonl"
else
    "$python" "$run/monitor/node_monitor.py" --node "$node" --output "$run/$stage-monitor-node$node.jsonl" \
        --stop-file "$run/$stage-monitor-node$node.stop" --checkpoint-parent "$run" \
        --abort-file "$run/$stage-monitor-node$node.abort.json" --interval-seconds 1 \
        > "$node_dir/monitor.log" 2>&1 &
    monitor_pid=$!
    monitor_sample="$run/$stage-monitor-node$node.jsonl"
fi
for _ in $(seq 1 30); do
    if [ -s "$monitor_sample" ] && { [ "$stage" != diagnostic ] || [ -s "$activity_dir/gpu.jsonl" ]; }; then break; fi
    if ! kill -0 "$monitor_pid" 2>/dev/null; then echo 'monitor exited during startup' >&2; exit 2; fi
    sleep 1
done
if [ ! -s "$monitor_sample" ] || ! kill -0 "$monitor_pid" 2>/dev/null \
   || { [ "$stage" = diagnostic ] && { [ ! -s "$activity_dir/gpu.jsonl" ] || ! kill -0 "$gpu_observer_pid" 2>/dev/null; }; }; then
    echo 'monitor failed to produce an initial sample' >&2
    exit 2
fi
peer=$((1-node))
peer_host=job-7c3019b9-453e-4d8b-8cf6-21aa25efb70a-worker-0
if [ "$node" = 1 ]; then peer_host=$master; fi
peer_port=$((port + 1))
if [ "$port" -eq 65535 ]; then peer_port=$((port - 1)); fi
"$control_python" "$peer_script" --node "$node" --peer-node "$peer" --token "$peer_token" \
    --listen-port "$peer_port" --peer-host "$peer_host" --peer-port "$peer_port" \
    --parent-pid "$$" --ready-file "$peer_ready" \
    --local-activity-file "$local_activity" --peer-activity-file "$peer_activity" > "$peer_log" 2>&1 &
peer_watch_pid=$!
for _ in $(seq 1 370); do
    if [ -f "$peer_ready" ]; then break; fi
    if ! kill -0 "$peer_watch_pid" 2>/dev/null || ! kill -0 "$monitor_pid" 2>/dev/null; then
        echo 'peer or resource monitor failed during authentication' >&2; exit 2
    fi
    sleep 1
done
if [ ! -f "$peer_ready" ] || ! kill -0 "$peer_watch_pid" 2>/dev/null; then
    echo 'peer authentication did not complete' >&2; exit 2
fi
if [ "$stage" = diagnostic ] && { [ -e "$activity_dir/memory.abort.json" ] \
   || ! kill -0 "$monitor_pid" 2>/dev/null || ! kill -0 "$gpu_observer_pid" 2>/dev/null; }; then
    echo 'local resource observers are not healthy before launch' >&2; exit 2
fi
printf '%s\n' "$(date -u +%FT%TZ)" > "$node_dir/started-utc"
if [ "$stage" != diagnostic ]; then echo 'guard candidate supports diagnostic only' >&2; exit 2; fi
"$control_python" "$run/make_guard_config.py" "$activity_dir/guard-config.json" "$node" "$master" "$port" "$run" "$run/$config_relative" "$train_output" "$diagnostic_steps" "$checkpoint" "$proof" || exit 2
"$python" "$run/runtime_guard.py" "$activity_dir" "$activity_dir/guard-config.json" > "$activity_dir/guard.log" 2>&1 &
job_pid=$!
guard_launched=1
"$control_python" "$progress_script" --pid "$job_pid" --train-log "$training_log" \
    --events "$progress_events" --gpu-indices 0,1,2,3,4,5,6,7 \
    --local-activity-file "$local_activity" --peer-activity-file "$peer_activity" \
    > "$progress_log" 2>&1 &
progress_watch_pid=$!
if [ "$stage" = diagnostic ]; then
    proc_start() { local -a fields; read -r -a fields < "/proc/$1/stat" || return 1; printf '%s' "${fields[21]}"; }
    launcher_start=$(proc_start "$$") && job_start=$(proc_start "$job_pid") \
      && monitor_start=$(proc_start "$monitor_pid") && gpu_start=$(proc_start "$gpu_observer_pid") \
      && progress_start=$(proc_start "$progress_watch_pid") || { kill -TERM "$job_pid" 2>/dev/null || true; exit 2; }
    coproc LOCAL_SUPERVISOR { exec "$control_python" "$activity_dir/local_supervisor.py" \
      --watch "memory:$monitor_pid:$monitor_start:$activity_dir/memory.jsonl" \
      --watch "gpu:$gpu_observer_pid:$gpu_start:$activity_dir/gpu.jsonl" \
      --watch "progress:$progress_watch_pid:$progress_start:$progress_events" \
      --target "launcher:$$:$launcher_start" --target "torchrun:$job_pid:$job_start" \
      --abort-file "$activity_dir/memory.abort.json" --stop-file "$activity_dir/supervisor.stop" \
      --log "$activity_dir/supervisor.jsonl" --stale-seconds 30 "${final_supervisor_args[@]}"; }
    supervisor_pid=$LOCAL_SUPERVISOR_PID
    supervisor_fd=${LOCAL_SUPERVISOR[0]}
    if ! IFS= read -r -t 30 -u "$supervisor_fd" supervisor_line || [ "$supervisor_line" != healthy ]; then
        echo 'supervisor did not report initial health' >&2; exit 2
    fi
    for _ in {1..90}; do
        if [ -s "$activity_dir/ranks-ready.json" ]; then break; fi
        if ! kill -0 "$job_pid" 2>/dev/null || ! kill -0 "$supervisor_pid" 2>/dev/null || ! kill -0 "$peer_watch_pid" 2>/dev/null; then
            echo 'guard or observer exited before rank barrier' >&2; exit 2
        fi
        sleep 1
    done
    if [ ! -s "$activity_dir/ranks-ready.json" ]; then echo 'rank registration timeout' >&2; exit 2; fi
    "$control_python" "$run/rank_start_barrier.py" "$node" "$master" "$((port + 5))" "$peer_token" "$run" "$activity_dir" "${QWEN_FLASH_QSA_DENSE_IMPLICIT:-}"         > "$activity_dir/rank-barrier.log" 2>&1 || { echo 'cross-node rank barrier failed' >&2; exit 2; }
    : > "$activity_dir/supervisor.ready"
    read -r uptime_value _ < /proc/uptime
    last_supervisor=${uptime_value%%.*}
fi
peer_dir="$run/$stage-node$peer"
supervision_failed=0
while kill -0 "$job_pid" 2>/dev/null; do
    if [ "$stage" = diagnostic ]; then
        if ! kill -0 "$supervisor_pid" 2>/dev/null; then
            wait "$supervisor_pid"
            supervisor_rc=$?
            supervisor_pid=
            # The supervisor returns zero only after the tracked job exits.
            if [ "$supervisor_rc" -eq 0 ]; then break; fi
            printf '%s\n' 'local supervisor failed' >> "$activity_dir/launcher-events.log"
            supervision_failed=1
            kill -TERM "$job_pid" 2>/dev/null || true
            break
        fi
        if ! kill -0 "$peer_watch_pid" 2>/dev/null; then
            printf '%s\n' 'TCP peer watchdog exited' >> "$activity_dir/launcher-events.log"
            supervision_failed=1
            kill -TERM "$job_pid" 2>/dev/null || true
            break
        fi
        if IFS= read -r -t 3 -u "$supervisor_fd" supervisor_line; then
            if [ "$supervisor_line" != healthy ]; then
                printf '%s\n' 'invalid local supervisor heartbeat' >> "$activity_dir/launcher-events.log"
                supervision_failed=1
                kill -TERM "$job_pid" 2>/dev/null || true
                break
            fi
            read -r uptime_value _ < /proc/uptime
            last_supervisor=${uptime_value%%.*}
        else
            read -r uptime_value _ < /proc/uptime
            if [ $(( ${uptime_value%%.*} - last_supervisor )) -ge 30 ]; then
                printf '%s\n' 'local supervisor heartbeat stale' >> "$activity_dir/launcher-events.log"
                supervision_failed=1
                kill -TERM "$job_pid" 2>/dev/null || true
                break
            fi
        fi
        continue
    fi
    if ! kill -0 "$progress_watch_pid" 2>/dev/null; then
        wait "$progress_watch_pid"
        progress_rc=$?
        progress_watch_pid=
        if [ "$progress_rc" -ne 0 ]; then
            echo 'progress watchdog failed or saw no activity; stopping this launcher' >> "$node_dir/train.log"
            kill -TERM "$job_pid" 2>/dev/null || true
            break
        fi
        # A zero exit means the observed launcher has already exited.
        break
    fi
    if ! kill -0 "$peer_watch_pid" 2>/dev/null; then
        echo 'TCP peer monitor stopped; stopping this launcher' >> "$node_dir/train.log"
        kill -TERM "$job_pid" 2>/dev/null || true
        break
    fi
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
    fi
    sleep 2
done
wait "$job_pid"
rc=$?
job_pid=
# Reap the supervisor even if the guard exited between loop checks. A
# monitor failure is authoritative even when the guard independently exited 0.
if [ "$stage" = diagnostic ]; then
    if [ -n "$supervisor_pid" ]; then
        for _ in {1..35}; do
            if ! kill -0 "$supervisor_pid" 2>/dev/null; then break; fi
            sleep 1
        done
        if kill -0 "$supervisor_pid" 2>/dev/null; then
            printf '%s\n' 'local supervisor did not finish' >> "$activity_dir/launcher-events.log"
            supervision_failed=1
            kill -TERM "$supervisor_pid" 2>/dev/null || true
        fi
        wait "$supervisor_pid" || supervision_failed=1
        supervisor_pid=
    fi
    if [ -z "$peer_watch_pid" ] || ! kill -0 "$peer_watch_pid" 2>/dev/null \
       || [ -e "$activity_dir/memory.abort.json" ]; then
        supervision_failed=1
    fi
    if [ "$supervision_failed" != 0 ]; then rc=1; fi
fi
exit "$rc"
