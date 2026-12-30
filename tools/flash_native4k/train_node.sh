#!/usr/bin/env bash
# One node of a two-node Flash-Next run. The caller owns admission and sidecars.
set -u -o pipefail
# BEGIN PROCESS IDENTITY HELPERS
proc_identity_read() {
    local line
    local -a fields
    { IFS= read -r line < "/proc/$1/stat"; } 2>/dev/null || return 1
    [[ "$line" == *") "* ]] || return 1
    read -r -a fields <<< "${line##*) }"
    (( ${#fields[@]} >= 20 )) || return 1
    [[ "${fields[19]}" =~ ^[0-9]+$ ]] || return 1
    printf '%s %s\n' "${fields[0]}" "${fields[19]}"
}
proc_start() {
    local state start
    read -r state start < <(proc_identity_read "$1") || return 1
    [[ "$state" != Z && "$state" != X && "$state" != x ]] || return 1
    printf '%s' "$start"
}
proc_identity_alive() {
    local state start
    read -r state start < <(proc_identity_read "$1") || return 1
    [[ "$state" != Z && "$state" != X && "$state" != x && "$start" == "$2" ]] || return 1
    kill -0 "$1" 2>/dev/null
}
# END PROCESS IDENTITY HELPERS
if [ "$#" -lt 6 ] || [ "$#" -gt 9 ]; then
    echo "usage: $0 RUN_DIR NODE(0|1) STAGE(fresh|resume|diagnostic) PORT CHECKPOINT PROOF [CONFIG_RELATIVE TOKEN [DIAGNOSTIC_STEPS]]" >&2
    exit 2
fi
run=$1 node=$2 stage=$3 port=$4 checkpoint=$5 proof=$6
config_relative=${7:-configs/run/flash_next_16gpu_2k_frozen_engram.toml}
peer_token=${8:-}
diagnostic_steps=${9:-}
if [ -n "${PYTHONOPTIMIZE:-}" ]; then
    echo 'b759 GA2 requires Python assertions enabled' >&2; exit 2
fi
if [ "$config_relative" != configs/run/flash_next_16gpu_native4k_ga2_diagnostic.toml ]; then
    echo 'b759 GA2 launcher accepts only the explicit native 4K GA2 configuration' >&2; exit 2
fi
if [ -n "${PYTORCH_CUDA_ALLOC_CONF:-}" ] || [ -n "${PYTORCH_ALLOC_CONF:-}" ]; then
    echo 'allocator diagnostic requires default CUDA allocator configuration' >&2; exit 2
fi
if [ "${FLASH_ALLOCATOR_BOUNDARY_MODE:-}" != reclaim ]; then
    echo 'allocator diagnostic requires reclaim mode' >&2; exit 2
fi
if [ -z "${FLASH_ALLOCATOR_OUTPUT:-}" ] || [ ! -d "$FLASH_ALLOCATOR_OUTPUT" ]; then
    echo 'allocator diagnostic requires an existing node-local evidence directory' >&2; exit 2
fi
if [ "${QWEN_FLASH_HEAD_RECOMPUTE:-}" != 1 ] || [ "${QWEN_FLASH_CE_CHUNK_TOKENS:-}" != 64 ] || [ "${QWEN_FLASH_MFU_INTERVAL:-}" != 1 ]; then
    echo 'head-recompute 4K diagnostic requires HEAD_RECOMPUTE=1, CE_CHUNK_TOKENS=64 and MFU_INTERVAL=1' >&2; exit 2
fi
if [ -n "${QWEN_FLASH_QSA_DENSE_IMPLICIT:-}" ] || [ -n "${FLA_TILELANG:-}" ]; then
    echo 'head-recompute 4K diagnostic rejects unbound runtime options' >&2; exit 2
fi
if [ "$stage" != diagnostic ] || { [ "$diagnostic_steps" != 12 ] && [ "$diagnostic_steps" != 60 ]; } || [ "${FLASH_PERF_TEARDOWN:-0}" != 1 ] || [ -z "${FLASH_PERF_OUTPUT:-}" ] || [ ! -d "$FLASH_PERF_OUTPUT/teardown" ]; then
    echo 'teardown wrapper requires the explicit 12- or 60-step node-local diagnostic' >&2; exit 2
fi
if [ "$diagnostic_steps" = 12 ]; then
    if [ "${QWEN_FLASH_MFU_WINDOW+x}" = x ] || [ "${QWEN_FLASH_MFU_SESSION+x}" = x ]; then
        echo '12-step diagnostic forbids an MFU window' >&2; exit 2
    fi
else
    if [ "${QWEN_FLASH_MFU_WINDOW:-}" != '10:59' ] || [ -z "${QWEN_FLASH_B759_SESSION:-}" ] \
       || [ "${QWEN_FLASH_MFU_SESSION:-}" != "$QWEN_FLASH_B759_SESSION" ]; then
        echo '60-step diagnostic requires MFU window 10:59 and the bound session' >&2; exit 2
    fi
fi
if [ "$diagnostic_steps" = 12 ]; then expected_probe_first=9; expected_probe_last=11
else expected_probe_first=60; expected_probe_last=60; fi
if [ "${FLASH_PERF_FIRST:-}" != "$expected_probe_first" ] || [ "${FLASH_PERF_LAST:-}" != "$expected_probe_last" ] || [ "${FLASH_PERF_NVTX:-0}" != 0 ]; then
    echo 'b759 GA2 requires the bound host probe window without NVTX' >&2; exit 2
fi
case "$config_relative" in configs/run/*.toml) ;; *) echo 'invalid snapshot config path' >&2; exit 2 ;; esac
case "/$config_relative/" in *'/../'*|*'/./'*) echo 'unsafe config path' >&2; exit 2 ;; esac
case "$node:$stage" in 0:fresh|1:fresh|0:resume|1:resume|0:diagnostic|1:diagnostic) ;; *) exit 2 ;; esac
diagnostic_config=0
diagnostic_ga=0
diagnostic_native4k=0
case "$config_relative" in
    configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_diagnostic.toml) diagnostic_config=1; diagnostic_ga=1 ;;
    configs/run/flash_next_16gpu_native4k_ga1_diagnostic.toml) diagnostic_config=1; diagnostic_ga=1; diagnostic_native4k=1 ;;
    configs/run/flash_next_16gpu_native4k_ga2_diagnostic.toml) diagnostic_config=1; diagnostic_ga=2; diagnostic_native4k=2 ;;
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
case "$run" in /tmp/*) ;; *) echo 'b759 GA2 requires a node-local /tmp bundle' >&2; exit 2 ;; esac
if [ "${FLASH_PERF_OUTPUT:-}" != "$(dirname "$run")/perf-output" ] \
   || [ "${FLASH_ALLOCATOR_OUTPUT:-}" != "${FLASH_PERF_OUTPUT:-}/allocator" ] \
   || [ "$(realpath -e "$FLASH_PERF_OUTPUT" 2>/dev/null)" != "$FLASH_PERF_OUTPUT" ] \
   || [ "$(realpath -e "$FLASH_ALLOCATOR_OUTPUT" 2>/dev/null)" != "$FLASH_ALLOCATOR_OUTPUT" ]; then
    echo 'b759 GA2 requires canonical node-local telemetry directories' >&2; exit 2
fi
/usr/bin/python3 - "$FLASH_PERF_OUTPUT" <<'PY' || exit 2
import os,stat,sys
from pathlib import Path
root=Path(sys.argv[1])
for path in (root,root/'allocator',root/'teardown'):
    info=path.lstat()
    if path.is_symlink() or not stat.S_ISDIR(info.st_mode) or info.st_uid!=os.geteuid() or info.st_mode&0o077:
        raise SystemExit('b759 GA2 telemetry directories must be private, owned and nonsymlink')
for path in (root/'allocator',root/'teardown'):
    if any(path.iterdir()):raise SystemExit('b759 GA2 telemetry directories must be fresh')
PY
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
supervisor_failed=0
supervisor_reaped=0
supervisor_rc=255
activity_dir=
local_output_parent=
finish() {
    rc=$?
    trap - EXIT INT TERM HUP
    if [ -n "$job_pid" ]; then kill -TERM "$job_pid" 2>/dev/null || true; fi
    if [ "$stage" = diagnostic ] && [ -n "$activity_dir" ]; then
        : > "$activity_dir/supervisor.stop"
        : > "$activity_dir/memory.stop"
        : > "$activity_dir/gpu.stop"
    fi
    if [ -n "$progress_watch_pid" ]; then kill -TERM "$progress_watch_pid" 2>/dev/null || true; wait "$progress_watch_pid" 2>/dev/null || true; fi
    if [ -n "$peer_watch_pid" ]; then kill -TERM "$peer_watch_pid" 2>/dev/null || true; wait "$peer_watch_pid" 2>/dev/null || true; fi
    if [ -n "$supervisor_pid" ]; then kill -TERM "$supervisor_pid" 2>/dev/null || true; wait "$supervisor_pid" 2>/dev/null || true; fi
    if [ -n "$gpu_observer_pid" ]; then kill -TERM "$gpu_observer_pid" 2>/dev/null || true; wait "$gpu_observer_pid" 2>/dev/null || true; fi
    if [ -n "$monitor_pid" ]; then
        if [ "$stage" != diagnostic ]; then touch "$run/$stage-monitor-node$node.stop"; fi
        kill -TERM "$monitor_pid" 2>/dev/null || true
        wait "$monitor_pid" 2>/dev/null || true
    fi
    if [ -n "$job_pid" ]; then wait "$job_pid" 2>/dev/null || true; fi
    if [ -n "$activity_dir" ]; then
        if [ "$stage" = diagnostic ]; then
            # Preserve node-local evidence; collect it after the launcher exits.
            :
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
if [[ ! "${QWEN_FLASH_B759_MANIFEST_SHA256:-}" =~ ^[0-9a-f]{64}$ ]] \
   || [[ ! "${QWEN_FLASH_B759_PROOF_SHA256:-}" =~ ^[0-9a-f]{64}$ ]] \
   || [ "$(sha256sum source.sha256 | cut -d ' ' -f 1)" != "$QWEN_FLASH_B759_MANIFEST_SHA256" ] \
   || [ "$(sha256sum "$proof" | cut -d ' ' -f 1)" != "$QWEN_FLASH_B759_PROOF_SHA256" ]; then
    echo 'b759 GA2 requires the bound source manifest and proof SHA256' >&2; exit 2
fi
sha256sum -c source.sha256 > "$node_dir/source-check.log" 2>&1 || exit 2
if ! grep -Fqx -- "$(sha256sum "$config_relative")" source.sha256; then
    echo 'selected config is not bound by source manifest' >&2
    exit 2
fi
# Native 4K requires a separate, fresh WORLD16 2K/4K data audit. The old
# GA4 data gate is tied to a different configuration and is not reused.
if [ "$stage" = diagnostic ] && [ "$diagnostic_native4k" = 1 ]; then
    if [ ! -f "$run/native4k_admission.py" ] \
       || ! grep -Fqx -- "$(sha256sum native4k_admission.py)" source.sha256 \
       || [ -z "${QWEN_FLASH_NATIVE4K_AUDIT_ROOT:-}" ] \
       || [[ ! "${QWEN_FLASH_NATIVE4K_SOURCE_SHA256:-}" =~ ^[0-9a-f]{64}$ ]] \
       || [[ ! "${QWEN_FLASH_NATIVE4K_REFERENCE_NODE0_SHA256:-}" =~ ^[0-9a-f]{64}$ ]] \
       || [[ ! "${QWEN_FLASH_NATIVE4K_REFERENCE_NODE1_SHA256:-}" =~ ^[0-9a-f]{64}$ ]] \
       || [[ ! "${QWEN_FLASH_NATIVE4K_CANDIDATE_NODE0_SHA256:-}" =~ ^[0-9a-f]{64}$ ]] \
       || [[ ! "${QWEN_FLASH_NATIVE4K_CANDIDATE_NODE1_SHA256:-}" =~ ^[0-9a-f]{64}$ ]]; then
        echo 'native4k requires pinned fresh source and four node data manifests' >&2
        exit 2
    fi
    /usr/bin/python3 "$run/native4k_admission.py" --audit-root "$QWEN_FLASH_NATIVE4K_AUDIT_ROOT" \
       --target-root "$run" --source-sha256 "$QWEN_FLASH_NATIVE4K_SOURCE_SHA256" \
       --reference-node0-sha256 "$QWEN_FLASH_NATIVE4K_REFERENCE_NODE0_SHA256" \
       --reference-node1-sha256 "$QWEN_FLASH_NATIVE4K_REFERENCE_NODE1_SHA256" \
       --candidate-node0-sha256 "$QWEN_FLASH_NATIVE4K_CANDIDATE_NODE0_SHA256" \
       --candidate-node1-sha256 "$QWEN_FLASH_NATIVE4K_CANDIDATE_NODE1_SHA256" \
       > "$node_dir/native4k-data-admission.json" || { echo 'native4k data evidence gate failed' >&2; exit 2; }
fi
if [ "$stage" = diagnostic ] && [ "$diagnostic_native4k" = 2 ]; then
    if [ -z "${QWEN_FLASH_B759_SESSION:-}" ] || [ "${QWEN_FLASH_AUDIT_SESSION:-}" != "$QWEN_FLASH_B759_SESSION" ] \
       || [ -z "${QWEN_FLASH_AUDIT_NOT_BEFORE_UTC:-}" ]; then
        echo 'native4k GA2 requires the same fresh audit/run session and creation time' >&2; exit 2
    fi
    for required in ga2_admission.py ga2_preflight_gate.py native4k_admission.py proof-check.py \
        tools/flash_next_perf_probe.py tools/allocator_boundary.py tools/allocator_patch_pinned.py \
        tools/flash_next_headce_preflight.py \
        tools/flash_next_teardown_guard.py tools/flash_next_teardown_supervisor.py \
        tools/flash_next_overlap_gpu_observer.py tools/flash_next_terminal_evidence.py \
        tools/flash_next_subreap_diagnostic.py tools/flash_next_diagnostic_subreaper.py \
        tools/flash_next_preflight_admission.py tools/flash_next_ga2_window.py \
        tools/flash_next_ga2_acceptance.py; do
        if [ ! -f "$run/$required" ] || ! grep -Fqx -- "$(sha256sum "$required")" source.sha256; then
            echo "missing source-bound GA2/runtime tool: $required" >&2; exit 2
        fi
    done
/usr/bin/python3 - "$PPID" "$run" "$node" "$port" "$checkpoint" "$proof" "$config_relative" "$peer_token" "$diagnostic_steps" <<'PY' || exit 2
import os,sys
from pathlib import Path
parent=int(sys.argv[1]);run,node,port,checkpoint,proof,config,token,steps=sys.argv[2:]
parts=Path(f'/proc/{parent}/cmdline').read_bytes().rstrip(b'\0').split(b'\0')
args=[os.fsdecode(x) for x in parts]
tool=str(Path(run)/'tools/flash_next_subreap_diagnostic.py')
expected=['/bin/bash',str(Path(run)/'train_node.sh'),run,node,'diagnostic',port,checkpoint,proof,config,token,steps]
if (len(args)<3 or args[1]!=tool or '--' not in args
        or args[args.index('--')+1:]!=expected):
    raise SystemExit('native4k GA2 requires the bound node-local subreaper parent')
PY
    if [ -z "${QWEN_FLASH_GA2_AUDIT_ROOT:-}" ] \
       || [[ ! "${QWEN_FLASH_GA2_SOURCE_SHA256:-}" =~ ^[0-9a-f]{64}$ ]] \
       || [[ ! "${QWEN_FLASH_GA2_GA1_NODE0_SHA256:-}" =~ ^[0-9a-f]{64}$ ]] \
       || [[ ! "${QWEN_FLASH_GA2_GA1_NODE1_SHA256:-}" =~ ^[0-9a-f]{64}$ ]] \
       || [[ ! "${QWEN_FLASH_GA2_GA2_NODE0_SHA256:-}" =~ ^[0-9a-f]{64}$ ]] \
       || [[ ! "${QWEN_FLASH_GA2_GA2_NODE1_SHA256:-}" =~ ^[0-9a-f]{64}$ ]]; then
        echo 'native4k GA2 requires pinned source and four GA1/GA2 node manifests' >&2; exit 2
    fi
    /usr/bin/python3 "$run/ga2_admission.py" --audit-root "$QWEN_FLASH_GA2_AUDIT_ROOT" \
        --target-root "$run" --source-sha256 "$QWEN_FLASH_GA2_SOURCE_SHA256" \
        --audit-session "$QWEN_FLASH_B759_SESSION" --audit-not-before-utc "$QWEN_FLASH_AUDIT_NOT_BEFORE_UTC" \
        --ga1-node0-sha256 "$QWEN_FLASH_GA2_GA1_NODE0_SHA256" \
        --ga1-node1-sha256 "$QWEN_FLASH_GA2_GA1_NODE1_SHA256" \
        --ga2-node0-sha256 "$QWEN_FLASH_GA2_GA2_NODE0_SHA256" \
        --ga2-node1-sha256 "$QWEN_FLASH_GA2_GA2_NODE1_SHA256" \
        > "$node_dir/native4k-ga2-data-admission.json" || { echo 'native4k GA2 data gate failed' >&2; exit 2; }
    if [ -z "${QWEN_FLASH_B759_PREFLIGHT0:-}" ] || [ -z "${QWEN_FLASH_B759_PREFLIGHT1:-}" ] \
       || [[ ! "${QWEN_FLASH_B759_PREFLIGHT0_SHA256:-}" =~ ^[0-9a-f]{64}$ ]] \
       || [[ ! "${QWEN_FLASH_B759_PREFLIGHT1_SHA256:-}" =~ ^[0-9a-f]{64}$ ]] \
       || [ -z "${QWEN_FLASH_B759_SESSION:-}" ]; then
        echo 'native4k GA2 requires two bound fresh preflights and a unique session' >&2; exit 2
    fi
    probe_sha=$(sha256sum tools/flash_next_perf_probe.py); probe_sha=${probe_sha%% *}
    preflight_sha=$(sha256sum tools/flash_next_headce_preflight.py); preflight_sha=${preflight_sha%% *}
    /usr/bin/python3 "$run/ga2_preflight_gate.py" \
        --node "$node" --steps "$diagnostic_steps" \
        --preflight0 "$QWEN_FLASH_B759_PREFLIGHT0" --preflight1 "$QWEN_FLASH_B759_PREFLIGHT1" \
        --preflight0-sha256 "$QWEN_FLASH_B759_PREFLIGHT0_SHA256" \
        --preflight1-sha256 "$QWEN_FLASH_B759_PREFLIGHT1_SHA256" \
        --run "$run" --checkpoint "$checkpoint" --training-python "$python" --session "$QWEN_FLASH_B759_SESSION" \
        --audit-not-before-utc "$QWEN_FLASH_AUDIT_NOT_BEFORE_UTC" \
        --probe-sha256 "$probe_sha" --preflight-sha256 "$preflight_sha" \
        --source-sha256 "$QWEN_FLASH_B759_MANIFEST_SHA256" --proof-sha256 "$QWEN_FLASH_B759_PROOF_SHA256" \
        --audit-sha256 "$QWEN_FLASH_GA2_SOURCE_SHA256" \
        --ga1-node0-sha256 "$QWEN_FLASH_GA2_GA1_NODE0_SHA256" \
        --ga1-node1-sha256 "$QWEN_FLASH_GA2_GA1_NODE1_SHA256" \
        --ga2-node0-sha256 "$QWEN_FLASH_GA2_GA2_NODE0_SHA256" \
        --ga2-node1-sha256 "$QWEN_FLASH_GA2_GA2_NODE1_SHA256" \
        > "$node_dir/native4k-ga2-preflight-admission.json" || { echo 'native4k GA2 preflight gate failed' >&2; exit 2; }
    PYTHONPATH="$run/src:/tmp/qwen4-kickoff-megatron" CUDA_VISIBLE_DEVICES='' \
       OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       "$python" "$run/proof-check.py" --config "$run/$config_relative" \
       --init "$checkpoint" --proof "$proof" --ga 2 --steps "$diagnostic_steps" \
       > "$node_dir/native4k-ga2-proof.log" 2>&1 || { echo 'native4k GA2 import proof/recipe failed' >&2; exit 2; }
fi
if [ "$stage" = diagnostic ] && [ "$diagnostic_ga" -gt 1 ] && [ "$diagnostic_native4k" != 2 ]; then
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
    local_output_parent="/tmp/flash-no-save-${token_digest:0:24}"
    mkdir -m 700 "$local_output_parent" || { echo 'node-local output already exists' >&2; exit 2; }
    train_output="$local_output_parent/training"
    train_args+=(--diagnostic-local-output)
    cp "$run/monitor/node_monitor.py" "$run/monitor/gpu_observer.py" "$run/monitor/local_supervisor.py" \
       "$run/peer_watch.py" "$run/progress_watch.py" \
       "$run/tools/flash_next_teardown_guard.py" "$run/tools/flash_next_teardown_supervisor.py" "$run/tools/flash_next_overlap_gpu_observer.py" "$activity_dir/" || exit 2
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
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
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
    "$control_python" "$activity_dir/flash_next_overlap_gpu_observer.py" --collision-events "$activity_dir/gpu-collision.json" --output "$activity_dir/gpu.jsonl" \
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
peer_watch_start=$(proc_start "$peer_watch_pid") || { echo 'peer identity unavailable' >&2; exit 2; }
for _ in $(seq 1 370); do
    if [ -f "$peer_ready" ]; then break; fi
    if ! proc_identity_alive "$peer_watch_pid" "$peer_watch_start" || ! kill -0 "$monitor_pid" 2>/dev/null; then
        echo 'peer or resource monitor failed during authentication' >&2; exit 2
    fi
    sleep 1
done
if [ ! -f "$peer_ready" ] || ! proc_identity_alive "$peer_watch_pid" "$peer_watch_start"; then
    echo 'peer authentication did not complete' >&2; exit 2
fi
if [ "$stage" = diagnostic ] && { [ -e "$activity_dir/memory.abort.json" ] \
   || ! kill -0 "$monitor_pid" 2>/dev/null || ! kill -0 "$gpu_observer_pid" 2>/dev/null; }; then
    echo 'local resource observers are not healthy before launch' >&2; exit 2
fi
printf '%s\n' "$(date -u +%FT%TZ)" > "$node_dir/started-utc"
timeout --kill-after=60s 48h "$python" -m torch.distributed.run --nnodes=2 --nproc-per-node=8 \
    --node-rank="$node" --master-addr="$master" --master-port="$port" --max-restarts=0 \
    "$run/tools/flash_next_perf_probe.py" --config "$run/$config_relative" \
    --out "$train_output" "${diagnostic_args[@]}" "${train_args[@]}" > "$training_log" 2>&1 &
job_pid=$!
"$control_python" "$progress_script" --pid "$job_pid" --train-log "$training_log" \
    --events "$progress_events" --gpu-indices 0,1,2,3,4,5,6,7 \
    --local-activity-file "$local_activity" --peer-activity-file "$peer_activity" \
    > "$progress_log" 2>&1 &
progress_watch_pid=$!
if [ "$stage" = diagnostic ]; then
    launcher_start=$(proc_start "$$") && job_start=$(proc_start "$job_pid") \
      && monitor_start=$(proc_start "$monitor_pid") && gpu_start=$(proc_start "$gpu_observer_pid") \
      && progress_start=$(proc_start "$progress_watch_pid") || { kill -TERM "$job_pid" 2>/dev/null || true; exit 2; }
    coproc LOCAL_SUPERVISOR { exec "$control_python" "$activity_dir/flash_next_teardown_supervisor.py" \
      --completion-dir "$FLASH_PERF_OUTPUT/teardown" --trace-dir "$train_output/trace" \
      --node "$node" --final-step "$diagnostic_steps" --teardown-grace-seconds 120 \
      --teardown-events "$activity_dir/teardown-grace.jsonl" \
      --watch "memory:$monitor_pid:$monitor_start:$activity_dir/memory.jsonl" \
      --watch "gpu:$gpu_observer_pid:$gpu_start:$activity_dir/gpu.jsonl" \
      --watch "progress:$progress_watch_pid:$progress_start:$progress_events" \
      --target "launcher:$$:$launcher_start" --target "torchrun:$job_pid:$job_start" \
      --abort-file "$activity_dir/memory.abort.json" --stop-file "$activity_dir/supervisor.stop" \
      --log "$activity_dir/supervisor.jsonl" --stale-seconds 30; }
    supervisor_pid=$LOCAL_SUPERVISOR_PID
    supervisor_start=$(proc_start "$supervisor_pid") || { kill -TERM "$job_pid" 2>/dev/null || true; exit 2; }
    supervisor_fd=${LOCAL_SUPERVISOR[0]}
    read -r uptime_value _ < /proc/uptime
    last_supervisor=${uptime_value%%.*}
fi
peer_dir="$run/$stage-node$peer"
while kill -0 "$job_pid" 2>/dev/null; do
    if [ "$stage" = diagnostic ]; then
        if ! kill -0 "$supervisor_pid" 2>/dev/null; then
            wait "$supervisor_pid"
            supervisor_rc=$?
            supervisor_reaped=1
            supervisor_pid=
            # The supervisor returns zero only after the tracked job exits.
            if [ "$supervisor_rc" -eq 0 ]; then break; fi
            supervisor_failed=1
            printf '%s\n' 'local supervisor failed' >> "$activity_dir/launcher-events.log"
            kill -TERM "$job_pid" 2>/dev/null || true
            break
        fi
        if ! proc_identity_alive "$peer_watch_pid" "$peer_watch_start"; then
            supervisor_failed=1
            printf '%s\n' 'TCP peer watchdog exited' >> "$activity_dir/launcher-events.log"
            kill -TERM "$job_pid" 2>/dev/null || true
            break
        fi
        if IFS= read -r -t 3 -u "$supervisor_fd" supervisor_line; then
            if [ "$supervisor_line" != healthy ]; then
                supervisor_failed=1
                printf '%s\n' 'invalid local supervisor heartbeat' >> "$activity_dir/launcher-events.log"
                kill -TERM "$job_pid" 2>/dev/null || true
                break
            fi
            read -r uptime_value _ < /proc/uptime
            last_supervisor=${uptime_value%%.*}
        else
            read -r uptime_value _ < /proc/uptime
            if [ $(( ${uptime_value%%.*} - last_supervisor )) -ge 30 ]; then
                supervisor_failed=1
                printf '%s\n' 'local supervisor heartbeat stale' >> "$activity_dir/launcher-events.log"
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
    if ! proc_identity_alive "$peer_watch_pid" "$peer_watch_start"; then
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
if [ "$stage" = diagnostic ]; then
    printf '%s\n' "$rc" > "$activity_dir/torchrun-wrapper.exit" || exit 1
    if [ "$supervisor_reaped" -eq 0 ]; then
        deadline=$((SECONDS + 30))
        while proc_identity_alive "$supervisor_pid" "$supervisor_start" && [ "$SECONDS" -lt "$deadline" ]; do
            sleep 1
        done
        if proc_identity_alive "$supervisor_pid" "$supervisor_start"; then
            supervisor_failed=1
            printf '%s\n' 'supervisor failed to finish after torchrun exit' >> "$activity_dir/launcher-events.log"
            kill -TERM "$supervisor_pid" 2>/dev/null || true
            deadline=$((SECONDS + 5))
            while proc_identity_alive "$supervisor_pid" "$supervisor_start" && [ "$SECONDS" -lt "$deadline" ]; do
                sleep 1
            done
            if proc_identity_alive "$supervisor_pid" "$supervisor_start"; then
                kill -KILL "$supervisor_pid" 2>/dev/null || true
            fi
        fi
        if proc_identity_alive "$supervisor_pid" "$supervisor_start"; then
            # Do not block forever on an uninterruptible child; the outer
            # subreaper must report whether it could drain the process tree.
            supervisor_rc=124
        else
            wait "$supervisor_pid"
            supervisor_rc=$?
        fi
        supervisor_reaped=1
        supervisor_pid=
    fi
    printf '%s\n' "$supervisor_rc" > "$activity_dir/supervisor.exit" || exit 1
    memory_stop_state=already-exited
    if proc_identity_alive "$monitor_pid" "$monitor_start"; then
        if (set -C; : > "$activity_dir/memory.stop") 2>/dev/null; then
            memory_stop_state=requested
        else
            memory_stop_state=stop-file-failed
        fi
    fi
    gpu_stop_state=already-exited
    if proc_identity_alive "$gpu_observer_pid" "$gpu_start"; then
        if (set -C; : > "$activity_dir/gpu.stop") 2>/dev/null; then
            gpu_stop_state=requested
        else
            gpu_stop_state=stop-file-failed
        fi
    fi
    deadline=$((SECONDS + 15))
    while proc_identity_alive "$gpu_observer_pid" "$gpu_start" && [ "$SECONDS" -lt "$deadline" ]; do
        sleep 1
    done
    if proc_identity_alive "$gpu_observer_pid" "$gpu_start"; then
        # The outer subreaper will handle this child without signalling a PID
        # that could be recycled; the run cannot be accepted as successful.
        gpu_exit=124
        gpu_stop_state=timeout
    else
        wait "$gpu_observer_pid"
        gpu_exit=$?
    fi
    gpu_observer_pid=
    printf '%s\n' "$gpu_exit" > "$activity_dir/gpu-observer.exit" || exit 1
    printf '%s\n' "$gpu_stop_state" > "$activity_dir/gpu-observer.stop" || exit 1
    deadline=$((SECONDS + 15))
    while proc_identity_alive "$monitor_pid" "$monitor_start" && [ "$SECONDS" -lt "$deadline" ]; do
        sleep 1
    done
    if proc_identity_alive "$monitor_pid" "$monitor_start"; then
        memory_exit=124
        memory_stop_state=timeout
    else
        wait "$monitor_pid"
        memory_exit=$?
    fi
    monitor_pid=
    printf '%s\n' "$memory_exit" > "$activity_dir/memory-observer.exit" || exit 1
    printf '%s\n' "$memory_stop_state" > "$activity_dir/memory-observer.stop" || exit 1
    deadline=$((SECONDS + 25))
    while proc_identity_alive "$progress_watch_pid" "$progress_start" && [ "$SECONDS" -lt "$deadline" ]; do
        sleep 1
    done
    if proc_identity_alive "$progress_watch_pid" "$progress_start"; then
        progress_exit=124
    else
        wait "$progress_watch_pid"
        progress_exit=$?
    fi
    progress_watch_pid=
    printf '%s\n' "$progress_exit" > "$activity_dir/progress-observer.exit" || exit 1
    /usr/bin/python3 "$run/tools/flash_next_terminal_evidence.py" --activity "$activity_dir" \
        --supervisor-exit "$supervisor_rc" --child-exit "$rc" > "$activity_dir/terminal-validation.json" || supervisor_failed=1
    if [ "$supervisor_failed" -ne 0 ] && [ "$rc" -eq 0 ]; then rc=1; fi
fi
exit "$rc"
