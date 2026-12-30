"""Exercise the real launcher finalizer with independently exiting children."""
import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('flash_next_prepare_perf_snapshot',
                                               ROOT / 'tools/flash_next_prepare_perf_snapshot.py')
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


@pytest.mark.parametrize('scenario,expected', [
    ('clean', 0), ('supervisor-first', 1), ('simultaneous-failure', 1), ('already-reaped-failure', 1),
    ('heartbeat-failure', 1), ('missing-terminal', 1), ('abort', 1), ('child-failure', 7),
    ('gpu-failure-race', 1), ('gpu-early-zero', 1), ('memory-early-zero', 1), ('progress-failure-race', 1),
])
def test_actual_finalizer_never_masks_supervisor_failure(tmp_path, scenario, expected):
    run, activity = tmp_path / 'run', tmp_path / 'activity'
    (run / 'tools').mkdir(parents=True)
    activity.mkdir()
    shutil.copy(ROOT / 'tools/flash_next_terminal_evidence.py', run / 'tools/flash_next_terminal_evidence.py')
    helpers = r'''
proc_start() {
  local line; local -a fields
  IFS= read -r line < "/proc/$1/stat" || return 1
  read -r -a fields <<< "${line##*) }"
  [[ "${fields[0]}" != Z ]] || return 1
  printf '%s' "${fields[19]}"
}
proc_identity_alive() {
  local current; current=$(proc_start "$1") || return 1
  [[ "$current" = "$2" ]] && kill -0 "$1" 2>/dev/null
}
'''
    setup = r'''
set -u -o pipefail
run=$1; activity_dir=$2; scenario=$3; stage=diagnostic
supervisor_failed=0; supervisor_reaped=0; supervisor_rc=255
supervisor_delay=.3; child_delay=.1; supervisor_code=0; child_code=0
case "$scenario" in
  supervisor-first) supervisor_delay=.1; child_delay=.3; supervisor_code=1 ;;
  simultaneous-failure) supervisor_delay=.2; child_delay=.2; supervisor_code=1 ;;
  already-reaped-failure) supervisor_delay=.1; child_delay=.3; supervisor_code=1 ;;
  heartbeat-failure) supervisor_failed=1 ;;
  child-failure) child_code=7 ;;
esac
if [ "$scenario" = abort ]; then printf '{}' > "$activity_dir/memory.abort.json"; fi
(
  if [ "$scenario" = gpu-failure-race ]; then sleep .1; exit 7; fi
  if [ "$scenario" = gpu-early-zero ]; then sleep .05; exit 0; fi
  while [ ! -e "$activity_dir/gpu.stop" ]; do sleep .05; done
  exit 0
) &
gpu_observer_pid=$!; gpu_start=$(proc_start "$gpu_observer_pid") || exit 2
(
  if [ "$scenario" = memory-early-zero ]; then sleep .05; exit 0; fi
  while [ ! -e "$activity_dir/memory.stop" ]; do sleep .05; done
  exit 0
) &
monitor_pid=$!; monitor_start=$(proc_start "$monitor_pid") || exit 2
(
  if [ "$scenario" = progress-failure-race ]; then
    sleep .1; printf '%s\n' '{"status":"OBSERVATION_UNAVAILABLE"}' > "$activity_dir/progress.jsonl"; exit 2
  fi
  while [ ! -e "$activity_dir/job-done" ]; do sleep .05; done
  printf '%s\n' '{"status":"TARGET_EXITED"}' > "$activity_dir/progress.jsonl"
  exit 0
) &
progress_watch_pid=$!; progress_start=$(proc_start "$progress_watch_pid") || exit 2
(
  sleep "$supervisor_delay"
  if [ "$supervisor_code" -ne 0 ]; then
    printf '%s\n' '{"reason":"gpu samples stale"}' > "$activity_dir/supervisor.jsonl"
  elif [ "$scenario" = missing-terminal ]; then
    printf '%s\n' '{"status":"healthy"}' > "$activity_dir/supervisor.jsonl"
  else
    printf '%s\n' '{"status":"torchrun-exited"}' > "$activity_dir/supervisor.jsonl"
  fi
  exit "$supervisor_code"
) &
supervisor_pid=$!; supervisor_start=$(proc_start "$supervisor_pid") || exit 2
(sleep "$child_delay"; : > "$activity_dir/job-done"; exit "$child_code") &
job_pid=$!
if [ "$scenario" = already-reaped-failure ]; then
    wait "$supervisor_pid"; supervisor_rc=$?; supervisor_reaped=1; supervisor_pid=
fi
'''
    script = tmp_path / 'finalizer.sh'
    script.write_text('#!/usr/bin/env bash\n' + helpers + setup + prep.STRICT_FINISH)
    result = subprocess.run(['bash', str(script), str(run), str(activity), scenario],
                            capture_output=True, text=True, timeout=8)
    assert result.returncode == expected, (result.stdout, result.stderr)
    assert (activity / 'torchrun-wrapper.exit').read_text().strip() == ('7' if scenario == 'child-failure' else '0')
