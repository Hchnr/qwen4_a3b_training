"""Short isolated 2-GPU research probe; caller holds per-GPU locks throughout."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from stage4_subreaper_guard import _run_subreaped


def vote_start(path):
    try:
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:  # a rank may be appending the last line
                continue
            if row.get('event') == 'before_vote' and type(row.get('monotonic_ns')) is int:
                return row['monotonic_ns']
    except OSError:
        pass
    return None


def deadline_check(path):
    started = vote_start(path)
    if started is not None and time.monotonic_ns() - started >= 12_000_000_000:
        raise TimeoutError('12-second application deadline exceeded')


def watchdog_contract(code, cleanup, log, started_ns, finished_ns):
    """Preregistered fatal-watchdog result, never supervisor-forced cleanup."""
    timeout = re.search(r'\[Rank 0\] Watchdog caught collective operation timeout:.*?'
                        r'Timeout\(ms\)=8000\).*?ran for (\d+) milliseconds', log)
    root_rank = re.search(r'rank\s*:\s*0\s*\(local_rank:', log)
    rank_abort = re.search(r'exitcode\s*:\s*-6\b', log)
    elapsed = None if started_ns is None else (finished_ns - started_ns) / 1e9
    valid = (code != 0 and not cleanup['health_abort'] and not cleanup['timed_out']
             and not cleanup['interrupted'] and cleanup['tree_empty_echild']
             and cleanup['adopted_children_signalled'] == 0 and elapsed is not None
             and 0 <= elapsed <= 12 and timeout is not None
             and 8000 <= int(timeout.group(1)) <= 9000 and root_rank and rank_abort)
    return bool(valid), elapsed


def gpu_snapshot():
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used',
                                      '--format=csv,noheader,nounits'], text=True)
    entries = {}
    for row in output.splitlines():
        index, uuid, used = (x.strip() for x in row.split(','))
        entries[int(index)] = (uuid, int(used))
    active = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid',
                                      '--format=csv,noheader'], text=True).splitlines()
    active = set(x.strip() for x in active if x.strip())
    return entries, active


def main():
    root = Path(__file__).resolve().parents[1]
    result_dir = Path(os.environ['STAGE4_SUPERVISOR_OUT'])
    if result_dir.exists() or result_dir.parent != Path('/tmp'):
        raise ValueError('output must be a new immediate /tmp child')
    result_dir.mkdir(mode=0o700)
    gpus, active = gpu_snapshot()
    if any(i not in gpus or gpus[i][1] >= 50 or gpus[i][0] in active for i in (2, 3)):
        raise RuntimeError('selected GPUs are not idle')
    base_env = {k: v for k, v in os.environ.items()
                if not k.startswith(('RANK', 'WORLD', 'LOCAL', 'GROUP', 'MASTER', 'TORCHELASTIC_',
                                     'TORCH_NCCL_', 'NCCL_'))}
    base_env.update({'CUDA_VISIBLE_DEVICES': '2,3', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                     'OPENBLAS_NUM_THREADS': '1', 'PYTHONPATH': str(root / 'src') + ':' + str(root),
                     'PYTHONDONTWRITEBYTECODE': '1', 'TORCH_NCCL_ASYNC_ERROR_HANDLING': '1'})
    timeout_profile = os.environ.get('STAGE4_TIMEOUT_PROFILE', 'baseline')
    if timeout_profile not in ('baseline', 'blocking', 'fast_async'):
        raise ValueError('invalid timeout profile')
    run_modes = os.environ.get('STAGE4_RUN_MODES', 'all')
    if run_modes not in ('all', 'timeout'):
        raise ValueError('invalid run mode')
    modes = ('normal', 'stage_error', 'commit_error', 'peer_timeout') if run_modes == 'all' else ('peer_timeout',)
    outcomes = {}
    for mode in modes:
        mode_dir = result_dir / mode
        mode_dir.mkdir(mode=0o700)
        env = {**base_env, 'STAGE4_TEST_MODE': mode, 'STAGE4_TEST_OUT': str(mode_dir)}
        if mode == 'peer_timeout' and timeout_profile == 'blocking':
            # Only this isolated experiment changes these settings; no production defaults change.
            env.update({'TORCH_NCCL_BLOCKING_WAIT': '1', 'TORCH_NCCL_DUMP_ON_TIMEOUT': '0'})
        if mode == 'peer_timeout' and timeout_profile == 'fast_async':
            env['TORCH_NCCL_WAIT_TIMEOUT_DUMP_MILSEC'] = '0'
        command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
                   '--nproc-per-node=2', '--max-restarts=0',
                   str(root / 'tests/contract/stage4_nccl_two_gpu_probe.py')]
        progress_path = mode_dir / 'progress0.jsonl'
        healthcheck = (lambda: deadline_check(progress_path)) if timeout_profile == 'fast_async' else None
        code, cleanup = _run_subreaped(command, env, mode_dir / 'launcher.log', 30 if healthcheck else 50,
                                      grace_seconds=2, drain_seconds=10, healthcheck=healthcheck)
        finished_ns = time.monotonic_ns()
        rank = {}
        for i in range(2):
            try:
                rank[str(i)] = json.loads((mode_dir / f'rank{i}.json').read_text())
            except (OSError, ValueError):
                rank[str(i)] = None
        valid_cleanup = bool(cleanup.get('tree_empty_echild'))
        if mode == 'normal':
            valid = code == 0 and all(r and r.get('status') == 'pass' for r in rank.values())
        elif mode in ('stage_error', 'commit_error'):
            valid = code == 0 and all(r and r.get('status') == 'expected_failure' for r in rank.values())
        elif timeout_profile == 'fast_async':
            valid, elapsed = watchdog_contract(code, cleanup, (mode_dir / 'launcher.log').read_text(),
                                               vote_start(progress_path), finished_ns)
        else:
            valid = (code == 0 and rank['0'] is not None and rank['0'].get('closed') is True
                     and rank['0'].get('error') not in (None, 'peer_did_not_vote')
                     and rank['1'] is not None and rank['1'].get('closed') is True)
        outcomes[mode] = {'exit_code': code, 'tree_empty_echild': valid_cleanup,
                          'cleanup': cleanup,
                          'vote_to_echild_seconds': elapsed if mode == 'peer_timeout' and timeout_profile == 'fast_async' else None,
                          'torch_nccl_env': {k: v for k, v in env.items() if k.startswith('TORCH_NCCL_')},
                          'rank': rank, 'passed': bool(valid and valid_cleanup)}
        print(json.dumps({'mode': mode, 'passed': outcomes[mode]['passed'],
                          'exit_code': code, 'tree_empty_echild': valid_cleanup}), flush=True)
        if not valid_cleanup:
            break
    gpus, active = gpu_snapshot()
    after_idle = all(i in gpus and gpus[i][1] < 50 and gpus[i][0] not in active for i in (2, 3))
    result = {'scope': 'two-rank synthetic NCCL data transaction, no model/checkpoint/MFU',
              'timeout_profile': timeout_profile, 'run_modes': run_modes,
              'outcomes': outcomes, 'after_idle': after_idle}
    (result_dir / 'summary.json').write_text(json.dumps(result, sort_keys=True) + '\n')
    return 0 if after_idle and len(outcomes) == len(modes) and all(x['passed'] for x in outcomes.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
