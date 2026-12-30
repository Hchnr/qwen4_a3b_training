"""Single CPU Action58 capture, private tmp and external resource guard."""
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import tempfile
import time

import psutil


def sanitize_result(raw):
    try:
        candidate = json.loads(raw)
        common_pass = {'status': 'PASS', 'source_packs': 4, 'source_rank_count': 1,
                       'no_truncation_verified': True, 'real_refetch_and_pack_verified': True,
                       'gpu_used': False, 'model_weights_loaded': False, 'mfu': None}
        pass_yes = {**common_pass, 'candidate_packs': 3, 'single_rank_three_pack_feasible': True,
                    'loss_counts_match': True}
        pass_no = {**common_pass, 'candidate_packs': 0, 'single_rank_three_pack_feasible': False,
                   'loss_counts_match': None}
        expected_failure_keys = {'status', 'phase', 'error_code', 'error_type', 'source_binding_passed',
                                 'source_capture_passed', 'gpu_used', 'model_weights_loaded', 'mfu'}
        phases = {'startup', 'imports', 'configuration', 'source_provider', 'source_binding',
                  'source_capture', 'three_pack_partition', 'rebuild_baseline', 'rebuild_candidate',
                  'loss_comparison', 'runtime_cleanup'}
        valid_failure = (type(candidate) is dict and set(candidate) == expected_failure_keys
            and candidate.get('status') == 'INCOMPLETE' and candidate.get('gpu_used') is False
            and candidate.get('model_weights_loaded') is False and candidate.get('mfu') is None
            and candidate.get('phase') in phases
            and candidate.get('error_code') == candidate.get('phase') + '_failed'
            and type(candidate.get('source_binding_passed')) is bool
            and type(candidate.get('source_capture_passed')) is bool
            and candidate.get('error_type') in {'ValueError', 'RuntimeError', 'MemoryError',
                 'ModuleNotFoundError', 'OSError', 'TimeoutError', 'AssertionError', 'TypeError', 'OtherError'})
        if candidate == pass_yes or candidate == pass_no or valid_failure:
            return candidate
    except Exception:
        return None
    return None


def main():
    root = Path(__file__).resolve().parents[1]
    python = '/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python'
    work = Path(tempfile.mkdtemp(prefix='flash-fresh-rank0-', dir='/tmp'))
    os.chmod(work, 0o700)
    for name in ('tmp', 'hf', 'xdg'):
        (work / name).mkdir(mode=0o700)
    read_fd, write_fd = os.pipe()
    env = os.environ.copy()
    env.update({'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1', 'TOKENIZERS_PARALLELISM': 'false',
                'PYTHONDONTWRITEBYTECODE': '1', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                'TMPDIR': str(work / 'tmp'), 'HF_HOME': str(work / 'hf'), 'XDG_CACHE_HOME': str(work / 'xdg'),
                'TORCHINDUCTOR_CACHE_DIR': str(work / 'tmp'), 'TRITON_CACHE_DIR': str(work / 'tmp'),
                'HF_HUB_DISABLE_TELEMETRY': '1',
                'PYTHONPATH': str(root) + ':' + str(root / 'src') + ':/tmp/qwen4-kickoff-megatron',
                'FRESH_PROBE_RESULT_FD': str(write_fd)})
    def limits():
        resource.setrlimit(resource.RLIMIT_AS, (48 << 30, 48 << 30))
        os.umask(0o077)
    child = subprocess.Popen([python, str(root / 'tools/flash_next_stage4_fresh_single_probe.py')],
        cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True, pass_fds=(write_fd,), preexec_fn=limits)
    os.close(write_fd)
    start = time.monotonic()
    max_rss = max_read = 0
    reason = None
    while child.poll() is None:
        try:
            root_process = psutil.Process(child.pid)
            processes = [root_process, *root_process.children(recursive=True)]
            rss = sum(process.memory_info().rss for process in processes if process.is_running())
            read = sum(process.io_counters().read_bytes for process in processes if process.is_running())
            max_rss, max_read = max(max_rss, rss), max(max_read, read)
            if rss > 8 << 30:
                reason = 'rss_limit'
            elif read > 8 << 30:
                reason = 'physical_read_limit'
            elif time.monotonic() - start > 480:
                reason = 'time_limit'
        except (psutil.NoSuchProcess, ProcessLookupError):
            pass
        except Exception:
            reason = 'resource_monitor_failed'
        if reason:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    reason = 'child_uninterruptible'
            break
        time.sleep(1)
    elapsed = time.monotonic() - start
    result = None
    if child.poll() is not None:
        try:
            raw = os.read(read_fd, 4096)
            result = sanitize_result(raw)
        except Exception:
            pass
    os.close(read_fd)
    success = reason is None and child.returncode == 0 and result is not None and result.get('status') == 'PASS'
    report = {'status': 'PASS' if success else 'INCOMPLETE', 'reason': reason, 'exit_code': child.poll(),
              'elapsed_seconds': round(time.monotonic() - start, 2), 'peak_process_tree_rss_bytes': max_rss,
              'max_process_tree_physical_read_bytes': max_read, 'result': result,
              'scope': 'one real source rank; simulated DP16; CPU only; no model training or MFU'}
    fd = os.open(work / 'status.json', os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as stream:
        json.dump(report, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': report['status'], 'reason': reason, 'exit_code': child.poll(),
                      'elapsed_seconds': report['elapsed_seconds'], 'local_status': str(work / 'status.json')}))
    return 0 if success else 1


if __name__ == '__main__':
    raise SystemExit(main())
