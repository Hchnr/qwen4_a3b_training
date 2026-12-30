"""Bounded, private one-process Action58 eight-source-rank audit supervisor."""
import ctypes
import json
import os
from pathlib import Path
import resource
import select
import signal
import subprocess
import tempfile
import time

import psutil

if __package__:
    from .stage4_subreaper_guard import _children, _signal_adopted
else:
    from stage4_subreaper_guard import _children, _signal_adopted


class SafeProgress:
    """Strict event order, safe schemas, and per-stage watchdog deadlines."""
    def __init__(self, started):
        self.phase, self.started, self.completed = 'init', started, 0
        self.metrics, self.result = [], None
        self.milp_used, self.milp_elapsed_ns = False, None

    def feed(self, value, now):
        if type(value) is not dict or type(value.get('event')) is not str:
            raise ValueError('invalid event')
        stamp = value.get('stamp_ns')
        if type(stamp) is not int or stamp < 1 or stamp / 1e9 > now + 1 or stamp / 1e9 < self.started:
            raise ValueError('invalid event time')
        event_time = stamp / 1e9
        if self.expired(event_time):
            raise ValueError('event exceeded its stage limit')
        value = {key: item for key, item in value.items() if key != 'stamp_ns'}
        event = value['event']
        if event == 'startup' and set(value) == {'event'} and self.phase == 'init':
            self.phase = 'startup'
        elif event == 'source_started' and set(value) == {'event', 'source_rank'} and self.phase in ('startup', 'source_done'):
            if type(value['source_rank']) is not int or value['source_rank'] != self.completed or self.completed >= 8:
                raise ValueError('source order mismatch')
            self.phase = 'source'
        elif event == 'source_done' and set(value) == {'event', 'source_rank', 'elapsed_ns', 'peak_process_rss_bytes'} and self.phase == 'source':
            if (type(value['source_rank']) is not int or value['source_rank'] != self.completed
                    or type(value['elapsed_ns']) is not int or not 0 <= value['elapsed_ns'] <= 180 * 10**9
                    or type(value['peak_process_rss_bytes']) is not int
                    or not 0 <= value['peak_process_rss_bytes'] <= 8 << 30):
                raise ValueError('source metrics invalid')
            self.metrics.append({'source_rank': self.completed, 'elapsed_ns': value['elapsed_ns'],
                                 'peak_process_rss_bytes': value['peak_process_rss_bytes']})
            self.completed += 1
            self.phase = 'source_done'
        elif event == 'plan_started' and set(value) == {'event'} and self.phase == 'source_done' and self.completed == 8:
            self.phase = 'plan'
        elif event == 'milp_started' and set(value) == {'event'} and self.phase == 'plan':
            self.milp_used = True
            self.phase = 'milp'
        elif event == 'milp_done' and set(value) == {'event', 'elapsed_ns'} and self.phase == 'milp':
            if type(value['elapsed_ns']) is not int or not 0 <= value['elapsed_ns'] <= 25 * 10**9:
                raise ValueError('solver metrics invalid')
            self.milp_elapsed_ns = value['elapsed_ns']
            self.phase = 'plan'
        elif event == 'plan_done' and set(value) == {'event'} and self.phase == 'plan':
            self.phase = 'plan_done'
        elif event == 'validate_started' and set(value) == {'event'} and self.phase == 'plan_done':
            self.phase = 'validate'
        elif event == 'validate_done' and set(value) == {'event'} and self.phase == 'validate':
            self.phase = 'validate_done'
        elif event == 'result' and set(value) == {'event', 'result'}:
            result = value['result']
            common = {'status': 'PASS', 'source_rank_count': 8, 'source_packs': 32, 'aprime_packs': 32,
                      'b_packs': 24, 'complete_occurrence_coverage': True, 'rank_order_preserved': True,
                      'actual_tensor_hashes_verified': True, 'no_truncation_verified': True,
                      'loss_counts_match': True, 'fetch_cache_enabled': True,
                      'gpu_used': False, 'model_weights_loaded': False, 'mfu': None}
            passed = (type(result) is dict and self.phase == 'validate_done' and set(result) == set(common) | {'preparation_elapsed_ns'}
                      and all(type(result[k]) is type(v) and result[k] == v for k, v in common.items())
                      and type(result['preparation_elapsed_ns']) is int and 0 < result['preparation_elapsed_ns'] <= 1200 * 10**9)
            phases = {'startup', 'imports', 'configuration', 'source_provider', 'preparation', 'source_started',
                      'source_done', 'plan_started', 'milp_started', 'milp_done', 'plan_done', 'validate_started', 'validate_done', 'runtime_cleanup'}
            errors = {'ValueError', 'RuntimeError', 'MemoryError', 'ModuleNotFoundError', 'OSError',
                      'TimeoutError', 'AssertionError', 'TypeError', 'FreshPlanIssue', 'MilpPlanUnknown', 'OtherError'}
            plan_codes = {'capture_envelope', 'capture_identity', 'source_envelope', 'source_identity',
                'sample_geometry', 'source_geometry', 'target_geometry', 'target_coverage', 'target_order',
                'plan_envelope', 'geometry_infeasible', 'search_exhausted', 'search_timeout', 'search_configuration',
                'resource_budget', 'source_timeout', 'source_capture', 'event_delivery', 'preparation_internal',
                'solver_unavailable', 'candidate_budget', 'solver_timeout_or_unproven', 'solver_failure',
                'invalid_solution', 'solver_configuration', 'solver_child_uninterruptible', 'solver_version_mismatch',
                'not_available'}
            failed = (type(result) is dict and set(result) == {'status', 'phase', 'error_code', 'error_type', 'plan_code',
                       'gpu_used', 'model_weights_loaded', 'mfu'} and result.get('status') == 'INCOMPLETE'
                      and result.get('phase') in phases and result.get('error_code') == result.get('phase') + '_failed'
                      and result.get('error_type') in errors and result.get('plan_code') in plan_codes
                      and result.get('gpu_used') is False
                      and result.get('model_weights_loaded') is False and result.get('mfu') is None)
            if not (passed or failed):
                raise ValueError('unsafe result')
            self.result, self.phase = result, 'result'
        else:
            raise ValueError('unsafe or out-of-order event')
        self.started = event_time

    def expired(self, now):
        limits = {'init': 300, 'startup': 300, 'source': 180, 'source_done': 60,
                  'plan': 60, 'milp': 25, 'plan_done': 60, 'validate': 300, 'validate_done': 60}
        return self.phase in limits and now - self.started > limits[self.phase]


def process_tree_usage(processes):
    active = [process for process in processes if process.is_running()]
    return (sum(process.memory_info().rss for process in active),
            sum(process.io_counters().read_bytes for process in active))


def resource_fault(rss, physical_read, elapsed, progress, now):
    if rss > 8 << 30:
        return 'rss_limit'
    if physical_read > 12 << 30:
        return 'physical_read_limit'
    if elapsed > 1200:
        return 'total_time_limit'
    if progress.expired(now):
        return 'stage_time_limit'
    return None


def _terminate(child):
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
            return False
    return True


def _enable_subreaper():
    if _children():
        raise RuntimeError('audit supervisor must not own other children')
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'cannot enable child subreaper')


def _drain_owned_children(max_seconds=15):
    """Only reap or signal direct children adopted by this dedicated supervisor."""
    deadline = time.monotonic() + max_seconds
    signalled, reaped = set(), 0
    while time.monotonic() < deadline:
        while True:
            try:
                pid, _ = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return True, len(signalled), reaped
            if pid == 0:
                break
            reaped += 1
        for pid in _children():
            if pid not in signalled and _signal_adopted(pid):
                signalled.add(pid)
        time.sleep(0.05)
    return False, len(signalled), reaped


def main():
    root = Path(__file__).resolve().parents[1]
    python = '/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python'
    work = Path(tempfile.mkdtemp(prefix='flash-fresh-node0-', dir='/tmp'))
    os.chmod(work, 0o700)
    for name in ('tmp', 'hf', 'xdg'):
        (work / name).mkdir(mode=0o700)
    read_fd, write_fd = os.pipe()
    os.set_blocking(read_fd, False)
    env = os.environ.copy()
    env.update({'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1', 'TOKENIZERS_PARALLELISM': 'false',
                'PYTHONDONTWRITEBYTECODE': '1', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                'TMPDIR': str(work / 'tmp'), 'HF_HOME': str(work / 'hf'), 'XDG_CACHE_HOME': str(work / 'xdg'),
                'TORCHINDUCTOR_CACHE_DIR': str(work / 'tmp'), 'TRITON_CACHE_DIR': str(work / 'tmp'),
                'HF_HUB_DISABLE_TELEMETRY': '1',
                'PYTHONPATH': str(root) + ':' + str(root / 'src') + ':/tmp/qwen4-kickoff-megatron',
                'FRESH_NODE_RESULT_FD': str(write_fd)})
    def limits():
        resource.setrlimit(resource.RLIMIT_AS, (48 << 30, 48 << 30))
        os.umask(0o077)
    started = time.monotonic()
    _enable_subreaper()
    child = subprocess.Popen([python, str(root / 'tools/flash_next_stage4_fresh_node_probe.py')],
        cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True, pass_fds=(write_fd,), preexec_fn=limits)
    os.close(write_fd)
    progress = SafeProgress(started)
    buf, reason, max_rss, max_read = b'', None, 0, 0
    while True:
        try:
            ready, _, _ = select.select([read_fd], [], [], 0.5)
            if ready:
                data = os.read(read_fd, 65536)
                buf += data
                if len(buf) > 65536:
                    raise ValueError('event size')
                while b'\n' in buf:
                    line, buf = buf.split(b'\n', 1)
                    progress.feed(json.loads(line), time.monotonic())
        except Exception:
            reason = 'invalid_event'
        if child.poll() is not None:
            if time.monotonic() - started > 1200:
                reason = 'total_time_limit'
            break
        try:
            proc = psutil.Process(child.pid)
            processes = [proc, *proc.children(recursive=True)]
            rss, read = process_tree_usage(processes)
            max_rss, max_read = max(max_rss, rss), max(max_read, read)
            fault = resource_fault(rss, read, time.monotonic() - started, progress, time.monotonic())
            if fault is not None:
                reason = fault
        except (psutil.NoSuchProcess, ProcessLookupError):
            pass
        except Exception:
            reason = 'resource_monitor_failed'
        if reason:
            if not _terminate(child):
                reason = 'child_uninterruptible'
            break
    os.close(read_fd)
    tree_empty, adopted_signalled, adopted_reaped = _drain_owned_children()
    if not tree_empty or adopted_signalled or adopted_reaped:
        reason = reason or 'unexpected_descendant'
    valid = reason is None and tree_empty and child.returncode == 0 and progress.result is not None and progress.result.get('status') == 'PASS'
    report = {'status': 'PASS' if valid else 'INCOMPLETE', 'reason': reason, 'exit_code': child.poll(),
              'elapsed_seconds': round(time.monotonic() - started, 2), 'peak_process_tree_rss_bytes': max_rss,
              'max_process_tree_physical_read_bytes': max_read, 'completed_source_ranks': progress.completed,
              'source_metrics': progress.metrics, 'result': progress.result,
              'cleanup': {'tree_empty_echild': tree_empty, 'adopted_signalled': adopted_signalled,
                          'adopted_reaped': adopted_reaped},
              'solver': {'used': progress.milp_used, 'elapsed_ns': progress.milp_elapsed_ns,
                         'scipy_version': '1.16.3' if progress.milp_elapsed_ns is not None else None},
              'scope': 'one CPU process, eight source ranks; no model training or MFU'}
    fd = os.open(work / 'status.json', os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as stream:
        json.dump(report, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': report['status'], 'reason': reason, 'exit_code': child.poll(),
                      'completed_source_ranks': progress.completed, 'local_status': str(work / 'status.json')}))
    return 0 if valid else 1


if __name__ == '__main__':
    raise SystemExit(main())
