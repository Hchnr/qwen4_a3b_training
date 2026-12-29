#!/usr/bin/env python3
"""Start/stop a single-rank Nsight capture on local logged step boundaries.

No training process is signaled. Run on the selected rank's node, with its
node-local rank marker and native training log. For the current launcher rank
15 and the iteration log both reside on the worker. Start/stop CLI latency and
profiler overhead make the capture window approximate; inspect the timeline.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time

from flash_next_nsys_rank_exec import proc_start

ITERATION = re.compile(r'iteration\s+(\d+)\s*/\s*(\d+)')


def latest_iteration(path):
    data = path.read_bytes()
    # Do not interpret a partially appended log line as a complete step.
    complete = data[:data.rfind(b'\n') + 1]
    found = list(ITERATION.finditer(complete.decode('utf-8', errors='replace')))
    return int(found[-1].group(1)) if found else 0


def verify_marker(path, *, session, target, nsys):
    if path.is_symlink():
        raise ValueError('marker cannot be a symbolic link')
    row = json.loads(path.read_text())
    if (row.get('schema') != 1 or row.get('session') != session or row.get('target_rank') != target
            or type(row.get('pid')) is not int or type(row.get('start_ticks')) is not int):
        raise ValueError('marker identity mismatch')
    pid = row['pid']
    if proc_start(pid) != row['start_ticks']:
        raise RuntimeError('target PID has exited or been reused')
    exe = Path(f'/proc/{pid}/exe').resolve(strict=True)
    if exe != Path(nsys).resolve(strict=True):
        raise RuntimeError('target rank is not the expected Nsight launcher')
    cmd = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    if ('--session-new=' + session).encode() not in cmd:
        raise RuntimeError('target Nsight command does not own the requested session')
    return row


def wait_for_step(log, expected, *, deadline, poll, verify):
    while True:
        verify()
        step = latest_iteration(log)
        if step >= expected:
            return step
        if time.monotonic() >= deadline:
            raise TimeoutError(f'timed out waiting for iteration {expected}')
        time.sleep(poll)


def wait_for_exec(verify, *, deadline, poll):
    """Marker is fsynced just before exec, so tolerate that narrow race."""
    while True:
        try:
            return verify()
        except RuntimeError as exc:
            if str(exc) != 'target rank is not the expected Nsight launcher':
                raise
            if time.monotonic() >= deadline:
                raise TimeoutError('target never became the Nsight launcher') from exc
            time.sleep(poll)


def run_cli(args, *, timeout):
    t = time.monotonic_ns()
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
        return {'rc': result.returncode, 'elapsed_ns': time.monotonic_ns() - t,
                'stdout': result.stdout[-8000:], 'stderr': result.stderr[-8000:]}
    except subprocess.TimeoutExpired:
        return {'rc': None, 'elapsed_ns': time.monotonic_ns() - t, 'error': 'CLI_TIMEOUT'}


def capture(a):
    if (not re.fullmatch(r'[A-Za-z][A-Za-z0-9_.-]{0,63}', a.session)
            or not 0 <= a.target_rank or not 1 <= a.after_step < a.through_step
            or not 0 < a.poll <= 2 or a.wait_timeout <= 0 or a.capture_timeout <= 0 or a.cli_timeout <= 0):
        raise ValueError('invalid session, target, step window or timeout')
    if (not a.marker.is_absolute() or not a.log.is_absolute() or not a.output.is_absolute()
            or not a.record.is_absolute() or not Path(a.nsys).is_absolute()
            or '%' in str(a.output) or not a.output.parent.is_dir() or not a.record.parent.is_dir()):
        raise ValueError('absolute node-local paths and existing parents are required')
    if a.output.exists() or Path(str(a.output) + '.nsys-rep').exists():
        raise FileExistsError('capture output already exists')
    fd = os.open(a.record, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    started = False
    start_attempted = False
    rc = 1
    with os.fdopen(fd, 'w') as events:
        def record(kind, **data):
            json.dump({'event': kind, 'monotonic_ns': time.monotonic_ns(), **data}, events, allow_nan=False)
            events.write('\n'); events.flush()
        def verify():
            return verify_marker(a.marker, session=a.session, target=a.target_rank, nsys=a.nsys)
        try:
            marker = wait_for_exec(verify, deadline=time.monotonic() + a.wait_timeout, poll=a.poll)
            record('target_verified', rank=a.target_rank, pid=marker['pid'], start_ticks=marker['start_ticks'])
            step = wait_for_step(a.log, a.after_step, deadline=time.monotonic() + a.wait_timeout,
                                 poll=a.poll, verify=verify)
            if step != a.after_step:
                raise RuntimeError(f'missed requested start; observed iteration {step}')
            record('after_step_observed', step=step)
            verify()
            start_attempted = True
            start = run_cli([a.nsys, 'start', '--session=' + a.session, '--sample=none', '--cpuctxsw=none',
                             '--discard-environment=true', '--force-overwrite=false', '--output=' + str(a.output)],
                            timeout=a.cli_timeout)
            record('start_command', **start)
            if start['rc'] != 0:
                raise RuntimeError('Nsight start failed or timed out')
            started = True
            step = latest_iteration(a.log)
            if step >= a.through_step:
                raise RuntimeError(f'capture began too late; observed iteration {step}')
            step = wait_for_step(a.log, a.through_step, deadline=time.monotonic() + a.capture_timeout,
                                 poll=a.poll, verify=verify)
            record('through_step_observed', step=step)
            rc = 0
        except Exception as exc:
            record('capture_error', error_type=type(exc).__name__, message=str(exc))
        finally:
            # A timed-out start may have activated a session. Attempt to stop
            # only this caller-specified, marker-verified unique session.
            if start_attempted:
                stop = run_cli([a.nsys, 'stop', '--session=' + a.session], timeout=a.cli_timeout)
                record('stop_command', **stop)
                if stop['rc'] != 0:
                    rc = 1
                report = Path(str(a.output) + '.nsys-rep')
                if not report.is_file() or report.stat().st_size == 0:
                    record('report_missing_or_empty')
                    rc = 1
            record('capture_finished', status='COMPLETE' if rc == 0 and started else 'INCOMPLETE',
                   note='capture status does not certify the training exit or MFU')
    return rc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session', required=True); p.add_argument('--target-rank', type=int, required=True)
    p.add_argument('--marker', type=Path, required=True); p.add_argument('--log', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True); p.add_argument('--record', type=Path, required=True)
    p.add_argument('--after-step', type=int, required=True); p.add_argument('--through-step', type=int, required=True)
    p.add_argument('--nsys', default='/usr/local/cuda/bin/nsys')
    p.add_argument('--poll', type=float, default=.5); p.add_argument('--wait-timeout', type=float, default=1800)
    p.add_argument('--capture-timeout', type=float, default=180); p.add_argument('--cli-timeout', type=float, default=30)
    raise SystemExit(capture(p.parse_args()))


if __name__ == '__main__':
    main()
