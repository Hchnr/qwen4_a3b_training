#!/usr/bin/env python3
"""Experimental GPU sampler with bounded, nonblocking nvidia-smi reaping.

Missing or stale GPU samples during training remain a failure; this module does
not implement a training-completion exception or relax the independent guard.
"""
import argparse
import json
import math
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path


class GPUHealth:
    def __init__(self, grace_seconds):
        self.grace_ns = int(grace_seconds * 1e9)
        self.since = None

    def check(self, gpus, now):
        valid = (isinstance(gpus, list) and len(gpus) == 8
                 and all(isinstance(x, dict) and type(x.get('index')) is int
                         and type(x.get('memory_used_mib')) is int
                         and type(x.get('memory_total_mib')) is int
                         and type(x.get('utilization_percent')) is int
                         and isinstance(x.get('uuid'), str) and bool(x['uuid'])
                         and x['memory_total_mib'] > 0
                         and 0 <= x['memory_used_mib'] <= x['memory_total_mib']
                         and 0 <= x['utilization_percent'] <= 100 for x in gpus)
                 and {x['index'] for x in gpus} == set(range(8)))
        if valid:
            self.since = None
            return False
        if self.since is None:
            self.since = now
        return now - self.since >= self.grace_ns


class GPUQuery:
    """At most one child; `poll` and cleanup never synchronously wait for it."""
    def __init__(self, query_timeout=5.0, command=None):
        self.query_timeout = query_timeout
        self.command = command or ['nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu',
                                   '--format=csv,noheader,nounits']
        self.proc = self.pidfd = self.output = self.started = None
        self.cancelled = False
        self.permanent_failure = None

    def _signal(self):
        if self.proc is None or self.proc.poll() is not None or self.cancelled:
            return
        self.cancelled = True
        try:
            if self.pidfd is None:
                self.proc.kill()  # our live, unreaped direct child
            else:
                signal.pidfd_send_signal(self.pidfd, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def _clear(self):
        if self.pidfd is not None:
            os.close(self.pidfd)
        if self.output is not None:
            self.output.close()
        self.proc = self.pidfd = self.output = self.started = None
        self.cancelled = False

    def sample(self, now):
        if self.permanent_failure is not None:
            return {'error': self.permanent_failure}
        if self.proc is None:
            try:
                self.output = tempfile.TemporaryFile(mode='w+t', encoding='utf-8')
                self.proc = subprocess.Popen(self.command, stdin=subprocess.DEVNULL, stdout=self.output,
                                             stderr=subprocess.DEVNULL, start_new_session=True)
                self.pidfd = os.pidfd_open(self.proc.pid, 0)
                self.started = now
                return {'error': 'GPU query pending'}
            except OSError as exc:
                # Never launch replacements after setup failure: a killed
                # kernel-blocked direct child may remain unreaped.
                self.permanent_failure = f'GPU query launch failed: {type(exc).__name__}'
                self._signal()
                return {'error': self.permanent_failure}
        rc = self.proc.poll()  # WNOHANG even for a kernel D-state child.
        age = (now - self.started) / 1e9
        if rc is None:
            if age >= self.query_timeout:
                self._signal()
                return {'error': 'GPU query timed out; child not yet reaped'}
            return {'error': 'GPU query pending'}
        if self.cancelled or age > self.query_timeout:
            self._clear()
            return {'error': 'GPU query result timed out'}
        if rc != 0:
            self._clear()
            return {'error': f'GPU query exited {rc}'}
        try:
            if os.fstat(self.output.fileno()).st_size > 65536:
                raise ValueError('oversized GPU query output')
            self.output.seek(0)
            rows = []
            for line in self.output.read().splitlines():
                index, uuid, used, total, util = (x.strip() for x in line.split(','))
                rows.append(dict(index=int(index), uuid=uuid, memory_used_mib=int(used),
                                 memory_total_mib=int(total), utilization_percent=int(util)))
        except (OSError, ValueError) as exc:
            self._clear()
            return {'error': f'invalid GPU query result: {type(exc).__name__}'}
        self._clear()
        return rows

    def close(self):
        self._signal()
        # A D-state nvidia-smi may not exit after SIGKILL until its kernel wait
        # ends. Do not call wait(), communicate(), or spawn a replacement here.
        self._clear()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stop-file', type=Path, required=True)
    p.add_argument('--interval-seconds', type=float, default=2)
    p.add_argument('--error-grace-seconds', type=float, default=10)
    p.add_argument('--query-timeout-seconds', type=float, default=5)
    args = p.parse_args()
    if (not all(math.isfinite(x) for x in (args.interval_seconds, args.error_grace_seconds, args.query_timeout_seconds))
            or args.interval_seconds <= 0 or args.error_grace_seconds < 0 or args.query_timeout_seconds <= 0):
        p.error('invalid interval, grace, or query timeout')
    if args.stop_file.exists():
        p.error('stop file already exists')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    health, query = GPUHealth(args.error_grace_seconds), GPUQuery(args.query_timeout_seconds)
    try:
        with args.output.open('x', buffering=1) as out:
            while True:
                now = time.monotonic_ns()
                gpus = query.sample(now)
                failed = health.check(gpus, now)
                query_state = {'pid': query.proc.pid if query.proc is not None else None,
                               'started_monotonic_ns': query.started, 'cancelled': query.cancelled}
                out.write(json.dumps({'wall_time_ns': time.time_ns(), 'monotonic_ns': now, 'gpus': gpus,
                                      'query': query_state,
                                      'status': 'failed' if failed else 'observing'}) + '\n')
                if failed:
                    return 1
                if args.stop_file.exists():
                    return 0
                time.sleep(max(0, args.interval_seconds - (time.monotonic_ns() - now) / 1e9))
    finally:
        query.close()


if __name__ == '__main__':
    def _terminate(_signum, _frame):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, _terminate)
    raise SystemExit(main())
