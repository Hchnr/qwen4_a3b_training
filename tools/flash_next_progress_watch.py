#!/usr/bin/env python3
"""Watch a specific local process tree for *observable* activity, not correctness.

Exit 0 means the monitored process exited (its success is unknown); 1 means a
fully observable tree had no qualifying activity for the timeout; 2 means the
monitor could not determine progress. The monitored process is never signalled;
only an owned, isolated GPU-query helper may be terminated during cleanup.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def proc_stat(pid):
    try:
        raw = Path(f'/proc/{pid}/stat').read_text()
        close = raw.rfind(')')
        fields = raw[close + 2:].split()
        if close < 0 or len(fields) < 20:
            raise ValueError('malformed proc stat')
        return {'pid': pid, 'state': fields[0], 'ppid': int(fields[1]), 'start_ticks': int(fields[19])}
    except (FileNotFoundError, ProcessLookupError):
        return None


def process_tree(root):
    """Read only descendants discovered through the target's own task children."""
    root_stat = proc_stat(root)
    if root_stat is None or root_stat['state'] == 'Z':
        return None, {}, []
    pending, result, errors = [root_stat], {}, []
    while pending:
        entry = pending.pop()
        pid = entry['pid']
        identity = (pid, entry['start_ticks'])
        if identity in result:
            continue
        try:
            raw = Path(f'/proc/{pid}/io').read_text().splitlines()
            values = {k: int(v) for k, v in (line.split(':', 1) for line in raw)}
            # read_bytes also counts block-backed mmap page faults, which do
            # not necessarily change read(2)'s rchar. Retain both families.
            io = {key: values[key] for key in ('rchar', 'wchar', 'read_bytes', 'write_bytes')}
            if any(value < 0 for value in io.values()):
                raise ValueError('negative process IO counter')
        except (OSError, ValueError, KeyError) as exc:
            if proc_stat(pid) is None:
                continue
            io = None
            errors.append(f'pid {pid} io unavailable: {type(exc).__name__}')
        result[identity] = io
        try:
            tasks = list(Path(f'/proc/{pid}/task').iterdir())
        except FileNotFoundError:
            continue
        except OSError as exc:
            errors.append(f'pid {pid} tasks unavailable: {type(exc).__name__}')
            continue
        for task in tasks:
            try:
                children = (task / 'children').read_text().split()
            except FileNotFoundError:
                continue
            except OSError as exc:
                errors.append(f'pid {pid} children unavailable: {type(exc).__name__}')
                continue
            for child in children:
                candidate = proc_stat(int(child))
                if candidate and candidate['ppid'] == pid and candidate['state'] != 'Z':
                    pending.append(candidate)
    return (root_stat['pid'], root_stat['start_ticks']), result, errors


def file_snapshot(path):
    if path is None:
        return None, None
    try:
        stat = path.stat()
        if not path.is_file():
            return None, 'not a regular file'
        return (stat.st_dev, stat.st_ino, stat.st_size), None
    except FileNotFoundError:
        return None, None
    except OSError as exc:
        return None, type(exc).__name__


def checkpoint_snapshot(root):
    """Do not follow symlinks; caller must opt in only for node-exclusive paths."""
    if root is None:
        return {}, None
    files, pending = {}, [root]
    try:
        while pending:
            directory = pending.pop()
            try:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        if entry.is_dir(follow_symlinks=False):
                            pending.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            st = entry.stat(follow_symlinks=False)
                            files[(st.st_dev, st.st_ino)] = st.st_size
            except FileNotFoundError:
                continue
        return files, None
    except OSError as exc:
        return {}, type(exc).__name__


def gpu_snapshot(indices, pids):
    """GPU-wide utilization counts only when all compute owners are in our tree."""
    if not indices:
        return [], None
    try:
        def query(*args):
            return subprocess.run(['nvidia-smi', *args], check=True, capture_output=True, text=True,
                                  timeout=10).stdout
        gpu_text = query('--query-gpu=index,uuid,utilization.gpu', '--format=csv,noheader,nounits')
        app_text = query('--query-compute-apps=pid,gpu_uuid', '--format=csv,noheader,nounits')
        owners = {}
        for line in app_text.splitlines():
            pid, uuid = (part.strip() for part in line.split(',', 1))
            owners.setdefault(uuid, set()).add(int(pid))
        selected = []
        for line in gpu_text.splitlines():
            idx, uuid, utilization = (part.strip() for part in line.split(',', 2))
            index = int(idx)
            if index not in indices:
                continue
            gpu_owners = owners.get(uuid, set())
            selected.append({'index': index, 'uuid': uuid, 'utilization_percent': int(utilization),
                             'own_pids': sorted(gpu_owners & pids),
                             'shared': bool(gpu_owners - pids)})
        if {x['index'] for x in selected} != set(indices):
            raise ValueError('requested GPU missing')
        return selected, None
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return [], type(exc).__name__


class AsyncGPUSampler:
    """One isolated, nonblocking GPU query; never replay a cached sample.

    GPU query failure is an observation gap.  This process is the progress
    watcher only: the separate strict GPU and memory monitors remain required.
    """
    def __init__(self, indices, *, max_age=30.0, query_deadline=25.0, command_factory=None):
        self.indices = tuple(indices)
        self.max_age = max_age
        self.query_deadline = query_deadline
        self.command_factory = command_factory or self._command
        self.proc = None
        self.output = None
        self.started = None
        self.identities = None
        self.terminating = False

    @staticmethod
    def _command(indices, pids):
        payload = json.dumps({'indices': list(indices), 'pids': sorted(pids)}, separators=(',', ':'))
        return [sys.executable, str(Path(__file__).resolve()), '--gpu-query-worker', payload]

    def _signal_owned_group(self, sig):
        if self.proc is None or self.proc.poll() is not None:
            return
        try:
            if os.getpgid(self.proc.pid) != self.proc.pid:
                raise RuntimeError('GPU query no longer owns its process group')
            os.killpg(self.proc.pid, sig)
        except ProcessLookupError:
            pass

    def _cleanup_completed(self):
        if self.output is not None:
            self.output.close()
        self.proc = self.output = self.started = self.identities = None
        self.terminating = False

    def sample(self, identities):
        import signal
        if not self.indices:
            return [], None
        identities = frozenset(identities)
        now = time.monotonic()
        gpu, error = [], 'GPU query pending'
        if self.proc is not None:
            rc = self.proc.poll()
            age = now - self.started
            if rc is None:
                if age >= self.query_deadline:
                    if not self.terminating:
                        self._signal_owned_group(signal.SIGTERM)
                        self.terminating = True
                    else:
                        self._signal_owned_group(signal.SIGKILL)
                    error = 'GPU query timed out'
                return [], error
            if self.terminating:
                error = 'GPU query timed out'
            elif rc != 0:
                error = f'GPU query worker exited {rc}'
            elif age > self.max_age:
                error = 'GPU query result too old'
            elif self.identities != identities:
                error = 'GPU query process identities changed'
            else:
                self.output.seek(0)
                try:
                    result = json.load(self.output)
                    gpu, error = result['gpu'], result['error']
                    if not isinstance(gpu, list) or not (error is None or isinstance(error, str)):
                        raise ValueError('invalid worker result')
                except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                    gpu, error = [], 'invalid GPU query worker result'
            self._cleanup_completed()
        try:
            self.output = tempfile.TemporaryFile(mode='w+t', encoding='utf-8')
            self.proc = subprocess.Popen(self.command_factory(self.indices, {x[0] for x in identities}),
                stdin=subprocess.DEVNULL, stdout=self.output, stderr=subprocess.DEVNULL, start_new_session=True)
            self.started, self.identities = time.monotonic(), identities
        except (OSError, ValueError) as exc:
            self._cleanup_completed()
            return gpu, error or f'GPU query launch failed: {type(exc).__name__}'
        return gpu, error

    def close(self):
        import signal
        if self.proc is None:
            return
        if self.proc.poll() is None:
            self._signal_owned_group(signal.SIGTERM)
            try:
                self.proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self._signal_owned_group(signal.SIGKILL)
                try:
                    self.proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    # Kernel-uninterruptible children may survive SIGKILL; the
                    # launcher must not wait indefinitely during its cleanup.
                    pass
        self._cleanup_completed()


def _gpu_query_worker(payload):
    # Keep the owned group leader alive during TERM so cleanup can safely
    # escalate against the same group even if a query child ignores TERM.
    import signal
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    request = json.loads(payload)
    if (not isinstance(request, dict) or set(request) != {'indices', 'pids'}
            or not isinstance(request['indices'], list) or not isinstance(request['pids'], list)
            or any(type(x) is not int or x < 0 for x in request['indices'])
            or any(type(x) is not int or x <= 0 for x in request['pids'])):
        raise ValueError('invalid GPU query worker payload')
    gpu, error = gpu_snapshot(tuple(request['indices']), set(request['pids']))
    print(json.dumps({'gpu': gpu, 'error': error}, allow_nan=False), flush=True)


def read_activity_sequence(path):
    try:
        raw = path.read_text(encoding='ascii').strip()
    except FileNotFoundError:
        return 0
    if not raw.isascii() or not raw.isdecimal() or len(raw) > 19:
        raise ValueError('invalid activity sequence')
    sequence = int(raw)
    if sequence > 2**63 - 1:
        raise ValueError('activity sequence overflow')
    return sequence


def write_activity_sequence(path, sequence):
    """Atomic node-local signal; path must be in the launcher's private directory."""
    if type(sequence) is not int or not 0 <= sequence <= 2**63 - 1:
        raise ValueError('invalid activity sequence')
    fd, name = tempfile.mkstemp(prefix='.activity-', dir=path.parent, text=True)
    try:
        with os.fdopen(fd, 'w', encoding='ascii') as stream:
            stream.write(f'{sequence}\n')
        os.replace(name, path)
    finally:
        try:
            os.unlink(name)
        except FileNotFoundError:
            pass


class ProgressTracker:
    """Pure monotonic state machine, independently testable without /proc/GPU."""
    def __init__(self, *, start, timeout, startup, io_threshold, gpu_threshold):
        if (not all(math.isfinite(value) for value in (start, timeout, startup)) or timeout <= 0
                or startup < 0 or io_threshold < 1 or not 1 <= gpu_threshold <= 100):
            raise ValueError('invalid watchdog thresholds')
        self.start, self.last_progress, self.timeout, self.startup = start, start, timeout, startup
        self.io_threshold, self.gpu_threshold = io_threshold, gpu_threshold
        self.identity = None
        self.processes = {}
        self.log = None
        self.checkpoints = {}
        self.io_pending = 0
        self.block_io_pending = 0
        self.initialized = False
        self.last_seen = start
        self.observation_gaps = set()
        self.peer_sequence = None
        self.local_sequence = 0

    def update(self, *, now, root, processes, log, checkpoints, gpus, errors, peer_sequence=None):
        if not math.isfinite(now) or now < self.last_seen:
            raise ValueError('monotonic clock went backwards')
        self.last_seen = now
        event = {'monotonic_seconds': now, 'root': list(root) if root else None,
                 'pid_count': len(processes), 'errors': list(errors), 'evidence': []}
        if root is None:
            status = 'TARGET_EXITED' if self.identity is not None else ('STARTING' if now - self.start < self.startup else 'TARGET_NOT_STARTED')
            event.update(status=status, idle_seconds=now - self.last_progress)
            return event
        if self.identity is not None and root != self.identity:
            event.update(status='TARGET_REUSED', idle_seconds=now - self.last_progress)
            return event
        if self.identity is None:
            self.identity = root
            self.last_progress = now
        newly_seen = set(processes) - set(self.processes)
        if self.initialized and (newly_seen or set(self.processes) - set(processes)):
            self.observation_gaps.add('process_tree_changed_between_samples')
        event['new_pids'] = len(newly_seen)
        delta = {key: 0 for key in ('rchar', 'wchar', 'read_bytes', 'write_bytes')}
        for identity, counters in processes.items():
            old = self.processes.get(identity)
            if old is not None and counters is not None:
                for key in delta:
                    change = counters[key] - old[key]
                    if change < 0:
                        # Never interpret reset/wrap as activity or as a
                        # complete observation of the intervening interval.
                        self.observation_gaps.add('process_io_counter_decreased')
                    else:
                        delta[key] += change
        self.processes = dict(processes)
        self.io_pending += delta['rchar'] + delta['wchar']
        self.block_io_pending += delta['read_bytes'] + delta['write_bytes']
        # The same IO can contribute to both counters. Threshold the two
        # independently instead of adding them and double-counting bytes.
        event['io_delta'] = {**delta, 'pending_bytes': self.io_pending,
                             'block_pending_bytes': self.block_io_pending}
        if max(self.io_pending, self.block_io_pending) >= self.io_threshold:
            event['evidence'].append({'kind': 'tree_io', 'bytes': max(self.io_pending, self.block_io_pending),
                                      'syscall_bytes': self.io_pending, 'block_bytes': self.block_io_pending})
            self.io_pending = 0
            self.block_io_pending = 0
        if log is not None:
            increase = (max(0, log[2] - self.log[2]) if self.log is not None and log[:2] == self.log[:2]
                        else (log[2] if self.initialized else 0))
            if increase:
                event['evidence'].append({'kind': 'train_log_growth', 'bytes': increase})
            self.log = log
        # Shared checkpoint paths must not be passed here as exclusive.
        increase = sum(max(0, size - self.checkpoints.get(key, 0)) for key, size in checkpoints.items()) if self.initialized else 0
        if increase:
            event['evidence'].append({'kind': 'exclusive_checkpoint_growth', 'bytes': increase})
        self.checkpoints = dict(checkpoints)
        for gpu in gpus:
            if gpu['own_pids'] and not gpu['shared'] and gpu['utilization_percent'] >= self.gpu_threshold:
                event['evidence'].append({'kind': 'owned_gpu_utilization', **gpu})
            elif gpu['utilization_percent'] > 0 and (gpu['shared'] or not gpu['own_pids']):
                self.observation_gaps.add('active_gpu_utilization_not_attributable_to_tree')
        # Publish only activity observed on this node. Peer activity must never
        # generate a new local sequence, otherwise two heartbeats can echo.
        if event['evidence']:
            self.local_sequence += 1
            if self.local_sequence > 2**63 - 1:
                raise ValueError('local activity sequence overflow')
        if peer_sequence is not None:
            if type(peer_sequence) is not int or not 0 <= peer_sequence <= 2**63 - 1:
                self.observation_gaps.add('invalid_peer_activity_sequence')
            elif self.peer_sequence is None:
                self.peer_sequence = peer_sequence
            elif peer_sequence < self.peer_sequence:
                self.observation_gaps.add('peer_activity_sequence_decreased')
            elif peer_sequence > self.peer_sequence:
                self.peer_sequence = peer_sequence
                event['evidence'].append({'kind': 'peer_authenticated_activity', 'sequence': peer_sequence})
        if event['evidence']:
            self.last_progress = now
            self.observation_gaps.clear()
        self.observation_gaps.update(errors)
        self.initialized = True
        idle = now - self.last_progress
        status = 'OBSERVING'
        if idle >= self.timeout:
            status = 'OBSERVATION_UNAVAILABLE' if self.observation_gaps else 'NO_VISIBLE_PROGRESS'
        event['observation_gaps'] = sorted(self.observation_gaps)
        event['local_activity_sequence'] = self.local_sequence
        event.update(status=status, idle_seconds=idle)
        return event


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pid', type=int, required=True, help='target torchrun/timeout process PID')
    parser.add_argument('--train-log', type=Path, required=True)
    parser.add_argument('--checkpoint-dir', type=Path, help='optional node-exclusive checkpoint path; never use shared path')
    parser.add_argument('--checkpoint-node-exclusive', action='store_true', help='attest checkpoint directory is exclusive to this node')
    parser.add_argument('--gpu-indices', default='', help='comma-separated physical GPU indices reserved for this job')
    parser.add_argument('--events', type=Path, required=True, help='append-only JSONL audit file')
    parser.add_argument('--local-activity-file', type=Path, help='own activity sequence in node-private directory')
    parser.add_argument('--peer-activity-file', type=Path, help='authenticated peer sequence in node-private directory')
    parser.add_argument('--interval-seconds', type=float, default=15.)
    parser.add_argument('--timeout-seconds', type=float, default=1200.)
    parser.add_argument('--startup-seconds', type=float, default=120.)
    parser.add_argument('--io-threshold-bytes', type=int, default=32 * 1024 * 1024)
    parser.add_argument('--gpu-threshold-percent', type=int, default=10)
    args = parser.parse_args(argv)
    if args.pid <= 0 or not math.isfinite(args.interval_seconds) or args.interval_seconds <= 0:
        parser.error('pid and interval must be positive')
    if args.checkpoint_dir is not None and not args.checkpoint_node_exclusive:
        parser.error('shared checkpoint paths cannot establish node-local progress')
    if bool(args.local_activity_file) != bool(args.peer_activity_file):
        parser.error('local and peer activity files must be supplied together')
    if args.local_activity_file and args.local_activity_file == args.peer_activity_file:
        parser.error('local and peer activity files must be distinct')
    try:
        gpus = tuple(int(x) for x in args.gpu_indices.split(',') if x)
        if any(x < 0 for x in gpus) or len(set(gpus)) != len(gpus):
            raise ValueError
        tracker = ProgressTracker(start=time.monotonic(), timeout=args.timeout_seconds, startup=args.startup_seconds,
                                  io_threshold=args.io_threshold_bytes, gpu_threshold=args.gpu_threshold_percent)
    except ValueError:
        parser.error('invalid GPU indices or thresholds')
    args.events.parent.mkdir(parents=True, exist_ok=True)
    last_published = 0
    sampler = AsyncGPUSampler(gpus)
    try:
        with args.events.open('a', encoding='utf-8', buffering=1) as stream:
            while True:
                root, processes, errors = process_tree(args.pid)
                log, log_error = file_snapshot(args.train_log)
                checkpoints, checkpoint_error = checkpoint_snapshot(args.checkpoint_dir)
                gpu, gpu_error = sampler.sample(processes)
                peer_sequence = None
                if args.peer_activity_file is not None:
                    try:
                        peer_sequence = read_activity_sequence(args.peer_activity_file)
                    except (OSError, ValueError):
                        errors.append('peer activity sequence unavailable')
                errors.extend(f'{label}: {error}' for label, error in
                              (('train_log', log_error), ('checkpoint', checkpoint_error), ('gpu', gpu_error)) if error)
                event = tracker.update(now=time.monotonic(), root=root, processes=processes, log=log,
                                       checkpoints=checkpoints, gpus=gpu, errors=errors, peer_sequence=peer_sequence)
                published = event.get('local_activity_sequence')
                if args.local_activity_file is not None and published is not None and published != last_published:
                    write_activity_sequence(args.local_activity_file, published)
                    last_published = published
                event.update(wall_time_ns=time.time_ns(), gpu_samples=gpu,
                             checkpoint_scope='node-exclusive' if args.checkpoint_dir else 'not sampled',
                             interpretation='peer activity is indirect; neither collective progress nor training correctness proven')
                stream.write(json.dumps(event, allow_nan=False, separators=(',', ':')) + '\n')
                if event['status'] == 'TARGET_EXITED':
                    return 0
                if event['status'] == 'NO_VISIBLE_PROGRESS':
                    return 1
                if event['status'] in ('TARGET_REUSED', 'TARGET_NOT_STARTED', 'OBSERVATION_UNAVAILABLE'):
                    return 2
                time.sleep(args.interval_seconds)
    finally:
        sampler.close()


if __name__ == '__main__':
    import signal
    if len(sys.argv) == 3 and sys.argv[1] == '--gpu-query-worker':
        _gpu_query_worker(sys.argv[2])
        raise SystemExit(0)
    def _terminate(_signum, _frame):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, _terminate)
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'progress watchdog failed: {type(exc).__name__}', file=sys.stderr)
        raise SystemExit(2) from exc
