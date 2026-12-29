"""Experimental final-step evidence and latch for fresh no-save diagnostics.

The marker is not successful process exit or a checkpoint. The caller must run
this only after all other end callbacks, then independently verify live rank
identities, peer evidence, guard state and real launcher exit statuses.
"""
import json
import hashlib
import math
import os
from pathlib import Path
import re
import socket
import tempfile
import time


def proc_start(pid):
    text = Path(f'/proc/{pid}/stat').read_text()
    return int(text[text.rfind(')') + 2:].split()[19])


class FinalLatch:
    """One-way guard against another normal training operation after end callback.

    Installed only after final successful update, for a fresh no-checkpoint
    diagnostic. It guards public training entry points; proof that the pinned
    framework does not bypass them after on_train_end remains a separate gate.
    """
    def __init__(self):
        self.armed = False
        self._restore = []

    def arm(self, *, context, loader, buffer, autograd, optimizer_owner=None):
        if self.armed:
            raise RuntimeError('final latch already armed')
        models = context.model
        if not isinstance(models, list) or not models or context.optimizer is None:
            raise ValueError('model and optimizer are required')
        targets = [(context.optimizer, 'step'), (loader, 'commit_update'),
                   (buffer, 'begin_update'), (autograd, 'backward'), (autograd, 'grad')]
        if optimizer_owner is not None and optimizer_owner is not context.optimizer:
            targets.append((optimizer_owner, 'step'))
        targets.extend((model, 'forward') for model in models)
        if any(not callable(getattr(obj, name, None)) for obj, name in targets):
            raise ValueError('missing required training entry point')
        def forbidden(*args, **kwargs):
            raise RuntimeError('training operation forbidden after final diagnostic latch')
        try:
            for obj, name in targets:
                original = getattr(obj, name)
                had_instance = hasattr(obj, '__dict__') and name in obj.__dict__
                self._restore.append((obj, name, original, had_instance))
                setattr(obj, name, forbidden)
                if getattr(obj, name) is not forbidden:
                    raise RuntimeError('cannot install final diagnostic latch')
            self.armed = True
        except BaseException:
            self.restore_for_test()
            raise

    def restore_for_test(self):
        """Used only by tests or failed setup; production must not disarm."""
        for obj, name, original, had_instance in reversed(self._restore):
            if had_instance:
                setattr(obj, name, original)
            else:
                try: delattr(obj, name)
                except AttributeError: pass
        self._restore.clear()
        self.armed = False


def validate_reports(reports, *, run_id, stop_step, world=16, local_world=8):
    if (not isinstance(run_id, str) or re.fullmatch(r'[0-9a-f]{32}', run_id) is None
            or type(stop_step) is not int or stop_step < 1 or type(world) is not int
            or type(local_world) is not int or world != 2 * local_world or local_world < 1
            or not isinstance(reports, list) or len(reports) != world):
        raise ValueError('invalid final report header')
    for rank, row in enumerate(reports):
        if (not isinstance(row, dict) or row.get('error') is not None
                or type(row.get('rank')) is not int or row['rank'] != rank
                or type(row.get('local_rank')) is not int or row['local_rank'] != rank % local_world
                or row.get('run_id') != run_id or type(row.get('iteration')) is not int or row['iteration'] != stop_step
                or row.get('committed') is not True or row.get('skipped') is not False
                or row.get('latch_armed') is not True
                or type(row.get('pid')) is not int or row['pid'] <= 1
                or type(row.get('starttime')) is not int or row['starttime'] <= 0
                or not isinstance(row.get('host'), str) or not row['host']):
            raise ValueError(f'invalid final rank report {rank}')
    hosts = [reports[0]['host'], reports[local_world]['host']]
    if (hosts[0] == hosts[1] or any(row['host'] != hosts[i // local_world] for i, row in enumerate(reports))
            or len({(row['host'], row['pid'], row['starttime']) for row in reports}) != world):
        raise ValueError('invalid final report topology or process identity')
    return {'version': 2, 'phase': 'ALL_RANKS_FINAL_LATCHED', 'run_id': run_id,
            'stop_step': stop_step, 'world_size': world, 'local_world_size': local_world, 'reports': reports}


def _publish(output, record):
    root = Path(output)
    path = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=root, prefix='.final-gate-', delete=False) as f:
            path = f.name
            json.dump(record, f, sort_keys=True, separators=(',', ':'), allow_nan=False)
            f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.link(path, root / 'exit_phase_world16.json')
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        try: os.fsync(fd)
        finally: os.close(fd)
    finally:
        if path is not None: os.unlink(path)


def finish_world(*, context, callback, run_id, stop_step, distributed, autograd, latch,
                 output, world=16, local_world=8, synchronize=None):
    """Gather every rank's validated final update and publish per-node marker.

    Called after all other train-end callbacks; failure on any rank produces no
    valid marker. The actual supervisor remains strict until independent local
    process registry and authenticated peer confirmation accept the marker.
    """
    if not distributed.is_initialized() or distributed.get_world_size() != world:
        raise RuntimeError('initialized diagnostic WORLD is required')
    rank = distributed.get_rank()
    local = {'error': 'not validated'}
    try:
        loader = callback.runtime.loader
        buffer = callback.runtime.update_buffer
        final = callback._diagnostic_final_update
        if (context.train_state.iteration != stop_step or not isinstance(final, dict)
                or final.get('iteration') != stop_step or final.get('skipped') is not False
                or not math.isfinite(final.get('loss', float('nan')))
                or not math.isfinite(final.get('grad_norm', float('nan')))
                or loader.iteration != stop_step or loader.pending or loader.dp_size != world
                or loader.dp_rank != rank or buffer.loader is not loader
                or getattr(buffer, 'batches', None) or getattr(buffer, 'global_counts', None) is not None):
            raise ValueError('final update is not a successful finite committed step')
        audit = getattr(callback, '_cpu_optimizer_audit', None)
        owners = getattr(audit, 'owners', None)
        if not isinstance(owners, list) or len(owners) != 1 or getattr(audit, 'before', None) is not None:
            raise ValueError('expected one fully audited CPU optimizer without a pending step')
        optimizer = owners[0]
        if (getattr(optimizer, 'poisoned', None) is not False
                or getattr(optimizer, 'pending_global_commit', None) is not False):
            raise ValueError('CPU bucket optimizer is missing, poisoned or uncommitted')
        if synchronize is not None:
            if not callable(synchronize):
                raise ValueError('final synchronization must be callable')
            synchronize()
        local_rank, actual_local_world = int(os.environ['LOCAL_RANK']), int(os.environ['LOCAL_WORLD_SIZE'])
        if local_rank != rank % local_world or actual_local_world != local_world:
            raise ValueError('rank geometry mismatch')
        latch.arm(context=context, loader=loader, buffer=buffer, autograd=autograd, optimizer_owner=optimizer)
        local = {'error': None, 'rank': rank, 'local_rank': local_rank, 'host': socket.gethostname(),
                 'pid': os.getpid(), 'starttime': proc_start(os.getpid()), 'run_id': run_id,
                 'iteration': stop_step, 'committed': True, 'skipped': False, 'latch_armed': True}
    except Exception as exc:
        local = {'error': f'{type(exc).__name__}: {exc}'}
    reports = [None] * world
    distributed.all_gather_object(reports, local)
    record = validate_reports(reports, run_id=run_id, stop_step=stop_step, world=world, local_world=local_world)
    if local['local_rank'] == 0:
        _publish(output, record)
    return record


class FinalCallback:
    """Opt-in last callback; no completion or success status is published."""
    def __init__(self, *, callback, run_id, stop_step, output):
        self.callback, self.run_id, self.stop_step, self.output = callback, run_id, stop_step, Path(output)
        self.latch = FinalLatch()

    def after_train(self, context):
        import torch
        import torch.distributed as dist
        record = finish_world(context=context, callback=self.callback, run_id=self.run_id,
                              stop_step=self.stop_step, distributed=dist, autograd=torch.autograd,
                              latch=self.latch, output=self.output, synchronize=torch.cuda.synchronize)
        wait_for_peer(self.output, self.run_id, timeout=90)
        return record


def _read_regular(path, limit=131072):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        import stat
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            raise ValueError('invalid final evidence file')
        with os.fdopen(fd, 'rb', closefd=False) as stream:
            data = stream.read(limit + 1)
        after = os.fstat(fd)
        fingerprint = lambda value: (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
        if len(data) != info.st_size or fingerprint(info) != fingerprint(after):
            raise ValueError('final evidence changed while reading')
        return data
    finally:
        os.close(fd)


def wait_for_peer(output, run_id, *, timeout, clock=time.monotonic, sleep=time.sleep):
    """Keep all ranks alive and latched until the local supervisor releases them."""
    if not math.isfinite(timeout) or not 0 < timeout <= 120:
        raise ValueError('invalid final peer timeout')
    output = Path(output)
    deadline = clock() + timeout
    while clock() < deadline:
        try:
            marker = _read_regular(output / 'exit_phase_world16.json')
            release = json.loads(_read_regular(output / 'exit_phase_peer.json'))
        except FileNotFoundError:
            sleep(0.05)
            continue
        expected = {'status': 'AUTHENTICATED_FINAL_PEER', 'run_id': run_id,
                    'marker_sha256': hashlib.sha256(marker).hexdigest()}
        if release != expected:
            raise ValueError('final peer release does not match the latched marker')
        return
    raise TimeoutError('authenticated final peer release timed out')
