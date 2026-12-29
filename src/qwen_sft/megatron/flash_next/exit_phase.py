"""Experimental WORLD16 end-callback evidence; never a completion record.

The supervisor must separately bind this record to a fresh attempt and to
previously observed rank identities. It does not authenticate against another
process with the same OS privileges and does not establish successful exit.
"""
import json
import os
from pathlib import Path
import re
import socket
import tempfile

import torch.distributed as dist


def _starttime():
    raw = Path('/proc/self/stat').read_text()
    return int(raw[raw.rfind(')') + 2:].split()[19])


def validate_exit_reports(reports, *, run_id, stop_step):
    if (not isinstance(run_id, str) or not re.fullmatch(r'[0-9a-f]{32}', run_id) or type(stop_step) is not int
            or stop_step < 1 or not isinstance(reports, list) or len(reports) != 16):
        raise ValueError('invalid diagnostic exit evidence')
    for rank, item in enumerate(reports):
        if (not isinstance(item, dict) or item.get('error') is not None
                or type(item.get('rank')) is not int or item['rank'] != rank
                or type(item.get('local_rank')) is not int or item['local_rank'] != rank % 8
                or type(item.get('local_world_size')) is not int or item['local_world_size'] != 8
                or item.get('run_id') != run_id
                or type(item.get('iteration')) is not int or item['iteration'] != stop_step
                or item.get('committed') is not True or item.get('skipped') is not False
                or not isinstance(item.get('host'), str) or not item['host']
                or type(item.get('pid')) is not int or item['pid'] <= 1
                or type(item.get('starttime')) is not int or item['starttime'] <= 0):
            raise ValueError(f'invalid diagnostic exit rank evidence: {rank}')
    hosts = (reports[0]['host'], reports[8]['host'])
    if (hosts[0] == hosts[1] or any(item['host'] != hosts[i // 8] for i, item in enumerate(reports))
            or len({(item['host'], item['pid'], item['starttime']) for item in reports}) != 16):
        raise ValueError('invalid diagnostic exit host or rank identities')
    return {'version': 1, 'phase': 'ALL_RANKS_END_CALLBACK', 'run_id': run_id,
            'stop_step': stop_step, 'world_size': 16, 'reports': reports}


def publish_exit_phase(loader, *, output, run_id, stop_step, distributed=dist):
    """After the final Action callback, synchronize WORLD and publish local evidence.

All ranks must call this in the same order. Collective or rank failure still
requires the launcher's timeout/abort. Only local rank 0 writes a marker.
"""
    try:
        if not distributed.is_initialized() or distributed.get_world_size() != 16:
            raise ValueError('exit phase requires initialized WORLD16')
        rank = distributed.get_rank()
        local_rank = int(os.environ['LOCAL_RANK'])
        local_world_size = int(os.environ['LOCAL_WORLD_SIZE'])
        if (loader.iteration != stop_step or loader.pending or loader.dp_size != 16
                or loader.dp_rank != rank):
            raise ValueError('loader has not committed the requested final step')
        local = {'error': None, 'rank': rank, 'local_rank': local_rank,
                 'local_world_size': local_world_size, 'run_id': run_id,
                 'iteration': loader.iteration, 'committed': True, 'skipped': False,
                 'host': socket.gethostname(), 'pid': os.getpid(), 'starttime': _starttime()}
    except Exception as exc:
        local = {'error': f'{type(exc).__name__}: {exc}'}
    if not distributed.is_initialized() or distributed.get_world_size() != 16:
        raise RuntimeError('exit phase cannot synchronize WORLD16')
    reports = [None] * 16
    distributed.all_gather_object(reports, local)
    record = validate_exit_reports(reports, run_id=run_id, stop_step=stop_step)
    if local['local_rank'] != 0:
        return None
    root = Path(output)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=root,
                                         prefix='.exit-phase-', delete=False) as stream:
            name = stream.name
            json.dump(record, stream, allow_nan=False, separators=(',', ':'))
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.link(name, root / 'exit_phase_world16.json')
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if name is not None:
            os.unlink(name)
    return record
