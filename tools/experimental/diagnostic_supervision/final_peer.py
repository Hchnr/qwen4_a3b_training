"""Bound final-marker verifier and authenticated peer exchange for the supervisor.

Only a trusted local rank registry written by runtime_guard is used.  The
network exchange runs on a daemon thread, so the main supervisor continues
checking memory, process identity, watchdog samples and abort signals.
"""
import json
import os
from pathlib import Path
import socket
import tempfile
import threading
import time

import admission
from final_grace import read_marker, validate_marker


def process(pid):
    try:
        raw = Path(f'/proc/{pid}/stat').read_text()
        fields = raw[raw.rfind(')') + 2:].split()
        return {'state': fields[0], 'ppid': int(fields[1]), 'start': int(fields[19])}
    except (OSError, ValueError, IndexError):
        return None


def verify_registry(registry, *, guard, node, hostname):
    if not isinstance(registry, dict) or registry.get('hostname') != hostname:
        raise ValueError('rank registry host mismatch')
    if (registry.get('guard_pid'), registry.get('guard_starttime')) != (guard.pid, guard.starttime):
        raise ValueError('rank registry guard identity mismatch')
    guard_info = process(guard.pid)
    agent_pid, agent_start = registry.get('agent_pid'), registry.get('agent_starttime')
    if (not guard_info or guard_info['start'] != guard.starttime
            or guard_info['state'] in ('Z', 'X', 'x') or type(agent_pid) is not int
            or type(agent_start) is not int):
        raise ValueError('guard or agent identity invalid')
    agent = process(agent_pid)
    if (not agent or agent['start'] != agent_start or agent['ppid'] != guard.pid
            or agent['state'] in ('Z', 'X', 'x')):
        raise ValueError('torchrun agent identity mismatch')
    ranks = registry.get('ranks')
    if not isinstance(ranks, dict) or set(ranks) != {str(i) for i in range(8)}:
        raise ValueError('registry must contain exactly eight local ranks')
    identities = {}
    for local in range(8):
        row = ranks[str(local)]
        if not isinstance(row, dict) or type(row.get('pid')) is not int or type(row.get('starttime')) is not int:
            raise ValueError('invalid rank identity')
        pid, start = row['pid'], row['starttime']
        proc = process(pid)
        if not proc or proc['ppid'] != agent_pid or proc['start'] != start or proc['state'] in ('Z', 'X', 'x'):
            raise ValueError('rank missing, replaced, or wrong parent')
        identities[node * 8 + local] = (pid, start, local, hostname)
    if len({r[0] for r in identities.values()}) != 8:
        raise ValueError('duplicate rank PID')
    def matches(row):
        return identities.get(row['rank']) == (row['pid'], row['starttime'], row['local_rank'], row['host'])
    return matches


def publish_release(output, *, run_id, marker_sha):
    output = Path(output)
    data = (json.dumps({'status': 'AUTHENTICATED_FINAL_PEER', 'run_id': run_id,
                        'marker_sha256': marker_sha}, sort_keys=True) + '\n').encode()
    name = None
    try:
        with tempfile.NamedTemporaryFile(dir=output, prefix='.final-release-', delete=False) as stream:
            name = stream.name
            stream.write(data); stream.flush(); os.fsync(stream.fileno())
        os.link(name, output / 'exit_phase_peer.json')
        fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
        try: os.fsync(fd)
        finally: os.close(fd)
    finally:
        if name is not None: os.unlink(name)


class FinalPeer:
    def __init__(self, *, output, registry, guard, node, run_id, stop_step, token_file,
                 address, peer_directory, exchange=admission.run, poll=0.1):
        self.output, self.registry = Path(output), Path(registry)
        self.guard, self.node, self.run_id, self.stop_step = guard, node, run_id, stop_step
        self.token_file, self.address, self.peer_directory = Path(token_file), address, Path(peer_directory)
        self.exchange, self.poll = exchange, poll
        self.error = None
        self.accepted_sha = None
        self.matches = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name='final-peer', daemon=True)

    def start(self):
        self.thread.start()

    def verified(self, digest):
        return self.error is None and self.accepted_sha == digest

    def rank_verified(self, row):
        return self.matches is not None and self.matches(row)

    def _run(self):
        marker_path = self.output / 'exit_phase_world16.json'
        while not self.stop.wait(self.poll):
            try:
                marker, digest = read_marker(marker_path)
            except FileNotFoundError:
                continue
            except Exception as exc:
                self.error = f'final marker invalid: {type(exc).__name__}: {exc}'
                return
            try:
                registry, _ = read_marker(self.registry)
                hostname = socket.gethostname()
                matches = verify_registry(registry, guard=self.guard, node=self.node, hostname=hostname)
                validate_marker(marker, run_id=self.run_id, stop_step=self.stop_step,
                                hostname=hostname, rank_identity_verified=matches)
                identity = {'phase': 'final-latch-v2', 'run_id': self.run_id,
                            'stop_step': self.stop_step, 'world_size': 16, 'marker_sha256': digest[0]}
                report = {'status': 'PASS', 'training_authorization': False, 'node': self.node, 'identity': identity}
                self.peer_directory.mkdir(mode=0o700)
                token = admission.load_token(self.token_file)
                self.exchange(self.node, self.address, token, report, self.peer_directory, timeout=25)
                # Recheck both registry and marker after network wait: ranks
                # must still be the registered live children before release.
                registry2, _ = read_marker(self.registry)
                matches2 = verify_registry(registry2, guard=self.guard, node=self.node, hostname=hostname)
                marker2, digest2 = read_marker(marker_path)
                if digest2 != digest:
                    raise ValueError('final marker changed during peer exchange')
                validate_marker(marker2, run_id=self.run_id, stop_step=self.stop_step,
                                hostname=hostname, rank_identity_verified=matches2)
                self.matches, self.accepted_sha = matches2, digest[0]
                publish_release(self.output, run_id=self.run_id, marker_sha=digest[0])
            except Exception as exc:
                self.matches, self.accepted_sha = None, None
                self.error = f'final peer verification failed: {type(exc).__name__}: {exc}'
            return
