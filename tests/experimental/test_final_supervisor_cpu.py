"""CPU-only safety tests for the experimental final supervisor path."""
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import tempfile
import shutil
import sys
import time
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/experimental/diagnostic_supervision'))
import final_peer
import observer_cleanup
from final_grace import ExitGraceSupervisor, read_marker
from local_supervisor import Identity, Supervisor, Watch, safe_sigterm

RUN = '1234567890abcdef1234567890abcdef'


def marker():
    rows = []
    for i in range(16):
        node, local = divmod(i, 8)
        rows.append({'error': None, 'rank': i, 'local_rank': local, 'host': f'node-{node}',
                     'pid': 1000 + i, 'starttime': 2000 + i, 'run_id': RUN,
                     'iteration': 60, 'committed': True, 'skipped': False, 'latch_armed': True})
    return {'version': 2, 'phase': 'ALL_RANKS_FINAL_LATCHED', 'run_id': RUN,
            'stop_step': 60, 'world_size': 16, 'local_world_size': 8, 'reports': rows}


def make_guard(root, alive):
    watches = []
    for i, name in enumerate(('memory', 'gpu', 'progress')):
        path = root / f'{name}.jsonl'; path.write_text('sample\n')
        watches.append(Watch(Identity(name, 10 + i, 100 + i), path))
    targets = [Identity('launcher', 20, 200), Identity('torchrun', 21, 201)]
    return Supervisor(watches, targets, root / 'abort', 1., 0, alive=alive)


def final_guard(root, guard, auth):
    return ExitGraceSupervisor(guard, marker=root/'marker.json', run_id=RUN, stop_step=60,
        hostname='node-0', grace_seconds=3, rank_identity_verified=lambda row: auth['identities'],
        peer_verified=lambda digest: auth['peer'] == digest, peer_digest=lambda: auth['peer'])


def refresh_memory_and_progress(root):
    for name in ('memory', 'progress'):
        with (root / f'{name}.jsonl').open('a') as stream: stream.write('sample\n')


def test_stale_gpu_is_not_suppressed_during_training(tmp_path):
    guard = make_guard(tmp_path, lambda _: True)
    final = final_guard(tmp_path, guard, {'peer': None, 'identities': False})
    assert final.check(1) is None
    refresh_memory_and_progress(tmp_path)
    assert final.check(1_000_000_002) == 'gpu samples stale'


def test_authenticated_latch_bounds_only_stale_gpu_and_progress(tmp_path):
    guard = make_guard(tmp_path, lambda _: True)
    path = tmp_path/'marker.json'; path.write_text(json.dumps(marker()))
    digest = read_marker(path)[1][0]
    auth = {'peer': digest, 'identities': True}
    final = final_guard(tmp_path, guard, auth)
    assert final.check(1) is None
    refresh_memory_and_progress(tmp_path)
    assert final.check(1_000_000_002) is None  # GPU observer alive but simulated D/stale.
    refresh_memory_and_progress(tmp_path)
    assert final.check(3_000_000_002) == 'end-stage grace deadline exceeded'


def test_identity_death_and_memory_failure_never_suppressed(tmp_path):
    living = {10, 11, 12, 20, 21}
    guard = make_guard(tmp_path, lambda ident: ident.pid in living)
    path = tmp_path/'marker.json'; path.write_text(json.dumps(marker()))
    digest = read_marker(path)[1][0]
    final = final_guard(tmp_path, guard, {'peer': digest, 'identities': True})
    assert final.check(1) is None
    living.remove(11)
    assert final.check(2) == 'gpu exited or identity changed'
    living.add(11)
    (tmp_path/'abort').write_text('abort')
    assert final.check(3) == 'memory guard reported local abort'


def test_bad_marker_and_identity_never_admitted(tmp_path):
    for change in ('run', 'identity', 'digest'):
        root = tmp_path / change; root.mkdir()
        guard = make_guard(root, lambda _: True)
        value = marker()
        if change == 'run': value['reports'][0]['run_id'] = '0' * 32
        path = root/'marker.json'; path.write_text(json.dumps(value))
        digest = read_marker(path)[1][0]
        auth = {'peer': '0' * 64 if change == 'digest' else digest, 'identities': change != 'identity'}
        final = final_guard(root, guard, auth)
        # When a peer has made a claim, invalid evidence fails even before stale.
        assert final.check(1) == 'end-stage marker unavailable during grace'


def test_real_pidfd_term_and_no_residual_child():
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])
    try:
        from local_supervisor import proc_identity
        start, state = proc_identity(child.pid)
        assert state not in ('Z', 'X', 'x')
        with pytest.raises(ProcessLookupError):
            safe_sigterm(Identity('child', child.pid, start + 1))
        assert child.poll() is None
        safe_sigterm(Identity('child', child.pid, start))
        assert child.wait(timeout=5) == -15
        with pytest.raises(ProcessLookupError): os.kill(child.pid, 0)
    finally:
        if child.poll() is None:
            child.kill(); child.wait(timeout=5)


def test_real_strict_supervisor_stale_observer_terminates_only_its_targets():
    """An alive, non-writing process models a D-state observer without a GPU."""
    from local_supervisor import proc_identity
    tmp_path = Path(tempfile.mkdtemp(prefix='final-supervisor-cli-', dir='/tmp'))
    children = []
    sup = None
    try:
        tick = ('import pathlib,sys,time; p=pathlib.Path(sys.argv[1]); '
                'f=p.open("a"); '\
                '\nwhile True:\n f.write("x\\n"); f.flush(); time.sleep(.04)')
        watches = []
        for name in ('memory', 'gpu', 'progress'):
            path = tmp_path / f'{name}.jsonl'
            if name == 'gpu':
                path.write_text('initial\n')
                proc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])
            else:
                proc = subprocess.Popen([sys.executable, '-c', tick, str(path)])
            children.append(proc)
            start, _ = proc_identity(proc.pid)
            watches.extend(('--watch', f'{name}:{proc.pid}:{start}:{path}'))
        targets = []
        for name in ('launcher', 'torchrun'):
            proc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])
            children.append(proc)
            start, _ = proc_identity(proc.pid)
            targets.extend(('--target', f'{name}:{proc.pid}:{start}'))
        command = [sys.executable, str(ROOT/'tools/experimental/diagnostic_supervision/local_supervisor.py'),
                   *watches, *targets, '--abort-file', str(tmp_path/'abort'),
                   '--stop-file', str(tmp_path/'stop'), '--log', str(tmp_path/'supervisor.jsonl'),
                   '--stale-seconds', '0.4', '--interval-seconds', '0.05']
        sup = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout, stderr = sup.communicate(timeout=8)
        assert sup.returncode == 1, stderr.decode()
        assert b'healthy' in stdout
        incident = [json.loads(line) for line in (tmp_path/'supervisor.jsonl').read_text().splitlines()][-1]
        assert incident['reason'] == 'gpu samples stale'
        assert all(item['sent'] for item in incident['targets'])
        for proc in children[-2:]: assert proc.wait(timeout=5) == -15
        # The three observers were not signalled by the target-only supervisor.
        assert all(proc.poll() is None for proc in children[:3])
    finally:
        if sup is not None and sup.poll() is None:
            sup.terminate(); sup.wait(timeout=5)
        for proc in children:
            if proc.poll() is None: proc.terminate()
        for proc in children:
            try: proc.wait(timeout=5)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait(timeout=5)
        shutil.rmtree(tmp_path)


def peer_fixture(tmp_path, monkeypatch, mismatch=False):
    value = marker()
    proc = {}
    peers = []
    token = secrets.token_hex(32)
    for node in (0, 1):
        root = tmp_path / f'node{node}'; root.mkdir()
        record = dict(value)
        if mismatch and node: record['unexpected_extension'] = 'different-digest'
        (root/'exit_phase_world16.json').write_text(json.dumps(record, sort_keys=True))
        guard_pid, agent_pid = 500 + node * 10, 501 + node * 10
        proc[guard_pid] = {'ppid': 1, 'start': 600 + node * 10, 'state': 'S'}
        proc[agent_pid] = {'ppid': guard_pid, 'start': 601 + node * 10, 'state': 'S'}
        registry = {'guard_pid': guard_pid, 'guard_starttime': 600 + node * 10,
                    'agent_pid': agent_pid, 'agent_starttime': 601 + node * 10,
                    'hostname': f'node-{node}', 'ranks': {}}
        for local in range(8):
            i = node * 8 + local
            registry['ranks'][str(local)] = {'pid': 1000+i, 'starttime': 2000+i}
            proc[1000+i] = {'ppid': agent_pid, 'start': 2000+i, 'state': 'S'}
        (root/'registry.json').write_text(json.dumps(registry))
        token_path = root/'private'; token_path.write_text(token); token_path.chmod(0o600)
        peers.append((root, Identity('torchrun', guard_pid, 600 + node * 10), token_path))
    monkeypatch.setattr(final_peer, 'process', lambda pid: proc.get(pid))
    import threading
    monkeypatch.setattr(final_peer.socket, 'gethostname', lambda: threading.current_thread().name)
    return peers, proc


@pytest.mark.parametrize('mismatch', [False, True])
def test_two_peer_authentication_and_marker_binding(tmp_path, monkeypatch, mismatch):
    peers, _ = peer_fixture(tmp_path, monkeypatch, mismatch)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    objects = []
    for node, (root, guard, token_path) in enumerate(peers):
        peer = final_peer.FinalPeer(output=root, registry=root/'registry.json', guard=guard,
            node=node, run_id=RUN, stop_step=60, token_file=token_path,
            address=('127.0.0.1', port), peer_directory=root/'peer', poll=.01)
        peer.thread.name = f'node-{node}'
        objects.append(peer)
    for peer in objects: peer.start()
    for peer in objects: peer.thread.join(10)
    assert all(not peer.thread.is_alive() for peer in objects)
    if mismatch:
        assert all(peer.error and peer.accepted_sha is None for peer in objects)
        assert all(not (peer.output/'exit_phase_peer.json').exists() for peer in objects)
    else:
        assert all(peer.error is None and peer.accepted_sha for peer in objects)
        assert all((peer.output/'exit_phase_peer.json').is_file() for peer in objects)


def test_disappeared_rank_fails_registry(tmp_path, monkeypatch):
    peers, proc = peer_fixture(tmp_path, monkeypatch)
    root, guard, _ = peers[0]
    del proc[1002]
    with pytest.raises(ValueError, match='rank missing'):
        final_peer.verify_registry(json.loads((root/'registry.json').read_text()),
                                   guard=guard, node=0, hostname='node-0')


def test_live_proc_ancestry_and_gone_rank_cleanup(tmp_path):
    """Use a real guard -> agent -> eight rank process tree, with no GPU."""
    from local_supervisor import proc_identity
    registry_path = tmp_path / 'processes.json'
    agent_code = '''
import json, os, pathlib, signal, subprocess, sys, time
def term(*_): raise SystemExit(0)
signal.signal(signal.SIGTERM, term)
children = [subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']) for _ in range(8)]
try:
 path=pathlib.Path(sys.argv[1]); temp=path.with_suffix('.tmp')
 temp.write_text(json.dumps({'agent': os.getpid(), 'ranks': [p.pid for p in children]})); os.replace(temp, path)
 while True: time.sleep(1)
finally:
 for p in children:
  if p.poll() is None: p.terminate()
 for p in children:
  try: p.wait(timeout=5)
  except subprocess.TimeoutExpired: p.kill(); p.wait()
'''
    guard_code = '''
import signal, subprocess, sys, time
def term(*_): raise SystemExit(0)
signal.signal(signal.SIGTERM, term)
agent = subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]])
try:
 while True: time.sleep(1)
finally:
 agent.terminate()
 try: agent.wait(timeout=10)
 except subprocess.TimeoutExpired: agent.kill(); agent.wait()
'''
    guard = subprocess.Popen([sys.executable, '-c', guard_code, agent_code, str(registry_path)])
    rank_pids = []
    try:
        deadline = time.monotonic() + 10
        while not registry_path.exists() and time.monotonic() < deadline: time.sleep(.05)
        data = json.loads(registry_path.read_text())
        rank_pids = data['ranks']
        guard_start, _ = proc_identity(guard.pid)
        agent_start, _ = proc_identity(data['agent'])
        registry = {'guard_pid': guard.pid, 'guard_starttime': guard_start,
                    'agent_pid': data['agent'], 'agent_starttime': agent_start,
                    'hostname': socket.gethostname(), 'ranks': {
                        str(i): {'pid': pid, 'starttime': proc_identity(pid)[0]}
                        for i, pid in enumerate(rank_pids)}}
        identity = Identity('torchrun', guard.pid, guard_start)
        matches = final_peer.verify_registry(registry, guard=identity, node=0, hostname=socket.gethostname())
        assert matches({'rank': 2, 'pid': rank_pids[2], 'starttime': proc_identity(rank_pids[2])[0],
                        'local_rank': 2, 'host': socket.gethostname()})
        os.kill(rank_pids[2], 15)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            state = final_peer.process(rank_pids[2])
            if state is None or state['state'] in ('Z', 'X', 'x'): break
            time.sleep(.02)
        with pytest.raises(ValueError, match='rank missing'):
            final_peer.verify_registry(registry, guard=identity, node=0, hostname=socket.gethostname())
    finally:
        if guard.poll() is None: guard.terminate()
        try: guard.wait(timeout=15)
        except subprocess.TimeoutExpired: guard.kill(); guard.wait(timeout=5)
    for pid in rank_pids:
        with pytest.raises(ProcessLookupError): os.kill(pid, 0)


def test_real_observer_trees_are_frozen_and_reaped(tmp_path):
    from local_supervisor import proc_identity
    source = '''
import os,pathlib,signal,subprocess,sys,time
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])
def term(*_):
 if child.poll() is None: child.terminate()
 child.wait(timeout=5)
 raise SystemExit(0)
signal.signal(signal.SIGTERM,term)
p=pathlib.Path(sys.argv[1]); t=p.with_suffix('.tmp'); t.write_text(str(child.pid)); os.replace(t,p)
while True: time.sleep(1)
'''
    roots, children = [], []
    try:
        for name in ('gpu', 'progress'):
            path = tmp_path/f'{name}.pid'
            root = subprocess.Popen([sys.executable, '-c', source, str(path)])
            roots.append(root)
            deadline = time.monotonic()+5
            while not path.exists() and time.monotonic()<deadline: time.sleep(.02)
            children.append(int(path.read_text()))
        identities = [(name, proc.pid, proc_identity(proc.pid)[0])
                      for name, proc in zip(('gpu', 'progress'), roots, strict=True)]
        result = observer_cleanup.cleanup(identities, owner_pid=os.getpid(), drain_seconds=5)
        assert result['status'] == 'CLEAN', result
        assert len(result['captured']) == 4
        for proc in roots: assert proc.wait(timeout=5) == 0
        for pid in children:
            with pytest.raises(ProcessLookupError): os.kill(pid, 0)
    finally:
        for proc in roots:
            if proc.poll() is None: proc.terminate()
        for proc in roots:
            try: proc.wait(timeout=5)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait(timeout=5)


def test_simulated_d_state_is_cleanup_incomplete(monkeypatch):
    def capture(pid, start, parent):
        return {'pid': pid, 'start': start, 'ppid': parent, 'fd': os.open('/dev/null', os.O_RDONLY)}
    monkeypatch.setattr(observer_cleanup, 'capture', capture)
    monkeypatch.setattr(observer_cleanup, 'freeze', lambda record, timeout: None)
    monkeypatch.setattr(observer_cleanup, 'send', lambda record, sig: None)
    monkeypatch.setattr(observer_cleanup, 'child_pids', lambda pid: set())
    monkeypatch.setattr(observer_cleanup, 'info', lambda pid: {'state': 'D', 'start': pid+100, 'ppid': 1})
    result = observer_cleanup.cleanup([('gpu', 10, 110), ('progress', 11, 111)],
                                       owner_pid=1, drain_seconds=.01)
    assert result['status'] == 'INCOMPLETE'
    assert len(result['unresolved']) == 2
    assert all(row['state'] == 'D' for row in result['unresolved'])


def test_observer_wrong_starttime_is_incomplete_and_unsignalled():
    from local_supervisor import proc_identity
    procs = [subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']) for _ in range(2)]
    try:
        starts = [proc_identity(proc.pid)[0] for proc in procs]
        result = observer_cleanup.cleanup([('gpu', procs[0].pid, starts[0] + 1),
                                           ('progress', procs[1].pid, starts[1])], owner_pid=os.getpid())
        assert result['status'] == 'INCOMPLETE'
        assert all(proc.poll() is None for proc in procs)
    finally:
        for proc in procs:
            if proc.poll() is None: proc.terminate()
        for proc in procs: proc.wait(timeout=5)
