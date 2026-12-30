import importlib.util
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / 'tools/flash_next_peer_watch.py'
spec = importlib.util.spec_from_file_location('flash_next_peer_watch_test', SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def start(tmp_path, node, p, other, token, ready_name, failure=2.0, startup=3.0, extra=()):
    return subprocess.Popen([sys.executable, str(SCRIPT), '--node', str(node), '--peer-node', str(1-node),
        '--token', token, '--listen-host', '127.0.0.1', '--listen-port', str(p),
        '--peer-host', '127.0.0.1', '--peer-port', str(other), '--ready-file', str(tmp_path/ready_name),
        '--interval', '0.05', '--socket-timeout', '0.15', '--startup-timeout', str(startup),
        '--failure-timeout', str(failure), *extra], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def wait_for(condition, timeout=5):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if condition(): return
        time.sleep(.02)
    pytest.fail('condition timed out')


def test_two_processes_delayed_start_reconnect_then_timeout(tmp_path):
    a, b = port(), port()
    while b == a: b = port()
    ps = []
    try:
        p0 = start(tmp_path, 0, a, b, 'correct', 'ready0'); ps.append(p0)
        time.sleep(.25)  # first node waits without misidentifying startup delay
        assert p0.poll() is None and not (tmp_path/'ready0').exists()
        p1 = start(tmp_path, 1, b, a, 'correct', 'ready1'); ps.append(p1)
        wait_for(lambda: (tmp_path/'ready0').exists() and (tmp_path/'ready1').exists())
        assert not mod.exchange(('127.0.0.1', b), 'wrong-token', '0', '1', .3)
        assert not mod.exchange(('127.0.0.1', b), 'correct', '1', '1', .3)
        p1.terminate(); p1.wait(timeout=3)
        time.sleep(.25)
        assert p0.poll() is None
        p1b = start(tmp_path, 1, b, a, 'correct', 'ready1b'); ps.append(p1b)
        wait_for(lambda: (tmp_path/'ready1b').exists())
        p1b.terminate(); p1b.wait(timeout=3)
        assert p0.wait(timeout=4) == 1
        assert 'peer unavailable timeout' in p0.stdout.read()
    finally:
        for p in ps:
            if p.poll() is None: p.terminate()
        for p in ps:
            p.wait(timeout=3)


def test_wrong_token_never_completes_startup(tmp_path):
    a, b = port(), port()
    while b == a: b = port()
    ps = [start(tmp_path, 0, a, b, 'one', 'a', startup=.5),
          start(tmp_path, 1, b, a, 'two', 'b', startup=.5)]
    try:
        assert all(p.wait(timeout=3) == 1 for p in ps)
        assert not (tmp_path/'a').exists() and not (tmp_path/'b').exists()
    finally:
        for p in ps:
            if p.poll() is None: p.terminate(); p.wait(timeout=3)


def test_watch_timeout_ignores_wall_clock(monkeypatch, tmp_path):
    tick = [0.0]
    monkeypatch.setattr(mod.time, 'time', lambda: -10**12 if tick[0] < 1 else 10**12)
    monkeypatch.setattr(mod.time, 'monotonic', lambda: tick[0])
    monkeypatch.setattr(mod.time, 'sleep', lambda _: tick.__setitem__(0, tick[0] + 1))
    monkeypatch.setattr(mod, 'exchange', lambda *a, **kw: False)
    monkeypatch.setattr(mod, 'serve', lambda *a, **kw: None)
    args = SimpleNamespace(node='0',peer_node='1',token='x',interval=1,startup_timeout=3,
        failure_timeout=2,socket_timeout=1,listen_host='127.0.0.1',listen_port=0,
        peer_host='127.0.0.1',peer_port=1,parent_pid=0,ready_file=tmp_path/'ready')
    assert mod.watch(args) == 1
    assert tick[0] == 4


def test_authenticated_activity_sequences_and_reconnect(tmp_path):
    import threading
    listener = socket.socket()
    listener.bind(('127.0.0.1', 0))
    listener.listen(8)
    done = threading.Event()
    server_local = tmp_path/'server-local'
    receiver_local = tmp_path/'receiver-local'
    receiver_peer = tmp_path/'receiver-peer'
    thread = threading.Thread(target=mod.serve, args=(listener, 'secret', '1', '0', done, server_local), daemon=True)
    thread.start()
    address = listener.getsockname()
    try:
        assert mod.exchange(address, 'secret', '0', '1', .3, local_activity_file=receiver_local,
                            peer_activity_file=receiver_peer)
        assert not receiver_peer.exists()  # initial zero and heartbeats are not activity
        server_local.write_text('3\n')
        assert not mod.exchange(address, 'wrong', '0', '1', .3, local_activity_file=receiver_local,
                                peer_activity_file=receiver_peer)
        assert not receiver_peer.exists()
        assert mod.exchange(address, 'secret', '0', '1', .3, local_activity_file=receiver_local,
                            peer_activity_file=receiver_peer)
        assert receiver_peer.read_text() == '3\n'
        before = receiver_peer.stat().st_ino
        assert mod.exchange(address, 'secret', '0', '1', .3, local_activity_file=receiver_local,
                            peer_activity_file=receiver_peer)
        assert receiver_peer.stat().st_ino == before  # heartbeat does not rewrite sequence
        server_local.write_text('0\n')  # reset / restarted peer cannot forge fresh activity
        assert not mod.exchange(address, 'secret', '0', '1', .3, local_activity_file=receiver_local,
                                peer_activity_file=receiver_peer)
        assert receiver_peer.read_text() == '3\n'
        server_local.write_text('4\n')  # reconnect after a newer genuine event
        assert mod.exchange(address, 'secret', '0', '1', .3, local_activity_file=receiver_local,
                            peer_activity_file=receiver_peer)
        assert receiver_peer.read_text() == '4\n'
    finally:
        done.set(); listener.close(); thread.join(timeout=3)


def test_bad_activity_file_never_authenticates_or_writes_peer(tmp_path):
    import threading
    listener = socket.socket(); listener.bind(('127.0.0.1', 0)); listener.listen(4)
    done = threading.Event()
    server_local, receiver = tmp_path/'server-local', tmp_path/'receiver'
    server_local.write_text('bad')
    thread = threading.Thread(target=mod.serve, args=(listener, 'secret', '1', '0', done, server_local), daemon=True)
    thread.start()
    try:
        assert not mod.exchange(listener.getsockname(), 'secret', '0', '1', .3,
                                local_activity_file=tmp_path/'local', peer_activity_file=receiver)
        assert not receiver.exists()
    finally:
        done.set(); listener.close(); thread.join(timeout=3)


def test_two_real_peers_exchange_only_local_activity_and_reconnect(tmp_path):
    a, b = port(), port()
    while b == a: b = port()
    local0, remote0 = tmp_path/'local0', tmp_path/'remote0'
    local1, remote1 = tmp_path/'local1', tmp_path/'remote1'
    extra0 = ('--local-activity-file', str(local0), '--peer-activity-file', str(remote0))
    extra1 = ('--local-activity-file', str(local1), '--peer-activity-file', str(remote1))
    ps = []
    try:
        p0 = start(tmp_path, 0, a, b, 'token', 'r0', extra=extra0); ps.append(p0)
        p1 = start(tmp_path, 1, b, a, 'token', 'r1', extra=extra1); ps.append(p1)
        wait_for(lambda: (tmp_path/'r0').exists() and (tmp_path/'r1').exists())
        time.sleep(.2)
        assert not remote0.exists() and not remote1.exists()
        local1.write_text('1\n')
        wait_for(lambda: remote0.exists() and remote0.read_text() == '1\n')
        assert not remote1.exists()  # observed remote activity cannot echo
        p1.terminate(); p1.wait(timeout=3)
        time.sleep(.2)
        p1b = start(tmp_path, 1, b, a, 'token', 'r1b', extra=extra1); ps.append(p1b)
        wait_for(lambda: (tmp_path/'r1b').exists())
        assert remote0.read_text() == '1\n'
        local1.write_text('2\n')
        wait_for(lambda: remote0.read_text() == '2\n')
        assert not remote1.exists()
    finally:
        for p in ps:
            if p.poll() is None: p.terminate()
        for p in ps: p.wait(timeout=3)


def test_two_full_watchers_send_activity_without_echo(tmp_path):
    progress_script = SCRIPT.parent/'flash_next_progress_watch.py'
    a, b = port(), port()
    while b == a: b = port()
    local0, remote0 = tmp_path/'local0', tmp_path/'remote0'
    local1, remote1 = tmp_path/'local1', tmp_path/'remote1'
    pextra0 = ('--local-activity-file', str(local0), '--peer-activity-file', str(remote0))
    pextra1 = ('--local-activity-file', str(local1), '--peer-activity-file', str(remote1))
    ps = []
    try:
        p0 = start(tmp_path, 0, a, b, 'token', 'ready0', extra=pextra0); ps.append(p0)
        p1 = start(tmp_path, 1, b, a, 'token', 'ready1', extra=pextra1); ps.append(p1)
        wait_for(lambda: (tmp_path/'ready0').exists() and (tmp_path/'ready1').exists())
        for i, extra in enumerate((pextra0, pextra1)):
            child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)']); ps.append(child)
            log = tmp_path/f'train{i}.log'; log.touch()
            event = tmp_path/f'events{i}.jsonl'
            progress = subprocess.Popen([sys.executable, str(progress_script), '--pid', str(child.pid),
                '--train-log', str(log), '--events', str(event), '--interval-seconds', '.05',
                '--timeout-seconds', '6', '--io-threshold-bytes', '1048576', *extra],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            ps.append(progress)
        wait_for(lambda: all((tmp_path/f'events{i}.jsonl').exists() and
                             (tmp_path/f'events{i}.jsonl').stat().st_size > 0 for i in (0, 1)))
        (tmp_path/'train1.log').write_text('local node 1 actual activity\n')
        def received():
            rows = (tmp_path/'events0.jsonl').read_text().splitlines()
            import json
            return any(any(e['kind'] == 'peer_authenticated_activity' for e in json.loads(row)['evidence'])
                       for row in rows)
        wait_for(received)
        assert local1.exists() and not local0.exists()
        assert remote0.read_text().strip() == '1' and not remote1.exists()
    finally:
        for p in ps:
            if p.poll() is None: p.terminate()
        for p in ps: p.wait(timeout=3)
