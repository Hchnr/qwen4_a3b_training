"""CPU-only contracts for the isolated two-node tiny control plane."""
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import textwrap
import threading
import time
import unittest
from unittest.mock import patch


CONTRACT = Path(__file__).resolve().parents[1] / 'contract'
sys.path.insert(0, str(CONTRACT))
spec = importlib.util.spec_from_file_location('owner_mfsdp_tiny_node_guard', CONTRACT / 'owner_mfsdp_tiny_node_guard.py')
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)

TOKEN = b'\x51' * 32  # deterministic test-only value, never an actual run secret


def identity(**changes):
    value = {'version': 'owner-mfsdp-tiny-v1', 'session': '1' * 64, 'arm': 'A1',
             'source_sha256': '2' * 64, 'config_sha256': '3' * 64,
             'python_sha256': '4' * 64, 'megatron_sha256': '5' * 64,
             'runtime_sha256': '6' * 64, 'mapping_sha256': '7' * 64,
             'ptxas_path': '/tmp/mock-ptxas', 'ptxas_sha256': '8' * 64, 'ptxas_version': 'V13.2.78',
             'cuda_include_path': '/tmp/mock-cuda-include', 'cuda_headers_sha256': '9' * 64,
             'cc_path': '/tmp/mock-cc', 'cc_sha256': 'a' * 64,
             'master_addr': '127.0.0.1', 'master_port': 29530, 'control_port': 29531,
             'world_size': 4, 'local_world_size': 2, 'no_checkpoint': True,
             'synthetic_only': True, 'timeout_seconds': 60}
    value.update(changes)
    return value


def run_exchange(left_identity=None, right_identity=None, left_token=TOKEN, right_token=TOKEN,
                 left_preflight=None, right_preflight=None):
    sockets = socket.socketpair()
    for sock in sockets:
        sock.settimeout(3)
    identities = (left_identity or identity(), right_identity or identity())
    def preflight(node):
        keys = ('source_sha256', 'config_sha256', 'python_sha256',
                'megatron_sha256', 'runtime_sha256', 'mapping_sha256', 'ptxas_sha256',
                'cuda_headers_sha256', 'cc_sha256')
        return {'status': 'PASS', 'node': node, 'no_checkpoint': True,
                'synthetic_only': True, 'hashes': {k: identities[node][k] for k in keys},
                'final_host': {'headroom': 1}}
    preflights = (left_preflight if left_preflight is not None else preflight(0),
                  right_preflight if right_preflight is not None else preflight(1))
    tokens = (left_token, right_token)
    results = [None, None]

    def run(node):
        try:
            results[node] = ('ok', guard.authenticated_exchange(
                sockets[node], tokens[node], node, identities[node], preflights[node]))
        except Exception as exc:
            results[node] = ('error', type(exc).__name__)
        finally:
            sockets[node].close()

    threads = [threading.Thread(target=run, args=(node,), daemon=True) for node in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
    if any(thread.is_alive() for thread in threads):
        for sock in sockets:
            sock.close()
        raise AssertionError('authenticated exchange failed to terminate')
    return results


class LockContract(unittest.TestCase):
    def test_locks_held_for_all_names_and_released_on_close(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            held = guard.lock_devices([0, 1], root)
            try:
                self.assertGreaterEqual(len(held), 12)
                for filename in ('qwen-selective-gpu0.lock', 'qwen-expert-retain-gpu1.lock',
                                 'qwen-flash-next-gpu01.lock', 'qwen-qsa-gpu01.lock'):
                    fd = os.open(root / filename, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
                    try:
                        with self.assertRaises(BlockingIOError):
                            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    finally:
                        os.close(fd)
            finally:
                for fd in held:
                    os.close(fd)
            again = guard.lock_devices([0, 1], root)
            for fd in again:
                os.close(fd)

    def test_conflict_rolls_back_all_previously_acquired_locks(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            blocker = os.open(root / 'qwen-qsa-gpu01.lock', os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(blocker, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                with self.assertRaises(BlockingIOError):
                    guard.lock_devices([0, 1], root)
                fd = os.open(root / 'qwen-expert-retain-gpu0.lock', os.O_RDWR)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally:
                    os.close(fd)
            finally:
                os.close(blocker)

    def test_symlink_lock_refused_and_prior_locks_released(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            destination = root / 'not-a-lock'
            destination.write_text('sentinel')
            (root / 'qwen-qsa-gpu01.lock').symlink_to(destination)
            with self.assertRaises(OSError):
                guard.lock_devices([0, 1], root)
            self.assertEqual(destination.read_text(), 'sentinel')
            fd = os.open(root / 'qwen-expert-retain-gpu0.lock', os.O_RDWR)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(fd)


class AdmissionContract(unittest.TestCase):
    def test_identity_requires_exact_synthetic_no_save_world4(self):
        self.assertEqual(guard.check_identity(identity())['world_size'], 4)
        for changed in ({'no_checkpoint': False}, {'synthetic_only': False}, {'world_size': True},
                        {'local_world_size': 4}, {'master_port': 29531}, {'mapping_sha256': 'x' * 64},
                        {'arm': 'resume'}, {'timeout_seconds': 29}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                guard.check_identity(identity(**changed))
        extra = identity(); extra['unexpected'] = 'extra'
        with self.assertRaises(ValueError):
            guard.check_identity(extra)

    def test_authenticated_pair_accepts_equal_identities_and_own_preflights(self):
        rows = run_exchange()
        self.assertEqual([row[0] for row in rows], ['ok', 'ok'])
        self.assertEqual(rows[0][1]['local_preflight_sha256'], rows[1][1]['peer_preflight_sha256'])
        self.assertEqual(rows[1][1]['local_preflight_sha256'], rows[0][1]['peer_preflight_sha256'])

    def test_peer_identity_mismatches_reject_both(self):
        for changed in ({'arm': 'B'}, {'mapping_sha256': '8' * 64},
                        {'source_sha256': '9' * 64}, {'session': 'a' * 64},
                        {'config_sha256': 'b' * 64}):
            with self.subTest(changed=changed):
                rows = run_exchange(right_identity=identity(**changed))
                self.assertEqual([row[0] for row in rows], ['error', 'error'])

    def test_bad_secret_and_failed_preflight_reject_both(self):
        rows = run_exchange(right_token=b'\x52' * 32)
        self.assertEqual([row[0] for row in rows], ['error', 'error'])
        rows = run_exchange(right_preflight={'status': 'FAIL'})
        self.assertEqual([row[0] for row in rows], ['error', 'error'])

    def test_mismatched_local_preflight_rejected(self):
        keys = ('source_sha256', 'config_sha256', 'python_sha256',
                'megatron_sha256', 'runtime_sha256', 'mapping_sha256', 'ptxas_sha256',
                'cuda_headers_sha256', 'cc_sha256')
        base = {'status': 'PASS', 'node': 1, 'no_checkpoint': True,
                'synthetic_only': True, 'hashes': {k: identity()[k] for k in keys},
                'final_host': {'headroom': 1}}
        for change in ({'node': 0}, {'no_checkpoint': False}, {'synthetic_only': False},
                       {'final_host': None}, {'hashes': {**base['hashes'], 'mapping_sha256': '8' * 64}}):
            with self.subTest(change=change):
                rows = run_exchange(right_preflight={**base, **change})
                self.assertEqual([row[0] for row in rows], ['error', 'error'])

    def test_truncated_and_oversized_admission_frames_rejected(self):
        for message, exception in ((b'{"payload":', ConnectionError),
                                   (b'x' * (guard.MAX_FRAME + 1), ValueError)):
            with self.subTest(size=len(message)):
                sender, receiver = socket.socketpair()
                try:
                    receiver.settimeout(3)
                    sender.sendall(message)
                    sender.shutdown(socket.SHUT_WR)
                    with self.assertRaises(exception):
                        guard.receive_one(receiver, TOKEN)
                finally:
                    sender.close(); receiver.close()

    def test_source_tree_hash_changes_and_symlink_rejected(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            (root / 'source.py').write_text('one\n')
            first = guard.tree_hash(root, ('source.py',))
            self.assertEqual(first, guard.tree_hash(root, ('source.py',)))
            (root / 'source.py').write_text('two\n')
            self.assertNotEqual(first, guard.tree_hash(root, ('source.py',)))
            (root / 'link.py').symlink_to(root / 'source.py')
            with self.assertRaises(ValueError):
                guard.tree_hash(root, ('link.py',))


class LocalReportContract(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(dir='/tmp', prefix='owner-reports-unit-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.reports = {}
        for rank in (2, 3):
            report = {'status': 'PASS', 'rank': rank, 'ep_rank': rank % 2,
                      'arm': identity()['arm'], 'config_sha256': identity()['config_sha256'],
                      'mapping_sha256': identity()['mapping_sha256'],
                      'routes': {str(layer): 2 for layer in range(49)},
                      'results': [{'step': 1, 'tokens': 8, 'loss': 1.5},
                                  {'step': 2, 'tokens': 9, 'loss': 1.25}]}
            self.reports[rank] = report
            self.write_report(rank)
            for suffix in ('bin', 'json'):
                (self.root / f'tensors-rank-{rank}.{suffix}').write_text('test-only')

    def write_report(self, rank):
        (self.root / f'owner-tiny-rank-{rank}.json').write_text(json.dumps(self.reports[rank]))

    def test_complete_reports_pass(self):
        records = guard.validate_local_reports(1, identity(), self.root)
        self.assertEqual([record['rank'] for record in records], [2, 3])
        self.assertTrue(all(len(record['sha256']) == 64 for record in records))

    def test_missing_report_and_archive_rejected(self):
        report = self.root / 'owner-tiny-rank-2.json'
        report.unlink()
        with self.assertRaises(ValueError):
            guard.validate_local_reports(1, identity(), self.root)
        self.write_report(2)
        (self.root / 'tensors-rank-3.bin').unlink()
        with self.assertRaises(ValueError):
            guard.validate_local_reports(1, identity(), self.root)

    def test_identity_nan_and_incomplete_routes_rejected(self):
        for field, value in (('arm', 'B'), ('rank', 0), ('config_sha256', '0' * 64),
                             ('mapping_sha256', '0' * 64)):
            with self.subTest(field=field):
                old = self.reports[2][field]
                self.reports[2][field] = value
                self.write_report(2)
                with self.assertRaises(ValueError):
                    guard.validate_local_reports(1, identity(), self.root)
                self.reports[2][field] = old
        self.reports[2]['results'][1]['loss'] = float('nan')
        self.write_report(2)
        with self.assertRaises(ValueError):
            guard.validate_local_reports(1, identity(), self.root)
        self.reports[2]['results'][1]['loss'] = 1.25
        self.reports[2]['routes'].pop('48')
        self.write_report(2)
        with self.assertRaises(ValueError):
            guard.validate_local_reports(1, identity(), self.root)


class PeerMonitorContract(unittest.TestCase):
    def setUp(self):
        self.sockets = socket.socketpair()
        self.monitors = [guard.PeerMonitor(self.sockets[node], TOKEN, node, identity()) for node in (0, 1)]

    def tearDown(self):
        for sock in self.sockets:
            sock.close()

    def test_healthy_completion_both_acknowledge(self):
        results = [None, None]

        def finish(node):
            try:
                results[node] = self.monitors[node].finish(True)
            except Exception as exc:
                results[node] = type(exc).__name__

        threads = [threading.Thread(target=finish, args=(node,), daemon=True) for node in (0, 1)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(results, [True, True])

    def test_explicit_peer_failure_and_eof_fail_closed(self):
        self.assertFalse(self.monitors[0].finish(False))
        with self.assertRaises(RuntimeError):
            self.monitors[1].poll()
        self.sockets[0].close()
        with self.assertRaises(ConnectionError):
            self.monitors[1].poll()

    def test_partial_frame_then_completion(self):
        class Capture:
            data = b''
            def sendall(self, value):
                self.data += value
        capture = Capture()
        frame = {'kind': 'heartbeat', 'node': 0, 'run': self.monitors[1].run, 'seq': 1}
        guard.send_frame(capture, TOKEN, frame)
        midpoint = len(capture.data) // 2
        self.sockets[0].sendall(capture.data[:midpoint])
        self.monitors[1].poll()
        self.assertEqual(self.monitors[1].peer_seq, 0)
        self.sockets[0].sendall(capture.data[midpoint:])
        self.monitors[1].poll()
        self.assertEqual(self.monitors[1].peer_seq, 1)

    def test_replayed_or_foreign_sequence_rejected(self):
        frame = {'kind': 'heartbeat', 'node': 0, 'run': self.monitors[1].run, 'seq': 1}
        guard.send_frame(self.sockets[0], TOKEN, frame)
        self.monitors[1].poll()
        guard.send_frame(self.sockets[0], TOKEN, frame)
        with self.assertRaises(ValueError):
            self.monitors[1].poll()

    def test_wrong_identity_and_expired_heartbeat_rejected(self):
        frame = {'kind': 'heartbeat', 'node': 0, 'run': 'f' * 64, 'seq': 1}
        guard.send_frame(self.sockets[0], TOKEN, frame)
        with self.assertRaises(ValueError):
            self.monitors[1].poll()
        self.monitors[1].buffer.clear()
        now = guard.time.monotonic()
        self.monitors[1].last_recv = now - 16
        self.monitors[1].last_send = now
        with self.assertRaises(TimeoutError):
            self.monitors[1].poll()


GUARD_PROCESS = textwrap.dedent('''
    import hashlib, json, os, subprocess, sys, time
    from pathlib import Path
    import owner_mfsdp_tiny_node_guard as guard

    mode, directory = sys.argv[1], Path(sys.argv[2])
    lock_root = directory / 'locks'; lock_root.mkdir()
    session = hashlib.sha256(os.urandom(32)).hexdigest()
    marker = Path('/tmp') / ('owner-mfsdp-tiny-session-' + session)
    ident = {'version':'owner-mfsdp-tiny-v1','session':session,'arm':'A1',
        'source_sha256':'2'*64,'config_sha256':'3'*64,'python_sha256':'4'*64,
        'megatron_sha256':'5'*64,'runtime_sha256':'6'*64,'mapping_sha256':'7'*64,
        'ptxas_path':'/tmp/mock-ptxas','ptxas_sha256':'8'*64,'ptxas_version':'V13.2.78',
        'cuda_include_path':'/tmp/mock-cuda-include','cuda_headers_sha256':'9'*64,
        'cc_path':'/tmp/mock-cc','cc_sha256':'a'*64,
        'master_addr':'127.0.0.1','master_port':29530,'control_port':29531,
        'world_size':4,'local_world_size':2,'no_checkpoint':True,
        'synthetic_only':True,'timeout_seconds':60}
    config = directory / 'config.json'; config.write_text('{}')
    spawned = directory / 'spawned'
    class Sock:
        def close(self): pass
    class Monitor:
        def __init__(self, *_args): pass
        def poll(self):
            if mode == 'peer_disconnect': raise ConnectionError('injected peer disconnect')
        def send(self, *_args, **_kwargs): pass
        def finish(self, ok): return ok
    guard.acquire_locks = lambda devices: guard.lock_devices(devices, lock_root)
    guard.host_preflight = lambda: {'headroom': 1}
    guard.ensure_gpu_idle = lambda _devices: None
    guard.ensure_running_gpu_exclusive = lambda _devices: None
    guard.validate_runtime_origins = lambda *_args: {
        'runtime_sha256': ident['runtime_sha256'], 'origins': {'mock': 'isolated-test'}}
    guard.validate_ptxas = lambda _identity: {key: ident[key] for key in
                                              ('ptxas_sha256', 'ptxas_path', 'ptxas_version')}
    guard.validate_cuda_headers = lambda _identity: {key: ident[key] for key in
        ('cuda_include_path', 'cuda_headers_sha256', 'cc_path', 'cc_sha256')}
    guard.validate_driver_compile = lambda *_args: {'status': 'PASS', 'driver_sha256': '9'*64}
    guard.connect_peer = lambda *_args, **_kwargs: Sock()
    guard.PeerMonitor = Monitor
    guard.source_preflight = lambda *_args: {'source_sha256': ident['source_sha256']}
    guard.authenticated_exchange = lambda *_args: {'peer': 'verified'}
    if mode == 'manifest_fail':
        def manifest_fail(*_args): raise ValueError('injected manifest mismatch')
        guard.source_preflight = manifest_fail
    if mode == 'auth_fail':
        def auth_fail(*_args): raise ValueError('injected auth failure')
        guard.authenticated_exchange = auth_fail
    actual_runner = guard._run_subreaped
    def synthetic_runner(_command, env, output, _timeout, **kwargs):
        expected = directory / 'out'
        for key, name in [('PYTHONPYCACHEPREFIX', 'pycache'), ('TRITON_CACHE_DIR', 'triton-cache'), ('TMPDIR', 'tmp')]:
            assert Path(env[key]) == expected / name and (expected / name).is_dir()
        spawned.write_text('started')
        if mode in ('lock_until_echild', 'drain_retry'):
            subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(3)'])
            if mode == 'drain_retry':
                raise RuntimeError('injected runner failure')
            return 1, {'tree_empty_echild':False, 'timed_out':True, 'interrupted':False,
                       'health_abort':False}
        if mode in ('detached_timeout', 'detached_nonzero'):
            grandchild_file = directory / 'grandchild-pid'
            action = ("import os,signal,time,pathlib\\n"
                      "signal.signal(signal.SIGTERM, signal.SIG_IGN)\\n"
                      "p=os.fork()\\n"
                      "if p == 0:\\n"
                      " os.setsid()\\n"
                      " pathlib.Path(%r).write_text(str(os.getpid()))\\n"
                      " while True: time.sleep(1)\\n"
                      "while not pathlib.Path(%r).exists(): time.sleep(.01)\\n"
                      % (str(grandchild_file), str(grandchild_file)))
            action += ('while True: time.sleep(1)\\n' if mode == 'detached_timeout'
                       else 'raise SystemExit(7)\\n')
            def wait_for_grandchild_ready():
                end = time.monotonic() + 15
                while not grandchild_file.exists():
                    if time.monotonic() >= end: raise TimeoutError('detached child did not report READY')
                    time.sleep(.01)
                if kwargs.get('healthcheck'):
                    kwargs['healthcheck']()
            return actual_runner([sys.executable, '-c', action], env, output,
                                 .8 if mode == 'detached_timeout' else 10,
                                 grace_seconds=.2, drain_seconds=5, healthcheck=wait_for_grandchild_ready)
        action = ('raise SystemExit(7)' if mode == 'child_failure' else
                  'import time; time.sleep(30)' if mode in ('peer_disconnect','timeout') else
                  'raise SystemExit(0)')
        return actual_runner([sys.executable,'-c',action], env, output,
                             0.6 if mode == 'timeout' else 10,
                             grace_seconds=.2, drain_seconds=5, healthcheck=kwargs.get('healthcheck'))
    guard._run_subreaped = synthetic_runner
    if mode in ('lock_until_echild', 'drain_retry'):
        original_drain = guard.drain_owned_children
        calls = [0]
        def controlled_drain(*_args, **_kwargs):
            calls[0] += 1
            (directory / 'drain-entered').write_text(str(calls[0]))
            end = time.monotonic() + 10
            while not (directory / 'allow-drain').exists():
                if time.monotonic() >= end: raise TimeoutError('test release absent')
                time.sleep(.02)
            if mode == 'drain_retry' and calls[0] == 1:
                raise RuntimeError('injected cleanup failure')
            if mode == 'drain_retry' and calls[0] == 2:
                (directory / 'retry-entered').write_text('retry')
                end = time.monotonic() + 10
                while not (directory / 'allow-retry').exists():
                    if time.monotonic() >= end: raise TimeoutError('test retry release absent')
                    time.sleep(.02)
            original_drain(grace_seconds=.2)
        guard.drain_owned_children = controlled_drain
    try:
        try:
            result = guard.guard_run(node=0, identity=ident, token=b'X'*32, devices=[0,1],
                                     root=directory, config=config, python=sys.executable,
                                     megatron_root=directory, runtime_root=directory, out=directory/'out')
            report = {'result':result, 'spawned':spawned.exists()}
        except Exception as exc:
            report = {'exception':type(exc).__name__, 'spawned':spawned.exists()}
        print(json.dumps(report, sort_keys=True), flush=True)
    finally:
        marker.unlink(missing_ok=True)
''')


class GuardProcessContract(unittest.TestCase):
    """Guard/reaper calls are isolated so waitpid(-1) cannot reap test siblings."""
    def launch(self, mode, directory):
        env = {**os.environ, 'PYTHONPATH': str(CONTRACT), 'PYTHONDONTWRITEBYTECODE': '1'}
        return subprocess.Popen([sys.executable, '-c', GUARD_PROCESS, mode, str(directory)],
                                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def run_case(self, mode):
        with TemporaryDirectory(dir='/tmp', prefix='owner-guard-unit-') as path:
            process = self.launch(mode, Path(path))
            try:
                stdout, stderr = process.communicate(timeout=20)
            except subprocess.TimeoutExpired:
                process.terminate()
                stdout, stderr = process.communicate(timeout=10)
                self.fail(f'isolated guard did not finish for {mode}: {stderr}')
            self.assertEqual(process.returncode, 0, stderr)
            return json.loads(stdout.strip().splitlines()[-1])

    def test_local_manifest_and_peer_auth_failure_never_spawn(self):
        for mode in ('manifest_fail', 'auth_fail'):
            with self.subTest(mode=mode):
                result = self.run_case(mode)
                self.assertEqual(result, {'exception': 'ValueError', 'spawned': False})

    def test_peer_disconnect_terminates_only_owned_child_and_fails(self):
        unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
        try:
            report = self.run_case('peer_disconnect')
            self.assertIsNone(unrelated.poll(), 'guard killed an unrelated sibling process')
        finally:
            unrelated.terminate()
            unrelated.wait(timeout=5)
        result = report['result']
        self.assertTrue(report['spawned'])
        self.assertEqual(result['status'], 'FAIL')
        self.assertTrue(result['cleanup']['health_abort'])
        self.assertTrue(result['cleanup']['tree_empty_echild'])
        self.assertTrue(any('ConnectionError' in row for row in result['health_failure']))

    def test_nonzero_child_and_timeout_fail_but_reach_echild(self):
        for mode in ('child_failure', 'timeout'):
            with self.subTest(mode=mode):
                result = self.run_case(mode)['result']
                self.assertEqual(result['status'], 'FAIL')
                self.assertTrue(result['cleanup']['tree_empty_echild'])
                if mode == 'timeout':
                    self.assertTrue(result['cleanup']['timed_out'])
                    self.assertEqual(result['exit_code'], 124)
                else:
                    self.assertEqual(result['exit_code'], 7)
                    self.assertFalse(result['cleanup']['timed_out'])

    def test_detached_term_ignoring_grandchild_adopted_signalled_and_reaped(self):
        for mode in ('detached_timeout', 'detached_nonzero'):
            with self.subTest(mode=mode), TemporaryDirectory(dir='/tmp', prefix='owner-guard-unit-') as path:
                root = Path(path)
                process = self.launch(mode, root)
                try:
                    stdout, stderr = process.communicate(timeout=20)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    stdout, stderr = process.communicate(timeout=10)
                    self.fail(f'isolated guard did not finish: {stderr}')
                self.assertEqual(process.returncode, 0, stderr)
                result = json.loads(stdout.strip().splitlines()[-1])['result']
                self.assertEqual(result['status'], 'FAIL')
                self.assertEqual(result['exit_code'], 124 if mode == 'detached_timeout' else 7)
                self.assertTrue(result['cleanup']['tree_empty_echild'])
                self.assertEqual(result['cleanup']['adopted_children_signalled'], 1)
                self.assertEqual(result['cleanup']['adopted_children_reaped'], 1)
                pid = int((root / 'grandchild-pid').read_text())
                self.assertFalse(Path(f'/proc/{pid}').exists(), 'detached adopted child remains')

    def test_locks_held_until_echild_even_after_cleanup_error(self):
        for mode in ('lock_until_echild', 'drain_retry'):
            with self.subTest(mode=mode), TemporaryDirectory(dir='/tmp', prefix='owner-guard-unit-') as path:
                root = Path(path)
                process = self.launch(mode, root)
                release = root / 'allow-drain'
                try:
                    deadline = time.monotonic() + 12
                    while not (root / 'drain-entered').exists() and process.poll() is None and time.monotonic() < deadline:
                        time.sleep(.02)
                    self.assertTrue((root / 'drain-entered').exists(), 'guard did not enter owned-child drain')
                    lockfile = root / 'locks' / 'qwen-selective-gpu0.lock'
                    fd = os.open(lockfile, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
                    try:
                        with self.assertRaises(BlockingIOError):
                            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    finally:
                        os.close(fd)
                    release.write_text('continue')
                    if mode == 'drain_retry':
                        deadline = time.monotonic() + 12
                        while not (root / 'retry-entered').exists() and process.poll() is None and time.monotonic() < deadline:
                            time.sleep(.02)
                        self.assertTrue((root / 'retry-entered').exists(), 'guard did not retry cleanup')
                        fd = os.open(lockfile, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
                        try:
                            with self.assertRaises(BlockingIOError):
                                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        finally:
                            os.close(fd)
                        (root / 'allow-retry').write_text('continue')
                    stdout, stderr = process.communicate(timeout=15)
                    self.assertEqual(process.returncode, 0, stderr)
                    report = json.loads(stdout.strip().splitlines()[-1])
                    self.assertTrue(report['spawned'])
                    self.assertNotEqual(report.get('result', {}).get('status'), 'PASS')
                    fd = os.open(lockfile, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    finally:
                        os.close(fd)
                    if mode == 'drain_retry':
                        self.assertIn('cleanup retry while holding locks', stderr)
                finally:
                    release.touch(exist_ok=True)
                    (root / 'allow-retry').touch(exist_ok=True)
                    if process.poll() is None:
                        try:
                            process.communicate(timeout=8)
                        except subprocess.TimeoutExpired:
                            process.terminate()
                            process.communicate(timeout=8)


if __name__ == '__main__':
    unittest.main()
