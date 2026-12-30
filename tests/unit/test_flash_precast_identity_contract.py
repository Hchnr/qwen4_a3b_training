"""CPU-only contracts for the diagnostic QSA precast execution identity.

Exercises the actual rank barrier / peer admission on loopback, a guarded
registration with real Unix peer credentials, and WORLD2 Gloo mode agreement.
The synthetic credentials and data never authorize a training process.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SUP = ROOT / 'tools/experimental/diagnostic_supervision'
PYTHON = '/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python'
PRECAST = 'QWEN_FLASH_QSA_PRECAST_TEACHER'
QSA = 'QWEN_FLASH_QSA_DENSE_IMPLICIT'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PrecastIdentityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='precast-id-contract-', dir='/tmp')
        self.root = Path(self.tmp.name).resolve()
        self.mode = load('precast_test_mode', SUP / 'precast_mode.py')

    def tearDown(self):
        self.tmp.cleanup()

    def env(self, *, qsa='1', precast='0'):
        env = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'CUDA_VISIBLE_DEVICES': '',
               'PYTHONPATH': str(SUP), 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', QSA: qsa}
        if precast is not None:
            env[PRECAST] = precast
        return env

    def test_explicit_valid_and_invalid_mode_pairs(self):
        for qsa, precast in [('0', '0'), ('1', '0'), ('1', '1')]:
            self.assertEqual(self.mode.parse_mode(precast, qsa_mode=qsa), precast)
        for qsa, precast in [('0', '1'), ('1', None), ('1', ''), ('1', '2'), ('1', 1),
                             (None, '0'), ('2', '0')]:
            with self.subTest(qsa=qsa, precast=precast), self.assertRaises(ValueError):
                self.mode.parse_mode(precast, qsa_mode=qsa)
        with self.assertRaises(ValueError):
            self.mode.expected_from_environment({PRECAST: '0', 'EXPECTED': '1'},
                                                qsa_mode='1', expected_key='EXPECTED')

    def test_preflight_rejects_missing_invalid_or_wrong_dense_mode_before_io(self):
        module = load('precast_test_preflight', SUP / 'local_preflight.py')
        for qsa, precast in [(1, None), (1, 2), (0, 1), (1, True)]:
            with self.subTest(qsa=qsa, precast=precast), self.assertRaises(ValueError):
                module.run(SimpleNamespace(qsa_mode=qsa, precast_mode=precast))

    def test_preflight_identity_and_child_environments_bind_explicit_mode(self):
        module = load('precast_test_preflight_identity', SUP / 'local_preflight.py')
        for mode in (0, 1):
            with self.subTest(mode=mode):
                base = self.root / str(mode); base.mkdir()
                run, audit, baseline, checkpoint, source = [base / name for name in
                    ('run', 'audit', 'baseline', 'checkpoint', 'source')]
                for directory in (run, audit, baseline, checkpoint, source):
                    directory.mkdir()
                (run / 'source.sha256').write_text('synthetic\n')
                (baseline / 'world16-summary.json').write_text('{}')
                proof = base / 'proof.json'
                proof.write_text(json.dumps({'checkpoint': str(checkpoint), 'source': str(source)}))
                digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
                args = SimpleNamespace(precast_mode=mode, qsa_mode=1, run=str(run), audit=str(audit),
                    baseline=str(baseline), source_sha256=digest(run / 'source.sha256'),
                    baseline_sha256=digest(baseline / 'world16-summary.json'), python=module.EXPECTED_PYTHON,
                    ga_source_sha256='a'*64, ga_node0_sha256='b'*64, ga_node1_sha256='c'*64,
                    ga=4, node=0, proof=str(proof), proof_sha256=digest(proof), init=str(checkpoint),
                    hf_source=str(source), session='synthetic')
                seen = []
                def fake_command(argv, *, env=None, **_kwargs):
                    if env is not None:
                        seen.append((Path(argv[-1]).name, env.get(PRECAST), env.get(QSA)))
                    if argv[-1].endswith('environment_identity.py'):
                        return 'QWEN_ENV_IDENTITY_JSON=' + json.dumps({'python_executable': module.EXPECTED_PYTHON})
                    if argv[-1].endswith('proof-check.py'):
                        return 'GA4 BF16 PROOF, QSA MODE, NO-SAVE MFU WINDOW AND RECIPE PREFLIGHT PASS'
                    return ''
                fake_preflight = SimpleNamespace(data_checks=lambda *_: {},
                    gpu_inventory=lambda: (_ for _ in ()).throw(ValueError('synthetic no GPU')),
                    run=lambda *_: '')
                fake_monitor = SimpleNamespace(read_key_values=lambda *_: {}, read_pressure=lambda *_: {},
                                               read_scalar=lambda *_: 0)
                with patch.dict(sys.modules, {'preflight': fake_preflight, 'node_monitor': fake_monitor}), \
                        patch.object(sys, 'path', list(sys.path)), \
                        patch.object(module, 'command', side_effect=fake_command), \
                        patch.object(module, 'ga_data_command', return_value='{"status":"PASS","training_authorization":false}'), \
                        patch.object(module, 'validate_training_python'), \
                        patch.object(module, 'filesystem_type', return_value='ext4'), \
                        patch.object(module, 'writable_local'):
                    result = module.run(args)
                self.assertEqual(result['identity']['qsa_precast_mode'], mode)
                self.assertFalse(result['training_authorization'])
                self.assertEqual(seen, [('environment_identity.py', str(mode), '1'),
                                        ('proof-check.py', str(mode), '1')])

    def test_config_requires_explicit_mode_and_records_it(self):
        module = load('precast_test_config', SUP / 'make_guard_config.py')
        run = self.root / 'run'; run.mkdir()
        config = run / 'recipe.toml'; config.write_text('')
        checkpoint = self.root / 'checkpoint'; checkpoint.mkdir()
        proof = self.root / 'proof'; proof.write_text('{}')
        dest = self.root / 'guard.json'
        args = (str(dest), '0', '127.0.0.1', '39321', str(run), str(config),
                str(self.root / 'out'), '60', str(checkpoint), str(proof))
        for env in (self.env(precast=None), self.env(precast='2'), self.env(qsa='0', precast='1')):
            with patch.dict(os.environ, env, clear=True), self.assertRaises(ValueError):
                module.build(*args)
            self.assertFalse(dest.exists())
        with patch.dict(os.environ, self.env(precast='1'), clear=True):
            payload = module.build(*args)
        self.assertEqual(payload['qsa_precast_mode'], '1')
        self.assertEqual(json.loads(dest.read_text())['qsa_precast_mode'], '1')
        self.assertIn('--no-checkpoint', payload['module_args'])

    def test_local_guard_rejects_mismatch_before_launch(self):
        guard = SUP / 'runtime_guard.py'
        for i, (env_mode, cfg_mode) in enumerate([(None, '0'), ('bad', '0'), ('1', '0'), ('0', None)]):
            out = self.root / f'out-{i}'; out.mkdir()
            cfg = self.root / f'cfg-{i}.json'
            cfg.write_text(json.dumps({'local_world_size': 2, 'qsa_mode': '1',
                                       'qsa_precast_mode': cfg_mode}))
            result = subprocess.run([sys.executable, str(guard), str(out), str(cfg)],
                                    env=self.env(precast=env_mode), capture_output=True, timeout=15)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((out / 'guard.sock').exists())
            self.assertFalse((out / 'ranks-ready.json').exists())
            self.assertFalse((out / 'ready.json').exists())

    def test_rank_gate_rejects_missing_or_mixed_before_socket_and_training(self):
        if not os.access(PYTHON, os.X_OK):
            self.skipTest('pinned venv interpreter unavailable')
        for i, mode in enumerate([None, 'bad', '0']):
            marker = self.root / f'trained-{i}'
            module = self.root / f'fake_training_{i}.py'
            module.write_text(f'from pathlib import Path\nPath({str(marker)!r}).write_text("started")\n')
            env = self.env(precast=mode)
            env.update({'GUARD_EXPECTED_QSA_MODE': '1', 'GUARD_EXPECTED_QSA_PRECAST_MODE': '1',
                        'GUARD_SOCKET': str(self.root / 'never-opened.sock'), 'GUARD_MODULE': module.stem,
                        'GUARD_MODULE_ARGS': '[]', 'PYTHONPATH': f'{SUP}:{self.root}'})
            result = subprocess.run([PYTHON, str(SUP / 'rank_gate.py')], env=env,
                                    capture_output=True, timeout=15)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(marker.exists())

    def test_rank_gate_registers_actual_mode_before_go(self):
        if not os.access(PYTHON, os.X_OK):
            self.skipTest('pinned venv interpreter unavailable')
        marker = self.root / 'trained'
        (self.root / 'fake_training.py').write_text(
            f'from pathlib import Path\nPath({str(marker)!r}).write_text("started")\n')
        path = self.root / 'rank.sock'
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(str(path)); listener.listen(1); listener.settimeout(15)
            env = self.env(precast='1')
            env.update({'GUARD_EXPECTED_QSA_MODE': '1', 'GUARD_EXPECTED_QSA_PRECAST_MODE': '1',
                        'GUARD_SOCKET': str(path), 'GUARD_TOKEN': 'synthetic', 'LOCAL_RANK': '0',
                        'GUARD_MODULE': 'fake_training', 'GUARD_MODULE_ARGS': '[]',
                        'PYTHONPATH': f'{SUP}:{self.root}'})
            proc = subprocess.Popen([PYTHON, str(SUP / 'rank_gate.py')], env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                conn, _ = listener.accept()
                with conn:
                    msg = json.loads(conn.recv(4096))
                    self.assertEqual(msg, {'rank': 0, 'token': 'synthetic', 'qsa_mode': '1',
                                           'qsa_precast_mode': '1'})
                    self.assertFalse(marker.exists())
                    conn.sendall(b'GO\n')
                out, err = proc.communicate(timeout=15)
                self.assertEqual(proc.returncode, 0, (out, err))
                self.assertTrue(marker.exists())
            finally:
                if proc.poll() is None:
                    proc.kill(); proc.wait(timeout=5)

    def test_runtime_guard_rejects_one_mismatched_registration_without_go(self):
        runner = self.root / 'runner'; runner.mkdir()
        for name in ('runtime_guard.py', 'precast_mode.py'):
            shutil.copyfile(SUP / name, runner / name)
        # The fake agent forks real rank children, so SO_PEERCRED and parent PID
        # checks in the real guard are exercised without torchrun or a GPU.
        (runner / 'exec_agent.py').write_text('''import json, os, socket\nfrom pathlib import Path\nfor rank in range(2):\n pid=os.fork()\n if pid==0:\n  s=socket.socket(socket.AF_UNIX);s.connect(os.environ["GUARD_SOCKET"])\n  m={"rank":rank,"token":os.environ["GUARD_TOKEN"],"qsa_mode":"1","qsa_precast_mode":("0" if rank else "1")}\n  s.sendall((json.dumps(m)+"\\n").encode()); reply=s.recv(10)\n  if reply==b"GO\\n":Path(os.environ["TEST_OUT"],"rank%d-go"%rank).write_text("GO")\n  os._exit(0)\nwhile True:\n try:os.wait()\n except ChildProcessError:break\n''')
        out = self.root / 'guard-run'; out.mkdir()
        (out / 'supervisor.ready').touch()
        cfg = self.root / 'guard.json'
        cfg.write_text(json.dumps({'local_world_size': 2, 'qsa_mode': '1', 'qsa_precast_mode': '1',
                                   'absolute_timeout_seconds': 15, 'module': 'unused',
                                   'module_args': [], 'torchrun_args': []}))
        env = self.env(precast='1')
        env.update({'TEST_OUT': str(out), 'GUARD_ENABLE_TEST_INJECTION': '1',
                    'GUARD_TEST_DRAIN_TIMEOUT': '5'})
        result = subprocess.run([sys.executable, str(runner / 'runtime_guard.py'), str(out), str(cfg)],
                                env=env, capture_output=True, timeout=25)
        self.assertNotEqual(result.returncode, 0)
        record = json.loads((out / 'result.json').read_text())
        self.assertIn('rank registration rejected', record['failure'])
        self.assertTrue(record['tree_empty_echild'])
        self.assertFalse((out / 'ranks-ready.json').exists())
        self.assertFalse((out / 'ready.json').exists())
        self.assertFalse(list(out.glob('rank*-go')))

    def barrier_fixture(self, values):
        runs, activities = [], []
        for node, value in enumerate(values):
            run = self.root / f'run-{node}'; activity = self.root / f'activity-{node}'
            run.mkdir(); activity.mkdir(); runs.append(run); activities.append(activity)
            (run / 'source.sha256').write_text('synthetic source manifest\n')
            identity = {'ga': 4, 'qsa_mode': 1, 'qsa_precast_mode': int(value),
                        'source_sha256': hashlib.sha256((run / 'source.sha256').read_bytes()).hexdigest()}
            (run / f'fresh-preflight-node{node}.json').write_text(json.dumps(
                {'status': 'PASS', 'training_authorization': False, 'identity': identity}))
            (activity / 'ranks-ready.json').write_text(json.dumps(
                {'registered': list(range(8)), 'qsa_mode': '1', 'qsa_precast_mode': value}))
        return runs, activities

    def run_peer_barriers(self, values):
        runs, activities = self.barrier_fixture(values)
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]
        procs = []
        try:
            for node, value in enumerate(values):
                env = self.env(precast=value)
                env.update({'QWEN_BARRIER_TEST_ENABLE': '1', 'QWEN_BARRIER_TEST_TIMEOUT': '8'})
                args = [sys.executable, str(SUP / 'rank_start_barrier.py'), str(node), '127.0.0.1',
                        str(port), 'ab' * 32, str(runs[node]), str(activities[node]), '1', value]
                procs.append(subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE))
            results = [p.communicate(timeout=15) for p in procs]
            return [p.returncode for p in procs], results, activities
        finally:
            for proc in procs:
                if proc.poll() is None:
                    proc.kill(); proc.wait(timeout=5)

    def test_peer_different_modes_refuse_admission_and_no_go(self):
        codes, results, activities = self.run_peer_barriers(('0', '1'))
        self.assertTrue(all(code != 0 for code in codes), (codes, results))
        for activity in activities:
            self.assertFalse(list(activity.rglob('diagnostic-admission-*.ok')))
        self.assertTrue(all(b'AUTHENTICATED_WORLD16_RANKS_READY' not in out for out, _ in results))

    def test_peer_equal_modes_complete_admission(self):
        codes, results, activities = self.run_peer_barriers(('1', '1'))
        self.assertEqual(codes, [0, 0], results)
        for activity in activities:
            records = sorted(activity.rglob('diagnostic-admission-*.ok'))
            self.assertEqual(len(records), 2)
            self.assertTrue(all(json.loads(path.read_text())['identity']['qsa_precast_mode'] == '1'
                                for path in records))

    def test_local_barrier_refuses_forged_rank_or_preflight_mode(self):
        runs, activities = self.barrier_fixture(('1', '1'))
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]
        ready_path = activities[0] / 'ranks-ready.json'
        preflight_path = runs[0] / 'fresh-preflight-node0.json'
        ready = json.loads(ready_path.read_text()); preflight = json.loads(preflight_path.read_text())
        cases = [({'registered': list(range(8)), 'qsa_mode': '1'}, preflight),
                 (dict(ready, qsa_precast_mode='0'), preflight),
                 (ready, dict(preflight, identity={k: v for k, v in preflight['identity'].items()
                                                  if k != 'qsa_precast_mode'})),
                 (ready, dict(preflight, identity=dict(preflight['identity'], qsa_precast_mode=True))),
                 (ready, dict(preflight, training_authorization=True))]
        env = self.env(precast='1')
        env.update({'QWEN_BARRIER_TEST_ENABLE': '1', 'QWEN_BARRIER_TEST_TIMEOUT': '2'})
        for fake_ready, fake_preflight in cases:
            ready_path.write_text(json.dumps(fake_ready)); preflight_path.write_text(json.dumps(fake_preflight))
            args = [sys.executable, str(SUP / 'rank_start_barrier.py'), '0', '127.0.0.1', str(port),
                    'ab' * 32, str(runs[0]), str(activities[0]), '1', '1']
            result = subprocess.run(args, env=env, capture_output=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((activities[0] / 'rank-admission').exists())
            self.assertNotIn(b'AUTHENTICATED_WORLD16_RANKS_READY', result.stdout)

    def test_admission_snapshot_matches_c26(self):
        expected = 'af02605eaff2f6ae3410b96f984b960e8afee1aac40715f4e8d20b5643a2053d'
        self.assertEqual(hashlib.sha256((SUP / 'admission.py').read_bytes()).hexdigest(), expected)

    def test_world2_gloo_rejects_mixed_modes_on_both_ranks(self):
        try:
            import torch.distributed as dist
        except ImportError:
            self.skipTest('PyTorch unavailable')
        if not dist.is_available() or not dist.is_gloo_available():
            self.skipTest('Gloo unavailable')
        worker = self.root / 'gloo.py'
        worker.write_text('''import importlib.util,json,os,sys\nimport torch.distributed as d\nfrom pathlib import Path\nfrom datetime import timedelta\nr=int(sys.argv[1]);init=sys.argv[2];out=Path(sys.argv[3]);m=sys.argv[4]\ns=importlib.util.spec_from_file_location("wm",sys.argv[5]);x=importlib.util.module_from_spec(s);s.loader.exec_module(x)\nd.init_process_group("gloo",init_method=init,rank=r,world_size=2,timeout=timedelta(seconds=25))\ntry:\n try:\n  x.verify_world_modes(d,True,True,(m=="mixed" and r==1));result="accepted"\n except ValueError:result="rejected"\n (out/(str(r)+".json")).write_text(json.dumps({"result":result}))\nfinally:d.destroy_process_group()\n''')
        for mode in ('same', 'mixed'):
            directory = self.root / mode; directory.mkdir()
            init = 'file://' + str(directory / 'rendezvous')
            procs = [subprocess.Popen([sys.executable, str(worker), str(rank), init, str(directory), mode,
                                       str(ROOT / 'src/qwen_sft/megatron/flash_next/world_modes.py')],
                                      env=self.env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                     for rank in range(2)]
            try:
                result = [p.communicate(timeout=60) for p in procs]
                self.assertEqual([p.returncode for p in procs], [0, 0], result)
                expected = 'accepted' if mode == 'same' else 'rejected'
                self.assertEqual([json.loads((directory / f'{r}.json').read_text())['result'] for r in range(2)],
                                 [expected, expected])
            finally:
                for p in procs:
                    if p.poll() is None:
                        p.kill(); p.wait(timeout=5)


if __name__ == '__main__':
    unittest.main()
