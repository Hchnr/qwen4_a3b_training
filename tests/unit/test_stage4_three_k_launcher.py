import importlib.util
from contextlib import nullcontext
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch


class ThreeKLauncherTest(unittest.TestCase):
    def test_preflight_rejects_wrong_nonce_or_precast_before_resource_io(self):
        from tools.experimental.diagnostic_supervision import three_k_preflight
        for nonce, precast in (('bad', 0), ('a' * 64, 1)):
            with self.subTest(nonce=nonce, precast=precast):
                with patch.object(three_k_preflight, 'command') as command:
                    with self.assertRaisesRegex(ValueError, 'identity rejected'):
                        three_k_preflight.run(SimpleNamespace(nonce=nonce, precast_mode=precast, omp_threads=8,steps=1))
                    command.assert_not_called()

    def test_two_preflights_feed_guarded_3k_command(self):
        launcher_path = (Path(__file__).resolve().parents[2] /
                         'tools/experimental/diagnostic_supervision/three_k_launcher.py')
        admission = MagicMock()
        admission.load_token.return_value = bytes.fromhex('a' * 64)
        preflight = MagicMock()
        preflight.run.return_value = {'status': 'PASS', 'identity': {'mode': '3k'}}
        reaper = MagicMock()
        reaper.run_guarded.return_value = (0, {'rescued': False, 'errors': [], 'timed_out': False})
        finish = MagicMock()
        finish.local_evidence.return_value = {'node': 0}
        finish.exchange.return_value = ({'node': 1}, None)
        finish.record.return_value = {'status': 'BOTH_LAUNCHERS_EXIT_ZERO_PENDING_INDEPENDENT_COLLECTION'}
        locks = MagicMock(); locks.hold.return_value = nullcontext()
        spec = importlib.util.spec_from_file_location('three_k_launcher_test', launcher_path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict('sys.modules', {'admission': admission, 'three_k_preflight': preflight,
                                       'outer_reaper': reaper, 'finish': finish, 'three_k_gpu_locks': locks}):
            spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory(prefix='three-k-launch-test-', dir='/tmp') as run:
            args = SimpleNamespace(run=run, node=0, precast_mode=0, qsa_mode=0,
                rendezvous_port=24000, token_file='token', master_host='master',
                init='/checkpoint', proof='/proof', nonce='b' * 64, omp_threads=8,phase_trace=True,steps=1,
                prewarm_token_dp=True)
            with patch.dict('os.environ', {}, clear=True):
                self.assertEqual(module.launch(args), 0)
            self.assertEqual(preflight.run.call_count, 2)
            locks.hold.assert_called_once()
            self.assertEqual(admission.run.call_count, 2)
            command, env, *_ = reaper.run_guarded.call_args.args
            self.assertIn('configs/run/flash_next_16gpu_3k_frozen_engram_bucketed_ga2_research.toml', command)
            self.assertEqual(env['QWEN_THREE_K_COMPARISON'], 'single_arm')
            self.assertEqual(env['QWEN_THREE_K_VARIANT'], 'B')
            self.assertEqual(env['QWEN_THREE_K_NONCE'], args.nonce)
            self.assertEqual(env['QWEN_THREE_K_OMP_THREADS'], '8')
            self.assertEqual(env['QWEN_THREE_K_PHASE_TRACE'],'1')
            self.assertEqual(env['QWEN_THREE_K_TOKEN_DP_PREWARM'],'1')
            self.assertEqual(env['QWEN_THREE_K_NCCL_TIMEOUT_SECONDS'],'900')
            self.assertEqual(env['TORCH_NCCL_TRACE_BUFFER_SIZE'],'4096')
            self.assertEqual(env['TORCH_NCCL_DUMP_ON_TIMEOUT'],'1')
            self.assertNotIn('QWEN_FLASH_DIAGNOSTIC_OMP_THREADS', env)
            self.assertNotIn('QWEN_FLASH_MFU_WINDOW', env)
            self.assertNotIn('QWEN_THREE_K_RECEIPT_FD', env)
            self.assertEqual(command[-1], '1')
        with tempfile.TemporaryDirectory(prefix='three-k-launch-ga4-test-', dir='/tmp') as run:
            args.run=run;args.ga=4
            with patch.dict('os.environ', {}, clear=True):
                self.assertEqual(module.launch(args),0)
            command,env,*_=reaper.run_guarded.call_args.args
            self.assertIn('configs/run/flash_next_16gpu_3k_frozen_engram_bucketed_ga4_research.toml',command)
            self.assertEqual(env['QWEN_THREE_K_GA'],'4')

    def test_preflight_failure_never_starts_guard(self):
        path = Path(__file__).resolve().parents[2] / 'tools/experimental/diagnostic_supervision/three_k_launcher.py'
        admission, preflight, reaper, finish = (MagicMock() for _ in range(4))
        locks = MagicMock(); locks.hold.return_value = nullcontext()
        preflight.run.return_value = {'status': 'FAIL', 'identity': {'mode': '3k'}}
        spec = importlib.util.spec_from_file_location('three_k_launcher_failure_test', path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict('sys.modules', {'admission': admission, 'three_k_preflight': preflight,
                                       'outer_reaper': reaper, 'finish': finish, 'three_k_gpu_locks': locks}):
            spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory(prefix='three-k-launch-test-', dir='/tmp') as run:
            args = SimpleNamespace(run=run, node=0, precast_mode=0, rendezvous_port=24000,
                                   token_file='token')
            with self.assertRaisesRegex(RuntimeError, 'preflight failed'):
                module.launch(args)
            reaper.run_guarded.assert_not_called()


if __name__ == '__main__': unittest.main()
