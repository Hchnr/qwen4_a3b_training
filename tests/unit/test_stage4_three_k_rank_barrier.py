import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch


class ThreeKRankBarrierTest(unittest.TestCase):
    def test_three_k_identity_only(self):
        root = Path(__file__).resolve().parents[2]
        from tools.experimental.diagnostic_supervision import precast_mode
        admission = MagicMock()
        spec = importlib.util.spec_from_file_location('three_k_barrier_test',
            root / 'tools/experimental/diagnostic_supervision/three_k_rank_barrier.py')
        module = importlib.util.module_from_spec(spec)
        with patch.dict('sys.modules', {'admission': admission, 'precast_mode': precast_mode}):
            spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory(prefix='three-k-barrier-', dir='/tmp') as tmp:
            run = Path(tmp) / 'run'; activity = Path(tmp) / 'activity'
            run.mkdir(); activity.mkdir()
            (run / 'source.sha256').write_text('manifest')
            sha = hashlib.sha256(b'manifest').hexdigest()
            (activity / 'ranks-ready.json').write_text(json.dumps(
                {'registered': list(range(8)), 'qsa_mode': '0', 'qsa_precast_mode': '0'}))
            identity = {'ga': 2, 'mode': '3k_single_arm_no_save_v1', 'qsa_mode': 0,
                        'qsa_precast_mode': 0, 'source_sha256': sha}
            report = {'status': 'PASS', 'training_authorization': False, 'identity': identity}
            path = run / 'fresh-preflight-node0.json'
            argv = ['barrier', '0', 'master', '24000', 'a'*64, str(run), str(activity), '0', '0']
            with patch.object(module.sys, 'argv', argv), patch.dict(os.environ, {'QWEN_FLASH_QSA_PRECAST_TEACHER': '0'}, clear=True):
                identity['ga'] = 4; path.write_text(json.dumps(report))
                with self.assertRaisesRegex(ValueError, 'preflight identity differs'): module.main()
                admission.run.assert_not_called()
                identity['ga'] = 2; path.write_text(json.dumps(report))
                module.main()
                self.assertEqual(admission.run.call_args.args[3]['identity']['ga'], 2)
                identity['ga']=4;path.write_text(json.dumps(report))
                (activity/'rank-admission').rmdir()
                with patch.dict(os.environ, {'QWEN_THREE_K_GA':'4'}):
                    module.main()
                self.assertEqual(admission.run.call_args.args[3]['identity']['ga'], 4)


if __name__ == '__main__': unittest.main()
