import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch

from tools.flash_next_stage4_three_k_evidence import _runtime_facts
from tools.flash_next_stage4_three_k_callback import _CheckedObserver


@dataclass
class Settings:
    value: int = 1


class OwnerEvidenceTest(unittest.TestCase):
    def test_live_owner_binding_is_checked_before_each_model_observation(self):
        class Binding:
            active = True
            def require_active(self):
                if not self.active:
                    raise ValueError('expert owner drift')
        model = torch.nn.Linear(1, 1)
        model._static_owner_ep8_binding = Binding()
        expected = SimpleNamespace(packed_shortcut=False, implicit_dense=True, physical_tokens=3072)
        observer = SimpleNamespace(_model=model, observe=lambda: expected)
        research = SimpleNamespace(qsa_dense_implicit=True, physical=3072)
        checked = _CheckedObserver(observer, research, SimpleNamespace(model=[model]))
        with patch.dict(os.environ, {'QWEN_THREE_K_EXPERT_PLACEMENT': '/tmp/test'}, clear=True):
            self.assertIs(checked.observe(), expected)
            model._static_owner_ep8_binding.active = False
            with self.assertRaisesRegex(ValueError, 'expert owner drift'):
                checked.observe()

    def test_optional_mapping_is_pinned_and_tampering_is_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'placement.json'
            path.write_bytes(b'{"mapping": [0, 1]}')
            expected = hashlib.sha256(path.read_bytes()).hexdigest()
            env = {'QWEN_THREE_K_OMP_THREADS': '2', 'OMP_NUM_THREADS': '2',
                   'QWEN_THREE_K_EXPERT_PLACEMENT': str(path),
                   'QWEN_THREE_K_EXPERT_PLACEMENT_SHA256': expected}
            with patch.dict(os.environ, env, clear=True), \
                 patch('torch.get_num_threads', return_value=2), \
                 patch('torch.distributed.get_backend', return_value='gloo'), \
                 patch('tools.flash_next_stage4_three_k_evidence.metadata.version', return_value='fake'):
                self.assertEqual(_runtime_facts(Settings())['expert_placement_sha256'], expected)
                path.write_bytes(b'{"mapping": [1, 0]}')
                with self.assertRaisesRegex(ValueError, 'digest rejected'):
                    _runtime_facts(Settings())
                del os.environ['QWEN_THREE_K_EXPERT_PLACEMENT']
                with self.assertRaisesRegex(ValueError, 'without path'):
                    _runtime_facts(Settings())
                del os.environ['QWEN_THREE_K_EXPERT_PLACEMENT_SHA256']
                self.assertIsNone(_runtime_facts(Settings())['expert_placement_sha256'])


if __name__ == '__main__':
    unittest.main()
