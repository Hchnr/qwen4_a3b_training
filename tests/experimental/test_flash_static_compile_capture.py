import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import os
import stat
import sys
import unittest

import torch
from torch import nn


path = Path(__file__).with_name('flash_static_compile_capture.py')
spec = importlib.util.spec_from_file_location('flash_static_compile_capture', path)
capture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capture)
sys.path.insert(0, str(path.parent))
gate_spec = importlib.util.spec_from_file_location('flash_static_compile_capture_gate',
                                                   path.with_name('flash_static_compile_capture_gate.py'))
gate = importlib.util.module_from_spec(gate_spec)
gate_spec.loader.exec_module(gate)


class GDN(nn.Module):
    def forward(self, value):
        return value + 1, None


class Router(nn.Module):
    def gating(self, value):
        return value * 2

    def forward(self, value):
        logits = self.gating(value)
        return logits.softmax(-1), logits > 0


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attention = GDN()
        self.mlp = nn.Module()
        self.mlp.router = Router()


class CaptureTest(unittest.TestCase):
    def test_restricted_snapshots_and_hook_restore(self):
        layers = nn.ModuleList([Layer() for _ in range(4)])
        model = SimpleNamespace(language_model=SimpleNamespace(decoder=SimpleNamespace(layers=layers)))
        def rng():
            return {'cpu': torch.tensor([1, 2], dtype=torch.uint8),
                    'cuda': torch.tensor([3, 4], dtype=torch.uint8),
                    'tracker.model': torch.tensor([5], dtype=torch.uint8)}
        with TemporaryDirectory(dir='/tmp') as tmp:
            original = [layer.mlp.router.gating.__func__ for layer in layers]
            with capture.capture_initial_forward(model, rank=0, out=tmp, rng_provider=rng) as recorder:
                with torch.no_grad():
                    layers[0].self_attention(torch.tensor([[1.0, -1.0]]))
                    layers[0].mlp.router(torch.tensor([[1.0, -1.0]]))
                # The PLE layer's first forward is grad-enabled, unlike the
                # checkpointed neighbors. It must still be captured.
                with torch.enable_grad():
                    layers[1].self_attention(torch.tensor([[1.0, -1.0]]))
                    layers[1].mlp.router(torch.tensor([[1.0, -1.0]]))
                with torch.no_grad():
                    layers[2].self_attention(torch.tensor([[1.0, -1.0]]))
                    layers[2].mlp.router(torch.tensor([[1.0, -1.0]]))
                    layers[3].mlp.router(torch.tensor([[1.0, -1.0]]))
                    row = {'grad_enabled': False,
                           'name': 'language_model.decoder.layers.3.self_attention.indexer'}
                    recorder.qsa(row, torch.ones(2), [torch.ones(1), torch.ones(1), torch.empty(0)], torch.ones(2), torch.ones(2),
                                 ((2,),), {'dense_implicit': True})
                recorder.mark_forward_done()
                # Replays are ignored irrespective of their grad mode.
                with torch.enable_grad():
                    layers[0].self_attention(torch.tensor([[2.0, -2.0]]))
                    layers[0].mlp.router(torch.tensor([[2.0, -2.0]]))
                    recorder.qsa(row, torch.zeros(2), [torch.zeros(1), torch.zeros(1), torch.empty(0)], torch.zeros(2), torch.zeros(2),
                                 ((2,),), {'dense_implicit': True})
            result = recorder.finish()
            file = Path(tmp) / result['file']
            self.assertEqual(stat.S_IMODE(file.stat().st_mode), 0o600)
            self.assertEqual(len(result['sha256']), 64)
            self.assertEqual(original, [layer.mlp.router.gating.__func__ for layer in layers])
            saved = torch.load(file, weights_only=True)
            values = saved['values']
            self.assertTrue(torch.equal(values['router0.logits'], torch.tensor([[2.0, -2.0]])))
            self.assertEqual(values['router0.map'].dtype, torch.bool)
            self.assertTrue(torch.equal(values['pre_forward.rng.cuda'], torch.tensor([3, 4], dtype=torch.uint8)))
            self.assertIs(saved['grad_enabled']['gdn0.input'], False)
            self.assertIs(saved['grad_enabled']['gdn1.input'], True)
            self.assertIs(saved['grad_enabled']['router1.logits'], True)

    def test_duplicate_capture_fails_closed(self):
        with TemporaryDirectory(dir='/tmp') as tmp:
            recorder = capture.Capture(rank=0, out=tmp, rng_provider=lambda: {'cpu': torch.tensor([0])})
            recorder.put('same', torch.ones(1))
            with self.assertRaisesRegex(RuntimeError, 'duplicate capture'):
                recorder.put('same', torch.ones(1))
            with self.assertRaisesRegex(RuntimeError, 'initial forward has not completed'):
                recorder.finish()
            recorder.mark_forward_done()
            with self.assertRaisesRegex(RuntimeError, 'missing required capture'):
                recorder.finish()

    def test_capture_order_and_reference_snapshot_paths(self):
        a = {'order': ['rng', 'hidden'], 'values': {'rng': torch.tensor([1]), 'hidden': torch.tensor([2.0])},
             'grad_enabled': {'rng': True, 'hidden': False}}
        b = {'order': ['rng', 'hidden'], 'values': {'rng': torch.tensor([1]), 'hidden': torch.tensor([3.0])},
             'grad_enabled': {'rng': True, 'hidden': False}}
        result = gate.compare_capture(a, b)
        self.assertEqual(result['first_difference'], 'hidden')
        self.assertEqual(result['rows'][1]['max_abs'], 1.0)
        b['order'] = ['hidden', 'rng']
        self.assertFalse(gate.compare_capture(a, b)['order_equal'])
        with TemporaryDirectory(dir='/tmp') as tmp:
            root = Path(tmp)
            report = {'weights_sha256':'w', 'inputs_sha256':'i', 'torch_tf32_matmul':False,
                      'torch_float32_matmul_precision':'highest', 'tf32_env':{}, 'qsa_dense_implicit':'1',
                      'qsa':[], 'loss':{}, 'gradient_tensors':1, 'sharded_parameters':1}
            for name in ('a', 'b'):
                directory = root / name
                directory.mkdir()
                report['module_hashes'] = {'m': {'path':f'/tmp/{name}/src/m.py', 'sha256':'same'}}
                (directory / 'rank-0.json').write_text(json.dumps(report))
                for suffix in ('gradients', 'loss-tensors'):
                    torch.save({'x': torch.tensor([1.0])}, directory / f'rank-0-{suffix}.pt')
            self.assertTrue(gate.reproduction_rank(root / 'a', root / 'b', 0)['pass'])
            torch.save({'x': torch.tensor([2.0])}, root / 'b' / 'rank-0-gradients.pt')
            self.assertFalse(gate.reproduction_rank(root / 'a', root / 'b', 0)['pass'])


if __name__ == '__main__':
    unittest.main()
