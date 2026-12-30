from types import SimpleNamespace
from unittest import TestCase, main
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experimental'))
from flash_qsa_dtype_observer import observe_qsa
from flash_qsa_dtype_compare import compare_rank


class TestObserver(TestCase):
    def test_metadata_scope_and_restore(self):
        indexer = nn.Linear(2, 2)
        model = nn.Module()
        model.self_attention = nn.Module()
        model.self_attention.indexer = indexer
        child = nn.Identity()
        core_module = SimpleNamespace(dense_core_attention=child, sparse_backend='flex')
        expected = torch.randn(3, 2, requires_grad=True)
        def plain_loss(q, keys, tq, tk, **kwargs):
            return q + keys[0] + tq + tk
        native = SimpleNamespace(qsa_kl_loss=plain_loss)
        def plain_core(**kw):
            x = native.qsa_kl_loss(expected, [expected], expected, expected, mtp=False, dense_implicit=True)
            return kw['core_attention'].dense_core_attention(x)
        attention = SimpleNamespace(qsa_core_with_aux=plain_core)
        with observe_qsa(attention, native, model) as rows:
            actual = attention.qsa_core_with_aux(indexer=indexer, core_attention=core_module,
                                                 selection=object(), mtp=False)
        self.assertTrue(torch.equal(actual, expected * 4))
        self.assertEqual(rows[0]['name'], 'self_attention.indexer')
        self.assertEqual(rows[0]['observed_backend'], 'DENSE_CHILD')
        self.assertEqual(rows[0]['index_q']['dtype'], 'torch.float32')
        self.assertEqual(rows[0]['teacher_k']['shape'], [3, 2])
        self.assertIs(native.qsa_kl_loss, plain_loss)
        self.assertIs(attention.qsa_core_with_aux, plain_core)
        self.assertEqual(len(child._forward_hooks), 0)

    def test_restores_when_core_raises(self):
        model = nn.Module()
        original = lambda **kw: None
        attention = SimpleNamespace(qsa_core_with_aux=original)
        native_loss = lambda *args: None
        native = SimpleNamespace(qsa_kl_loss=native_loss)
        with self.assertRaises(RuntimeError):
            with observe_qsa(attention, native, model):
                attention.qsa_core_with_aux(1)
        self.assertIs(attention.qsa_core_with_aux, original)
        self.assertIs(native.qsa_kl_loss, native_loss)

    def test_comparison_rejects_gradient_and_metadata_changes(self):
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / 'a', Path(tmp) / 'b'
            a.mkdir(); b.mkdir()
            fields=('weights_sha256','inputs_sha256','torch_tf32_matmul','torch_float32_matmul_precision',
                    'tf32_env','qsa_dense_implicit','qsa','loss','gradient_tensors','sharded_parameters','module_hashes')
            report={k:None for k in fields}
            for directory in (a,b):
                (directory/'rank-0.json').write_text(json.dumps(report))
                torch.save({'parameter':torch.tensor([1.0])},directory/'rank-0-gradients.pt')
            self.assertTrue(compare_rank(a,b,0)['pass'])
            torch.save({'parameter':torch.tensor([2.0])},b/'rank-0-gradients.pt')
            self.assertFalse(compare_rank(a,b,0)['pass'])
            report['tf32_env']={'NVIDIA_TF32_OVERRIDE':'0'}
            (b/'rank-0.json').write_text(json.dumps(report))
            self.assertFalse(compare_rank(a,b,0)['metadata_equal']['tf32_env'])


if __name__ == '__main__':
    main()
