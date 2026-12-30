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
from flash_qsa_teacher_inject import inject_qsa_loss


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
        captured=[]
        def capture(row,q,keys,tq,tk,args,kwargs):
            captured.append((row['name'],q.dtype,len(keys),kwargs['dense_implicit']))
        with observe_qsa(attention, native, model, capture=capture) as rows:
            actual = attention.qsa_core_with_aux(indexer=indexer, core_attention=core_module,
                                                 selection=object(), mtp=False)
        self.assertTrue(torch.equal(actual, expected * 4))
        self.assertEqual(rows[0]['name'], 'self_attention.indexer')
        self.assertEqual(rows[0]['observed_backend'], 'DENSE_CHILD')
        self.assertEqual(rows[0]['index_q']['dtype'], 'torch.float32')
        self.assertEqual(rows[0]['teacher_k']['shape'], [3, 2])
        self.assertEqual(captured,[('self_attention.indexer',torch.float32,1,True)])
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
                torch.save({'loss':torch.tensor(1.0)},directory/'rank-0-loss-tensors.pt')
            self.assertTrue(compare_rank(a,b,0)['pass'])
            torch.save({'parameter':torch.tensor([2.0])},b/'rank-0-gradients.pt')
            self.assertFalse(compare_rank(a,b,0)['pass'])
            report['tf32_env']={'NVIDIA_TF32_OVERRIDE':'0'}
            (b/'rank-0.json').write_text(json.dumps(report))
            self.assertFalse(compare_rank(a,b,0)['metadata_equal']['tf32_env'])

    def test_testonly_injection_requires_dense_and_restores(self):
        calls=[]
        def original(*args,**kwargs): return 'original'
        def candidate(*args,**kwargs):
            calls.append(kwargs['teacher_shared_keys'])
            return 'candidate'
        native=SimpleNamespace(qsa_kl_loss=original)
        for mode, expected in (('A',False),('B',True)):
            with inject_qsa_loss(native,candidate,mode=mode):
                self.assertEqual(native.qsa_kl_loss(dense_implicit=True,selected_block_ids=None),'candidate')
                self.assertEqual(calls[-1],expected)
                with self.assertRaisesRegex(RuntimeError,'implicit-dense'):
                    native.qsa_kl_loss(dense_implicit=False)
            self.assertIs(native.qsa_kl_loss,original)
        with self.assertRaises(ValueError):
            with inject_qsa_loss(native,candidate,mode='production'): pass

    def test_2k_contract_rejects_wrong_sentinel_or_geometry(self):
        indexer=nn.Linear(2,2);model=nn.Module();model.self_attention=nn.Module()
        indexer.block_topk=512;indexer.compress_ratio=4
        model.self_attention.indexer=indexer
        sentinel=object();child=nn.Identity(); core=SimpleNamespace(dense_core_attention=child,sparse_backend='flex')
        tensor=torch.randn(2048,2,dtype=torch.bfloat16)
        def plain_loss(q,keys,tq,tk,**kwargs): return q
        native=SimpleNamespace(qsa_kl_loss=plain_loss)
        def original(**kw):
            value=native.qsa_kl_loss(tensor,[tensor],tensor,tensor,mtp=False,dense_implicit=True)
            return kw['core_attention'].dense_core_attention(value)
        attention=SimpleNamespace(qsa_core_with_aux=original)
        values=dict(indexer=indexer,core_attention=core,selection=sentinel,mtp=False,query=tensor,
                    segment_lengths=(701,545,802),valid_lengths=(701,545,0))
        with observe_qsa(attention,native,model,required_dense=sentinel) as rows:
            attention.qsa_core_with_aux(**values)
            self.assertEqual(rows[-1]['observed_backend'],'DENSE_CHILD')
            for changes in ({'selection':object()},{'query':tensor[:96]},
                            {'segment_lengths':(701,546,801)},{'valid_lengths':(701,545,1)}):
                with self.assertRaisesRegex(RuntimeError,'sentinel or 2K'):
                    attention.qsa_core_with_aux(**(values|changes))
            tensor=tensor.float()
            with self.assertRaisesRegex(RuntimeError,'BF16'):
                attention.qsa_core_with_aux(**(values|{'query':tensor}))


if __name__ == '__main__':
    main()
