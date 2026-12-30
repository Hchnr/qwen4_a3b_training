"""Synthetic CPU tests; no CUDA or distributed model imports."""
import importlib.util
from pathlib import Path
import unittest
from types import SimpleNamespace

import torch

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('flash_rng_scope_observer',
        ROOT/'tools/experimental/flash_rng_scope_observer.py')
observer=importlib.util.module_from_spec(spec);spec.loader.exec_module(observer)


class RandomChild(torch.nn.Module):
    def forward(self,x):return x*torch.rand(x.shape)


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__();self.random=RandomChild();self.identity=torch.nn.Identity()
    def forward(self,x):return self.identity(self.random(x))


class RNGScopeTest(unittest.TestCase):
    def test_attention_metadata_keeps_shapes_offsets_and_zero_dropout(self):
        class TEDotProductAttention(torch.nn.Module):
            def __init__(self):super().__init__();self.attention_dropout=0.0;self.qkv_format='sbhd'
        module=TEDotProductAttention();q=torch.zeros(7,1,8,32);k=torch.zeros(7,1,2,32);v=k.clone()
        packed=SimpleNamespace(qkv_format='thd',cu_seqlens_q=torch.tensor([0,3,7]),
                cu_seqlens_kv=torch.tensor([0,3,7]),max_seqlen_q=4,max_seqlen_kv=4)
        result=observer.attention_metadata('core',module,(q,k,v),{'packed_seq_params':packed,'attn_mask_type':'causal'})
        self.assertEqual(result['attention_dropout'],0.0);self.assertEqual(result['qkv'][0]['shape'],[7,1,8,32])
        self.assertEqual(result['qkv_format'],'thd');self.assertEqual(result['cu_seqlens_q'],[0,3,7])
        self.assertEqual(result['max_seqlen_kv'],4);self.assertEqual(result['attn_mask_type'],'causal')
        packed.cu_seqlens_q=torch.ones(65)
        with self.assertRaisesRegex(ValueError,'offset shape'):
            observer.attention_metadata('core',module,(q,k,v),{'packed_seq_params':packed})

    def test_nested_scope_identifies_change_without_changing_values_or_rng(self):
        saved=torch.get_rng_state()
        try:
            torch.random.default_generator.manual_seed(921)
            start=torch.get_rng_state();model=Toy()
            x=torch.ones(4,requires_grad=True);expected=model(x);expected.sum().backward()
            expected_rng=torch.get_rng_state();expected_grad=x.grad.detach().clone()
            torch.set_rng_state(start);y=torch.ones(4,requires_grad=True)
            describe=lambda _name,module,inputs,_kwargs:{'class':type(module).__name__,
                                                'shape':list(inputs[0].shape)}
            with observer.RNGScopeObserver(torch.get_rng_state,describe=describe).attach(
                {'root':model,'random':model.random,'identity':model.identity}) as capture:
                actual=model(y);actual.sum().backward()
            self.assertTrue(torch.equal(actual,expected))
            self.assertTrue(torch.equal(y.grad,expected_grad))
            self.assertTrue(torch.equal(torch.get_rng_state(),expected_rng))
            rows={e['name']:e for e in capture.events}
            self.assertTrue(rows['root']['changed']);self.assertTrue(rows['random']['changed'])
            self.assertFalse(rows['identity']['changed'])
            self.assertEqual(rows['random']['metadata'],{'class':'RandomChild','shape':[4]})
            self.assertEqual(rows['random']['parent'],rows['root']['id'])
            self.assertEqual(rows['identity']['parent'],rows['root']['id'])
        finally:torch.set_rng_state(saved)

    def test_rejects_duplicate_modules_and_invalid_state(self):
        model=Toy();capture=observer.RNGScopeObserver(torch.get_rng_state)
        with self.assertRaisesRegex(ValueError,'unique'):
            capture.attach({'a':model,'b':model})
        with self.assertRaisesRegex(ValueError,'byte tensor'):
            observer.fingerprint(torch.zeros(3))

    def test_always_call_unwinds_on_forward_exception(self):
        class Broken(torch.nn.Module):
            def forward(self,x):raise ValueError('expected')
        model=Broken();capture=observer.RNGScopeObserver(torch.get_rng_state).attach({'broken':model})
        with self.assertRaisesRegex(ValueError,'expected'):model(torch.tensor(1))
        capture.close()
        self.assertEqual(capture.stack,[]);self.assertIsNotNone(capture.events[0]['after'])


if __name__=='__main__':unittest.main()
