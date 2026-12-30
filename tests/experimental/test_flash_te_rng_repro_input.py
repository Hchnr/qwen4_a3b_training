"""Validation only; no GPU, Megatron, TE or model weight access."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('flash_te_rng_repro_input',
        ROOT/'tools/experimental/flash_te_rng_repro_input.py')
probe=importlib.util.module_from_spec(spec);spec.loader.exec_module(probe)


def sample():
    meta={'class':'megatron.TEDotProductAttention','training':True,'attention_dropout':0.0,
          'qkv':[{'dtype':'torch.bfloat16','shape':[7,8,32]},
                 {'dtype':'torch.bfloat16','shape':[7,2,32]},
                 {'dtype':'torch.bfloat16','shape':[7,2,32]}],
          'qkv_format':'thd','cu_seqlens_q':[0,3,7],'cu_seqlens_kv':[0,3,7],
          'max_seqlen_q':4,'max_seqlen_kv':4,'attn_mask_type':'AttnMaskType.causal'}
    return {'rng_scope_candidate':[{'micro':0,'id':0,'name':'root.attention','metadata':meta,
                                    'changed':True,'before':'a'*64,'after':'b'*64},
                                   {'micro':0,'id':1,'parent':0,'name':'root.attention.fused_attention',
                                    'changed':True,'before':'a'*64,'after':'b'*64}]}


class EvidenceTest(unittest.TestCase):
    def extract(self,record):return probe.extract(record,arm='candidate',micro=0,name='root.attention')

    def test_reconstructs_only_observed_geometry_and_backend(self):
        result=self.extract(sample());self.assertEqual(result['backend'],'fused_attention')
        self.assertEqual(result['attention']['cu_seqlens_q'],[0,3,7])
        self.assertTrue(result['scope_rng_changed'])

    def test_missing_backend_dropout_or_truncated_offsets_are_rejected(self):
        record=sample();record['rng_scope_candidate'].pop()
        with self.assertRaisesRegex(ValueError,'backend'):self.extract(record)
        record=sample();record['rng_scope_candidate'][0]['metadata']['attention_dropout']=0.1
        with self.assertRaisesRegex(ValueError,'zero dropout'):self.extract(record)
        record=sample();record['rng_scope_candidate'][0]['metadata']['cu_seqlens_q']=[0,3,6]
        with self.assertRaisesRegex(ValueError,'do not cover'):self.extract(record)
        record=sample();record['rng_scope_candidate'][0]['metadata']['max_seqlen_q']=3
        with self.assertRaisesRegex(ValueError,'disagrees'):self.extract(record)

    def test_minimal_fixture_refuses_launch_without_explicit_guard_optin(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            source=Path(tmp)/'source.json';source.write_text(json.dumps(sample()))
            env=dict(os.environ);env.pop('FLASH_TE_RNG_REPRO_EXPLICIT',None)
            run=subprocess.run([sys.executable,str(ROOT/'tools/experimental/flash_te_rng_minimal.py'),
                '--evidence',str(source),'--scope','root.attention','--output',str(Path(tmp)/'output.json')],
                env=env,capture_output=True,text=True,timeout=5)
            self.assertNotEqual(run.returncode,0)
            self.assertIn('external GPU/process guard are required',run.stderr)
            self.assertFalse((Path(tmp)/'output.json').exists())


if __name__=='__main__':unittest.main()
