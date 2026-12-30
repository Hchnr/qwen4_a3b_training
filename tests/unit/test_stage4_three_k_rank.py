"""Synthetic rank wrapper tests; never invokes a trainer or data provider."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from qwen_sft.megatron.flash_next.memory_diagnostic import MemoryDiagnostic
from tools.flash_next_stage4_three_k_launch_binding import SameDataLedger
from tools.flash_next_stage4_three_k_rank import RankRunner

class RankTest(unittest.TestCase):
    def test_pretrain_wrapper_integrates_once_and_fails_closed(self):
        with TemporaryDirectory() as temp:
            root=Path(temp);diag=MemoryDiagnostic(output=root,init=root,proof=root/'proof',stop_step=1,local_output=True)
            runtime=SimpleNamespace(_memory_diagnostic=diag)
            config=SimpleNamespace(data=SimpleNamespace(dataset=SimpleNamespace(_runtime=runtime,settings='settings')))
            events=[];callbacks=[object()]
            class Evidence:
                def __init__(self,**kwargs):events.append('evidence')
                def manifest_factory(self,*args):pass
                def verify_private_evidence(self,*args):pass
            class Adapter:
                def __init__(self,**kwargs):self.kwargs=kwargs
                def __enter__(self):events.append('enter');return self
                def __exit__(self,*args):events.append('exit')
            def original(cfg,forward_step,*,callbacks):events.append('pretrain');return 'ok'
            runner=RankRunner(variant='A_prime',steps=1,nonce='a'*64,ledger=SameDataLedger(),root=root)
            with patch('tools.flash_next_stage4_three_k_rank.source_settings_for_3k_variant',return_value='source'), \
                 patch('tools.flash_next_stage4_three_k_rank.ThreeKRuntimeEvidence',Evidence), \
                 patch('tools.flash_next_stage4_three_k_rank.ThreeKIntegration',Adapter):
                pretrain=runner.wrap_pretrain(original,training=None,dcp=None,callbacks_module=None)
                self.assertEqual(pretrain(config,None,callbacks=callbacks),'ok')
                self.assertTrue(runner.completed);self.assertEqual(events,['evidence','enter','pretrain','exit'])
                with self.assertRaises(RuntimeError):pretrain(config,None,callbacks=callbacks)
                failed=RankRunner(variant='B',steps=1,nonce='b'*64,ledger=SameDataLedger(),root=root)
                pretrain=failed.wrap_pretrain(original,training=None,dcp=None,callbacks_module=None)
                with self.assertRaises(RuntimeError):pretrain(config,None,callbacks=[])
                self.assertFalse(failed.completed)
    def test_rejects_bad_variant_nonce_and_step(self):
        with TemporaryDirectory() as temp:
            for variant,steps,nonce in (('bad',1,'a'*64),('B',61,'a'*64),('B',1,'bad')):
                with self.assertRaises(ValueError):RankRunner(variant=variant,steps=steps,nonce=nonce,ledger=SameDataLedger(),root=temp)
            RankRunner(variant='B',steps=60,nonce='a'*64,ledger=SameDataLedger(single_arm=True),root=temp)
            with self.assertRaises(ValueError):
                RankRunner(variant='A_prime',steps=60,nonce='a'*64,ledger=SameDataLedger(single_arm=True),root=temp)

if __name__=='__main__':unittest.main()
