from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import pickle
import unittest
from unittest.mock import patch
from test_stage4_three_k_callback import make_loader
from tools.flash_next_stage4_three_k_evidence import ThreeKRuntimeEvidence,_runtime_facts,_digest
from tools.flash_next_stage4_three_k_launch_binding import _local,plan_identity

class EvidenceTest(unittest.TestCase):
    def test_thread_count_is_measured_and_mismatch_fails(self):
        _,session,source=make_loader('B')
        try:
            with patch.dict('os.environ',{'QWEN_THREE_K_OMP_THREADS':'8','OMP_NUM_THREADS':'8'},clear=True), \
                 patch('torch.distributed.get_backend',return_value='gloo'), \
                 patch('torch.get_num_threads',return_value=8):
                facts=_runtime_facts(source)
                self.assertEqual((facts['omp_threads'],facts['torch_threads']),(8,8))
                self.assertEqual(facts['token_reclaim'],'0')
                with patch.dict('os.environ',{'QWEN_THREE_K_TOKEN_RECLAIM':'1'}):
                    enabled=_runtime_facts(source)
                self.assertEqual(enabled['token_reclaim'],'1')
                self.assertNotEqual(_digest(facts),_digest(enabled))
                with patch.dict('os.environ',{'QWEN_THREE_K_TOKEN_RECLAIM':'invalid'}):
                    with self.assertRaisesRegex(ValueError,'token reclaim identity'):_runtime_facts(source)
            with patch.dict('os.environ',{'QWEN_THREE_K_OMP_THREADS':'8','OMP_NUM_THREADS':'8'},clear=True), \
                 patch('torch.get_num_threads',return_value=2):
                with self.assertRaisesRegex(ValueError,'thread identity'):_runtime_facts(source)
        finally:session.close()

    def test_real_loader_config_and_proof_recomputed_for_both_arms(self):
        with TemporaryDirectory() as temp:
            proof=Path(temp)/'proof';proof.write_bytes(b'synthetic proof')
            results=[]
            for variant in ('A_prime','B'):
                loader,session,source=make_loader(variant)
                loader._base._fingerprints={'manifest':'a'*64,'run':'b'*64}
                settings=source if variant=='A_prime' else replace(source,sft=replace(source.sft,pack_token_budget=3072),
                                                                   train=replace(source.train,global_batch_size=32))
                runtime=SimpleNamespace(loader=loader);diag=SimpleNamespace(proof=proof)
                evidence=ThreeKRuntimeEvidence(runtime=runtime,train_settings=settings,source_settings=source,
                    diagnostic=diag,variant=variant,steps=1,run_nonce='f'*64,root=Path(temp))
                ids=[plan_identity(loader._binding,0),'d'*64]
                with patch('torch.distributed.get_rank',return_value=0), \
                     patch('torch.distributed.get_world_size',return_value=16), \
                     patch('tools.flash_next_stage4_three_k_evidence._code_digest',return_value='c'*64), \
                     patch('tools.flash_next_stage4_three_k_evidence._runtime_facts',return_value={'synthetic':True}):
                    manifest,observed,node=evidence.manifest_factory(ids)
                    self.assertTrue(evidence.verify_private_evidence(manifest,loader._binding))
                    results.append(_local(manifest,observed,evidence.verify_private_evidence,loader._binding,0,0,node,16,8))
                    proof.write_bytes(b'changed proof')
                    self.assertFalse(evidence.verify_private_evidence(manifest,loader._binding))
                    proof.write_bytes(b'synthetic proof')
                with self.assertRaises(RuntimeError):pickle.dumps(evidence)
                session.close()
            self.assertEqual(results[0][1],results[1][1])
            self.assertNotEqual(results[0][0],results[1][0])

if __name__=='__main__':unittest.main()
