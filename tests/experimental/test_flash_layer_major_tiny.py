"""CPU scheduling prototype: no CUDA, distributed or real-model claims."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import torch

path=Path(__file__).resolve().parents[2]/'tools'/'experimental'/'flash_layer_major_tiny.py'
spec=importlib.util.spec_from_file_location('flash_layer_major_tiny',path)
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)
gloo_path=path.with_name('flash_layer_major_gloo.py')
gloo_spec=importlib.util.spec_from_file_location('flash_layer_major_gloo',gloo_path)
gloo=importlib.util.module_from_spec(gloo_spec)
sys.modules[gloo_spec.name]=gloo
gloo_spec.loader.exec_module(gloo)
kl_path=path.with_name('flash_layer_major_rng_kl.py')
kl_spec=importlib.util.spec_from_file_location('flash_layer_major_rng_kl',kl_path)
kl=importlib.util.module_from_spec(kl_spec)
sys.modules[kl_spec.name]=kl
kl_spec.loader.exec_module(kl)


class LayerMajorContract(unittest.TestCase):
    @staticmethod
    def env(**changes):
        return {**os.environ,'OMP_NUM_THREADS':'1','FLASH_TINY_BACKEND':'gloo',
                'FLASH_TINY_COMPARISON':'ab','FLASH_TINY_FP32_SHARD_PROXY':'0',
                'FLASH_TINY_FP32_ALL_PROXY':'0',**changes}

    @classmethod
    def setUpClass(cls):
        cls.old_threads=torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_grouped_mixed_objectives_for_two_updates(self):
        for dtype in (torch.float32,torch.float64):
            with self.subTest(dtype=dtype):
                result=module.compare(dtype=dtype,block_size=0)
                self.assertEqual(result['updates'],2)
                self.assertEqual(result['parameters_checked'],16)
                self.assertEqual(result['logical_materializations_per_layer']['baseline'],{'forward':8,'backward':8})
                self.assertEqual(result['logical_materializations_per_layer']['grouped'],{'forward':2,'backward':2})

    def test_segmented_checkpoint_with_uneven_last_block(self):
        result=module.compare(dtype=torch.float64,block_size=2)
        self.assertEqual(result['logical_materializations_per_layer']['baseline'],{'forward':8,'backward':8})
        self.assertEqual(result['logical_materializations_per_layer']['grouped'],{'forward':4,'backward':2})

    def test_top10_rejects_insufficient_experts(self):
        with self.assertRaisesRegex(ValueError,'top-10'):
            module.TinyLayer(8,9,torch.float32)

    def test_input_shapes_and_no_truncation(self):
        batches=module.make_batches(count=4,seq=8)
        self.assertEqual(len(batches),4)
        self.assertTrue(all(x['ids'].numel()==8 and x['pixels'].shape==(8,8) for x in batches))
        self.assertTrue(all(int(x['mask'].sum())==6 for x in batches))
        self.assertTrue(all(int(x['supervised'].sum())>0 for x in batches))

    def test_two_rank_sharded_gloo_global_clip_two_updates(self):
        script=path.with_name('flash_layer_major_gloo.py')
        for dtype in ('float32','float64'):
            with self.subTest(dtype=dtype):
                result=subprocess.run([sys.executable,str(script)],check=True,capture_output=True,
                    text=True,timeout=60,env=self.env(FLASH_TINY_DTYPE=dtype))
                ranks=json.loads(result.stdout)
                self.assertEqual(len(ranks),2)
                for rank in ranks:
                    self.assertEqual(rank['updates'],2)
                    self.assertLess(rank['clip_factor'],1)
                    self.assertEqual(rank['baseline'],{'gathers':16,'reductions':8})
                    self.assertEqual(rank['grouped_block'],{'gathers':6,'reductions':2})
                    self.assertEqual(rank['status'],'PASS')

    def test_bf16_fp32_master_reports_failure_without_relaxing_threshold(self):
        env=self.env(FLASH_TINY_DTYPE='bfloat16')
        result=subprocess.run([sys.executable,str(gloo_path)],capture_output=True,text=True,timeout=60,env=env)
        ranks=json.loads(result.stdout)
        self.assertEqual(len(ranks),2)
        self.assertEqual(result.returncode,0 if all(r['status']=='PASS' for r in ranks) else 2)
        for rank in ranks:
            self.assertEqual(rank['optimizer_state_dtypes'],['torch.float32'])
            self.assertEqual(rank['failure_count'],len(rank['failures']))
            self.assertEqual(rank['status'],'FAIL' if rank['failures'] else 'PASS')
            self.assertTrue(all(f['rtol']==2e-4 and f['atol']==2e-5 for f in rank['failures']))

    def test_bf16_same_schedule_aa_is_elementwise_reproducible(self):
        for comparison in ('baseline_aa','grouped_aa'):
            with self.subTest(comparison=comparison):
                env=self.env(FLASH_TINY_DTYPE='bfloat16',FLASH_TINY_COMPARISON=comparison)
                result=subprocess.run([sys.executable,str(gloo_path)],capture_output=True,text=True,timeout=60,env=env)
                self.assertEqual(result.returncode,0,result.stderr)
                for rank in json.loads(result.stdout):
                    self.assertEqual(rank['status'],'PASS')
                    self.assertEqual(rank['unequal_field_count'],0)
                    self.assertEqual(rank['optimizer_state_dtypes'],['torch.float32'])

    def test_bf16_with_all_fp32_gradient_proxies(self):
        env=self.env(FLASH_TINY_DTYPE='bfloat16',FLASH_TINY_FP32_ALL_PROXY='1')
        result=subprocess.run([sys.executable,str(gloo_path)],capture_output=True,text=True,timeout=60,env=env)
        self.assertEqual(result.returncode,0,result.stderr)
        for rank in json.loads(result.stdout):
            self.assertEqual(rank['status'],'PASS')
            self.assertEqual(rank['gradient_dtypes'],['torch.float32'])
            self.assertEqual(rank['optimizer_state_dtypes'],['torch.float32'])
            self.assertTrue(rank['all_proxy_weights_bf16_quantized'])
            self.assertEqual(rank['updates'],2)

    def test_bf16_shard_only_proxy_reports_any_remaining_failure(self):
        env=self.env(FLASH_TINY_DTYPE='bfloat16',FLASH_TINY_FP32_SHARD_PROXY='1')
        result=subprocess.run([sys.executable,str(gloo_path)],capture_output=True,text=True,timeout=60,env=env)
        ranks=json.loads(result.stdout)
        self.assertEqual(result.returncode,0 if all(r['status']=='PASS' for r in ranks) else 2)
        for rank in ranks:
            self.assertTrue(rank['fp32_shard_proxy'])
            self.assertFalse(rank['fp32_all_proxy'])
            self.assertEqual(rank['optimizer_state_dtypes'],['torch.float32'])
            self.assertEqual(rank['failure_count'],len(rank['failures']))
            self.assertTrue(all(f['rtol']==2e-4 and f['atol']==2e-5 for f in rank['failures']))

    def test_mock_qsa13_segments_and_teacher_shape_guards(self):
        mask=kl.query_mask(10,(2,5),device='cpu')
        self.assertEqual(mask.shape,(10,13))
        self.assertEqual(mask.sum(dim=0).tolist(),[2]*12+[1])
        self.assertFalse(bool(mask[:2].any()))
        self.assertFalse(bool(mask[7:].any()))
        with self.assertRaises(ValueError):kl.query_mask(5,(2,5),device='cpu')
        with self.assertRaises(ValueError):
            kl.mock_kl_sums(torch.zeros(8,8),torch.zeros(8,12,5),torch.zeros(13,8,5),(6,))

    def test_cpu_dropout_state_reservation_and_replay(self):
        torch.manual_seed(1001)
        x=torch.ones(8,8)
        before=torch.random.get_rng_state().clone()
        states,end=kl.reserve_states([x,x],2)
        self.assertTrue(torch.equal(before,torch.random.get_rng_state()))
        actual=kl.replay_dropout(x,states[0][0])
        self.assertTrue(torch.equal(actual,kl.replay_dropout(x,states[0][0])))
        self.assertTrue(torch.equal(before,torch.random.get_rng_state()))
        self.assertFalse(torch.equal(actual,kl.replay_dropout(x,states[0][1])))
        self.assertFalse(torch.equal(before,end))

    def test_two_rank_dropout_and_qsa13_mock_counts(self):
        result=subprocess.run([sys.executable,str(kl_path)],check=True,capture_output=True,text=True,
                              timeout=60,env={**os.environ,'OMP_NUM_THREADS':'1'})
        ranks=json.loads(result.stdout)
        for rank in ranks:
            self.assertEqual(rank['global_qsa_counts'],[19]*12+[12])
            self.assertTrue(rank['all_13_indexer_grads_nonzero'])
            self.assertTrue(rank['dropout_replay_preserved_rng'])
            self.assertTrue(rank['teacher_detached'])

    def test_nccl_requires_explicit_bf16_without_allocating_gpu(self):
        gloo.validate_backend('nccl','bfloat16')
        with self.assertRaises(ValueError):gloo.validate_backend('nccl','float32')
        with self.assertRaises(ValueError):gloo.validate_backend('other','bfloat16')


if __name__=='__main__':
    unittest.main()
