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


class LayerMajorContract(unittest.TestCase):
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
                    text=True,timeout=60,env={**os.environ,'OMP_NUM_THREADS':'1','FLASH_TINY_DTYPE':dtype})
                ranks=json.loads(result.stdout)
                self.assertEqual(len(ranks),2)
                for rank in ranks:
                    self.assertEqual(rank['updates'],2)
                    self.assertLess(rank['clip_factor'],1)
                    self.assertEqual(rank['baseline'],{'gathers':16,'reductions':8})
                    self.assertEqual(rank['grouped_block'],{'gathers':6,'reductions':2})


if __name__=='__main__':
    unittest.main()
