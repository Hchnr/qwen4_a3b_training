from dataclasses import replace
from types import SimpleNamespace
import unittest
import torch

from qwen_sft.megatron.flash_next.three_k_qsa_admission import ThreeKQSAObserved, _encode, check_staged_batches


class ThreeKGA4QSATest(unittest.TestCase):
    def test_ga4_geometry_and_batch_count(self):
        observed=replace(ThreeKQSAObserved(),accumulation=4)
        self.assertIn(4,_encode(observed))
        mask=torch.zeros((1,3072),dtype=torch.float32);mask[0,0]=1
        item=SimpleNamespace(input_ids=torch.zeros((1,3072),dtype=torch.long),loss_mask=mask,
            lengths=SimpleNamespace(physical=2051),segment_lengths=(2051,1021),
            pixel_values=torch.ones((4,8)),image_grid_thw=torch.tensor([[1,2,2]]))
        self.assertEqual(len(check_staged_batches([item]*4,accumulation=4)),4)
        with self.assertRaises(ValueError):check_staged_batches([item]*2,accumulation=4)
        with self.assertRaises(ValueError):check_staged_batches([item]*4,accumulation=8)

if __name__=='__main__':unittest.main()
