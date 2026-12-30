"""CPU mocks for research device selection; not an NCCL or training test."""
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from tools.flash_next_stage4_no_save_replay import NoSaveReplaySession, _validated_reduction_device


class ReductionDeviceContract(unittest.TestCase):
    def setUp(self):
        self.loader = SimpleNamespace(dp_size=2, dp_rank=1, grad_accumulation=3)
        self.group = object()
        self.common = patch.multiple(
            'tools.flash_next_stage4_no_save_replay.dist', is_initialized=MagicMock(return_value=True),
            get_world_size=MagicMock(return_value=2), get_rank=MagicMock(return_value=1))
        self.common.start()
        self.addCleanup(self.common.stop)

    def test_gloo_accepts_only_cpu(self):
        with patch('tools.flash_next_stage4_no_save_replay.dist.get_backend', return_value='gloo'):
            self.assertEqual(_validated_reduction_device(self.loader, self.group, 'cpu'), torch.device('cpu'))
            for device in ('cpu:0', 'cuda:1'):
                with self.assertRaises(ValueError):
                    _validated_reduction_device(self.loader, self.group, device)

    def test_nccl_requires_explicit_current_cuda_device(self):
        with patch('tools.flash_next_stage4_no_save_replay.dist.get_backend', return_value='nccl'), \
             patch('torch.cuda.is_available', return_value=True), patch('torch.cuda.current_device', return_value=1):
            self.assertEqual(_validated_reduction_device(self.loader, self.group, 'cuda:1'), torch.device('cuda:1'))
            for device in ('cpu', 'cuda', 'cuda:0'):
                with self.assertRaises(ValueError):
                    _validated_reduction_device(self.loader, self.group, device)

    def test_nccl_rejects_unavailable_device(self):
        with patch('tools.flash_next_stage4_no_save_replay.dist.get_backend', return_value='nccl'), \
             patch('torch.cuda.is_available', return_value=False):
            with self.assertRaises(ValueError):
                _validated_reduction_device(self.loader, self.group, 'cuda:1')

    def test_rejects_rank_mismatch_and_unknown_backend(self):
        with patch('tools.flash_next_stage4_no_save_replay.dist.get_rank', return_value=0):
            with self.assertRaises(ValueError):
                _validated_reduction_device(self.loader, self.group, 'cpu')
        with patch('tools.flash_next_stage4_no_save_replay.dist.get_backend', return_value='ucc'):
            with self.assertRaises(ValueError):
                _validated_reduction_device(self.loader, self.group, 'cpu')

    def test_vote_uses_same_validated_device_and_group(self):
        vote = MagicMock()
        vote.item.return_value = 0
        with patch('tools.flash_next_stage4_no_save_replay.dist.get_backend', return_value='nccl'), \
             patch('torch.cuda.is_available', return_value=True), patch('torch.cuda.current_device', return_value=1), \
             patch('tools.flash_next_stage4_no_save_replay.torch.tensor', return_value=vote) as tensor, \
             patch('tools.flash_next_stage4_no_save_replay.dist.all_reduce') as reduce:
            session = NoSaveReplaySession(self.loader, dp_group=self.group, reduction_device='cuda:1')
            self.assertTrue(session._agree(False))
            self.assertEqual(session.buffer.device, torch.device('cuda:1'))
            tensor.assert_called_once_with([0], dtype=torch.int64, device=torch.device('cuda:1'))
            reduce.assert_called_once_with(vote, op=torch.distributed.ReduceOp.SUM, group=self.group)


if __name__ == '__main__':
    unittest.main()
