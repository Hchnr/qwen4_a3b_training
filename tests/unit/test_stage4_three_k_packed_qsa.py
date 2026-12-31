import copy
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch

from qwen_sft.megatron.flash_next.qsa_packed_shortcut import (
    all_blocks_selected, bind_validated_offsets, packed_shortcut_enabled,
)
from tools.flash_next_stage4_three_k_launch_binding import _local, plan_identity
from test_stage4_three_k_launch_binding import bindings, manifest


class PackedQSAShortcutTest(unittest.TestCase):
    def test_proof_fails_closed_on_stale_offsets_and_long_physical_padding(self):
        lengths = (1101, 843, 612, 516)
        offsets = torch.tensor([0, 1101, 1944, 2556, 3072], dtype=torch.int32)
        packed = SimpleNamespace(cu_seqlens_q=offsets, cu_seqlens_kv=offsets,
                                 cu_seqlens_q_padded=None, cu_seqlens_kv_padded=None)
        indexer = SimpleNamespace(compress_ratio=4, block_topk=512)
        config = SimpleNamespace(qsa_force_sparse=False)
        self.assertFalse(all_blocks_selected(packed, lengths, indexer, config))
        bind_validated_offsets(packed, lengths)
        self.assertTrue(all_blocks_selected(packed, lengths, indexer, config))
        offsets[1] += 1
        self.assertFalse(all_blocks_selected(packed, lengths, indexer, config))
        long_lengths = (1000, 2072)
        long_offsets = torch.tensor([0, 1000, 3072], dtype=torch.int32)
        packed.cu_seqlens_q = packed.cu_seqlens_kv = long_offsets
        bind_validated_offsets(packed, long_lengths)
        self.assertFalse(all_blocks_selected(packed, long_lengths, indexer, config))

    def test_runtime_identity_binds_shortcut_and_implicit_mode(self):
        nodes = bindings()
        ids = [plan_identity(nodes[i], i) for i in range(2)]
        m = manifest('B', ids)
        m.update(qsa_mode='packed_shortcut', qsa_dense_implicit=True, comparison_scope='single_arm')
        with patch.dict(os.environ, {'QWEN_FLASH_QSA_PACKED_SHORTCUT':'1',
                                    'QWEN_FLASH_QSA_DENSE_IMPLICIT':'1'}, clear=True):
            self.assertTrue(packed_shortcut_enabled())
            _local(m, copy.deepcopy(m), lambda *_: True, nodes[0], 0, 0, 'a'*64, 16, 8)
            with patch.dict(os.environ, {'QWEN_FLASH_QSA_DENSE_IMPLICIT':'0'}):
                with self.assertRaises(ValueError):
                    _local(m, copy.deepcopy(m), lambda *_: True, nodes[0], 0, 0, 'a'*64, 16, 8)
        with patch.dict(os.environ, {'QWEN_FLASH_QSA_PACKED_SHORTCUT':'bad'}, clear=True):
            with self.assertRaises(ValueError): packed_shortcut_enabled()

if __name__ == '__main__': unittest.main()
