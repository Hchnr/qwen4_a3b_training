"""Exercise the diagnostic QSA forwarding contract with the pinned runtime."""
from types import SimpleNamespace
from unittest import TestCase, main, skipIf
from unittest.mock import patch

import torch
try:
    from qwen_sft.megatron.flash_next import qsa_attention as m
except ModuleNotFoundError:
    m = None


@skipIf(m is None, 'pinned Megatron runtime is unavailable')
class PhaseForwardTest(TestCase):
    def test_core_receives_layer_and_marks_entry_and_exit(self):
        x = torch.zeros(2, 1, 4)
        packed = SimpleNamespace(qkv_format='thd', cu_seqlens_q_padded=None,
                                 cu_seqlens_q=None, cu_seqlens_kv_padded=None,
                                 cu_seqlens_kv=None)
        class Attention:
            config = SimpleNamespace(qwen4_mrope=True, attention_output_gate=False)
            layer_number = 13
            indexer = object()
            core_attention = object()
            attn_mask_type = None
            def _can_skip_indexer(self, *args): return True
            def get_query_key_value_tensors(self, *args): return x, x, x
            def linear_proj(self, value): return value, None
        calls, events = [], []
        def core(**kwargs):
            calls.append(kwargs['phase_layer'])
            return SimpleNamespace(attention_output=torch.zeros(2, 4), kl_sum=torch.tensor(0.),
                                   valid_queries=2, pruned_queries=0)
        with patch.object(m, 'apply_rotary_pos_emb_absolute', side_effect=lambda value, *a, **k: value), \
             patch.object(m, 'qsa_core_with_aux', side_effect=core), \
             patch.object(m, 'mark', side_effect=lambda event, **kw: events.append((event, kw.get('layer')))):
            result = m.FlashNextQSAAttention.forward(Attention(), x, None,
                rotary_pos_emb=torch.zeros(2, 1, 1, 4), packed_seq_params=packed, segment_lengths=(2,))
        self.assertEqual(len(result), 3)
        self.assertEqual(calls, [12])
        self.assertIn(('qsa.core.enter', 12), events)
        self.assertIn(('qsa.core.exit', 12), events)


if __name__ == '__main__': main()
