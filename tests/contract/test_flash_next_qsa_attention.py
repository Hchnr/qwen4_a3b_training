"""Compare project QSA attention with the pinned native training forward."""

import os
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F


@pytest.mark.skipif(os.environ.get('QWEN_MEGATRON_CPU_CONTRACT') != '1', reason='requires pinned Megatron')
@pytest.mark.parametrize('lengths,budget', [([8, 5], 2), ([12, 8], 2)])
def test_project_attention_matches_native_and_returns_trainable_kl(lengths, budget, tmp_path):
    from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import (
        QwenSparseSelfAttention, QSASelection, build_qsa_dense_mask,
    )
    from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa_selection import select_document_blocks
    from qwen_sft.megatron.flash_next.qsa_attention import qsa_attention_forward
    from qwen_sft.megatron.flash_next.qsa_indexer import project_indexer_features

    class Norm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor([0.7, 1.0, 1.3, 0.8]))
        def forward(self, x):
            return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * self.weight

    class Index(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_heads, self.kv_heads, self.head_dim = 2, 1, 4
            self.compress_ratio, self.token_budget = 4, budget * 4
            self.rotary_interleaved = False
            self.config = SimpleNamespace(apply_rotary_pos_emb_in_fp32=False, context_parallel_size=1,
                                          tensor_model_parallel_size=1)
            self.index_qk_proj = nn.Linear(6, 12, bias=False)
            self.q_layernorm, self.k_layernorm = Norm(), Norm()
        def forward(self, hidden, freqs, packed):
            with torch.no_grad():
                features = project_indexer_features(self, hidden[:, 0], freqs[:, 0, 0], lengths)
                blocks = max(lengths) // 4
                padded = torch.zeros((len(lengths), blocks, 4))
                valid = torch.zeros((len(lengths), blocks), dtype=torch.bool)
                for i, keys in enumerate(features.keys):
                    padded[i, :keys.shape[0]] = keys
                    valid[i, :keys.shape[0]] = True
                docs = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
                pos = torch.cat([torch.arange(n) for n in lengths])
                bits, all_selected = select_document_blocks(features.queries, padded, valid, docs, pos,
                                                            compress_ratio=4, block_topk=budget)
                nbytes = bits.shape[1]
                return QSASelection(docs[None, :], pos[None, :], bits.flatten(), nbytes,
                                    torch.tensor(nbytes), 4, all_selected)

    class Core(nn.Module):
        softmax_scale = 0.5
        def __init__(self):
            super().__init__()
            self._selection = None
        def set_selection(self, selection):
            self._selection = selection
        def forward(self, q, k, v, mask, **kwargs):
            if hasattr(self._selection, 'selected_bits'):
                full = build_qsa_dense_mask(self._selection, q.shape[0])[0]
            else:
                docs = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
                pos = torch.cat([torch.arange(n) for n in lengths])
                full = (docs[:, None] == docs[None, :]) & (pos[:, None] >= pos[None, :])
            scores = torch.einsum('thd,shd->hts', q, k.repeat_interleave(2, dim=1)) * self.softmax_scale
            probs = scores.masked_fill(~full[None], -torch.inf).softmax(-1)
            return torch.einsum('hts,shd->thd', probs, v.repeat_interleave(2, dim=1)).flatten(1)

    class Projection(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(8, 6, bias=False)
        def forward(self, x):
            return self.linear(x), None

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(qwen4_mrope=True, flash_decode=False, sequence_parallel=False,
                                          context_parallel_size=1, tensor_model_parallel_size=1,
                                          no_rope_freq=None, attention_output_gate=True, apply_rope_fusion=False,
                                          apply_rotary_pos_emb_in_fp32=False, rotary_interleaved=False)
            self.indexer = Index()
            self.core_attention = Core()
            self.qkv = nn.Linear(6, 24, bias=False)
            self.linear_proj = Projection()
            self.layer_number = 1
            self.attn_mask_type = None
            self.checkpoint_core_attention = False
        def _can_skip_indexer(self, hidden, packed):
            return max(lengths) <= budget * 4 + 3
        def get_query_key_value_tensors(self, hidden, key_value_states, output_gate=False):
            out = self.qkv(hidden)
            q, k, v, gate = torch.split(out, [8, 4, 4, 8], dim=-1)
            return q.reshape(-1, 1, 2, 4), k.reshape(-1, 1, 1, 4), v.reshape(-1, 1, 1, 4), gate
        def _adjust_key_value_for_inference(self, context, q, k, v, rope, cos, sin, offset):
            return q, k, v, rope, None, None
        def _apply_output_gate(self, x, gate):
            return x * torch.sigmoid(gate)

    torch.manual_seed(140)
    attention = Attention()
    total = sum(lengths)
    offsets = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    packed = SimpleNamespace(qkv_format='thd', cu_seqlens_q=offsets, cu_seqlens_kv=offsets,
                             cu_seqlens_q_padded=None, cu_seqlens_kv_padded=None, local_cp_size=None)
    hidden = torch.randn(total, 1, 6, requires_grad=True)
    rope = torch.randn(total, 1, 1, 2)
    ref_output, ref_bias = QwenSparseSelfAttention.forward(attention, hidden, None,
                                                           rotary_pos_emb=rope, packed_seq_params=packed)
    from qwen_sft.megatron.flash_next.mfu_runtime import FlashRuntimeAudit, capture_forward
    audit = FlashRuntimeAudit(tmp_path, 1, rank=0, world_size=1, dp_rank=0, dp_size=1,
                              synchronize=lambda: None, clock=iter((1., 2.)).__next__)
    audit.begin(1)
    with capture_forward(audit):
        result = qsa_attention_forward(attention, hidden, None, rope, packed, lengths, query_chunk=3)
    audit.end()
    assert len(audit.qsa) == 1
    assert audit.qsa[0]['useful_main_queries'] == total
    assert audit.qsa[0]['main_attention_backend'] == 'UNOBSERVED'  # mock core has no dense child
    assert audit.qsa[0]['selection_type'] in ('_DenseQSASelection', 'QSASelection')
    assert ref_bias is result.bias is None
    torch.testing.assert_close(result.output, ref_output)
    main_params = (hidden, *attention.qkv.parameters(), *attention.linear_proj.parameters())
    native_grads = torch.autograd.grad(ref_output.square().sum(), main_params, retain_graph=True)
    project_grads = torch.autograd.grad(result.output.square().sum(), main_params, retain_graph=True)
    for a, b in zip(native_grads, project_grads, strict=True):
        torch.testing.assert_close(a, b)
    indexer_params = tuple(attention.indexer.parameters())
    aux_grads = torch.autograd.grad(result.kl_sum, indexer_params)
    assert all(g.isfinite().all() and g.abs().sum() > 0 for g in aux_grads)
    assert result.valid_queries == sum(max(0, n - 3) for n in lengths)
    assert result.pruned_queries == sum(max(0, n - 11) for n in lengths)
