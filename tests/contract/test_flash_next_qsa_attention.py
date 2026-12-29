"""Compare project QSA attention with the pinned native training forward."""

import os
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F


@pytest.mark.skipif(os.environ.get('QWEN_MEGATRON_CPU_CONTRACT') != '1', reason='requires pinned Megatron')
@pytest.mark.parametrize('lengths,budget', [([8, 5], 2), ([11, 9, 2], 2), ([12, 8], 2)])
@pytest.mark.parametrize('mtp', [False, True])
@pytest.mark.parametrize('padding', [False, True])
def test_project_attention_matches_native_and_returns_trainable_kl(lengths, budget, mtp, padding):
    from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import (
        QwenSparseSelfAttention, QSASelection, build_qsa_dense_mask,
    )
    from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa_selection import select_document_blocks
    from qwen_sft.megatron.flash_next.qsa_attention import qsa_attention_forward
    from qwen_sft.megatron.flash_next.qsa_indexer import project_indexer_features
    from qwen_sft.megatron.flash_next.qsa_packed_shortcut import bind_validated_offsets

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
            self.compress_ratio, self.token_budget, self.block_topk = 4, budget * 4, budget
            self.calls = 0
            self.rotary_interleaved = False
            self.config = SimpleNamespace(apply_rotary_pos_emb_in_fp32=False, context_parallel_size=1,
                                          tensor_model_parallel_size=1)
            self.index_qk_proj = nn.Linear(6, 12, bias=False)
            self.q_layernorm, self.k_layernorm = Norm(), Norm()
        def forward(self, hidden, freqs, packed):
            self.calls += 1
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
            return hidden.shape[0] <= budget * 4 + 3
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
    valid = tuple(lengths[:-1]) + ((0 if padding else lengths[-1]),)
    ref_output, ref_bias = QwenSparseSelfAttention.forward(attention, hidden, None,
                                                           rotary_pos_emb=rope, packed_seq_params=packed)
    baseline = qsa_attention_forward(attention, hidden, None, rope, packed, lengths,
                                     valid_lengths=valid, mtp=mtp, query_chunk=3)
    baseline_indexer_grads = torch.autograd.grad(baseline.kl_sum, tuple(attention.indexer.parameters()), retain_graph=True)
    bind_validated_offsets(packed, lengths)
    before_calls = attention.indexer.calls
    disabled = qsa_attention_forward(attention, hidden, None, rope, packed, lengths,
                                     valid_lengths=valid, mtp=mtp, query_chunk=3)
    assert attention.indexer.calls == before_calls + 1  # default follows the original path
    torch.testing.assert_close(disabled.kl_sum, baseline.kl_sum, rtol=0, atol=0)
    attention._flash_qsa_packed_shortcut = True
    before_calls = attention.indexer.calls
    if max(lengths) // 4 > budget:
        with pytest.raises(RuntimeError, match='shortcut proof failed'):
            qsa_attention_forward(attention, hidden, None, rope, packed, lengths,
                                  valid_lengths=valid, mtp=mtp, query_chunk=3)
        assert attention.indexer.calls == before_calls
        return
    result = qsa_attention_forward(attention, hidden, None, rope, packed, lengths,
                                    valid_lengths=valid, mtp=mtp, query_chunk=3)
    if max(lengths) // 4 <= budget:
        assert attention.indexer.calls == before_calls  # only hard selection was skipped
    else:
        assert attention.indexer.calls == before_calls + 1
    torch.testing.assert_close(result.kl_sum, baseline.kl_sum, rtol=0, atol=0)
    result_indexer_grads = torch.autograd.grad(result.kl_sum, tuple(attention.indexer.parameters()), retain_graph=True)
    for before, after in zip(baseline_indexer_grads, result_indexer_grads, strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
    assert ref_bias is result.bias is None
    torch.testing.assert_close(result.output, ref_output)
    main_params = (hidden, *attention.qkv.parameters(), *attention.linear_proj.parameters())
    native_grads = torch.autograd.grad(ref_output.square().sum(), main_params, retain_graph=True)
    project_grads = torch.autograd.grad(result.output.square().sum(), main_params, retain_graph=True)
    for a, b in zip(native_grads, project_grads, strict=True):
        torch.testing.assert_close(a, b)
    indexer_params = tuple(attention.indexer.parameters())
    aux_grads = torch.autograd.grad(result.kl_sum, indexer_params)
    assert all(g.isfinite().all() for g in aux_grads)
    # With at most one visible block per effective query, both distributions
    # are identically one, so KL and its gradients correctly equal zero.
    if max(valid) - int(mtp) >= 8:
        assert all(g.abs().sum() > 0 for g in aux_grads)
    assert result.valid_queries == sum(max(0, n - int(mtp) - 3) for n in valid)
    assert result.pruned_queries == sum(max(0, n - int(mtp) - 11) for n in valid)


@pytest.mark.skipif(os.environ.get('QWEN_MEGATRON_CPU_CONTRACT') != '1', reason='requires pinned Megatron')
def test_flash_vl_layout_validation_binds_shortcut_and_rejects_stale_offsets():
    from qwen_sft.megatron.flash_next.vl_model import _packed_lengths
    from qwen_sft.megatron.flash_next.qsa_packed_shortcut import all_blocks_selected

    lengths, valid = (11, 9, 2), (11, 9, 0)
    offsets = torch.tensor([0, 11, 20, 22], dtype=torch.int32)
    packed = SimpleNamespace(qkv_format='thd', cu_seqlens_q=offsets, cu_seqlens_kv=offsets,
                             cu_seqlens_q_padded=None, cu_seqlens_kv_padded=None, local_cp_size=None)
    indexer = SimpleNamespace(compress_ratio=4, block_topk=2)
    config = SimpleNamespace(qsa_force_sparse=False)
    assert _packed_lengths({'segment_lengths': lengths, 'valid_lengths': valid}, packed, 22) == (lengths, valid)
    assert not all_blocks_selected(packed, lengths, indexer, config)
    assert _packed_lengths({'segment_lengths': lengths, 'valid_lengths': valid}, packed, 22,
                           bind_shortcut=True) == (lengths, valid)
    assert all_blocks_selected(packed, lengths, indexer, config)
    packed.cu_seqlens_q.add_(1)
    assert not all_blocks_selected(packed, lengths, indexer, config)
    with pytest.raises(ValueError, match='offsets'):
        _packed_lengths({'segment_lengths': lengths, 'valid_lengths': valid}, packed, 22)
