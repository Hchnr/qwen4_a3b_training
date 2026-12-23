"""Exercise the packed-THD QSA shortcut against the pinned native route."""

import os
from dataclasses import replace
from types import SimpleNamespace

import pytest


pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN4_MEGATRON_CPU_CONTRACT") != "1", reason="requires pinned Megatron",
)


def test_action58_short_documents_use_the_same_native_dense_attention(monkeypatch):
    import torch
    import torch.nn.functional as F
    from megatron.bridge.models.qwen.qwen4_exp.modeling import qsa
    from megatron.core.transformer.module import MegatronModule

    from qwen4_train.megatron import qsa as action58_qsa

    action58_packed_seq_params = action58_qsa.action58_packed_seq_params

    class Projection(torch.nn.Linear):
        def forward(self, hidden_states):
            return super().forward(hidden_states), None

    class DenseAttention(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()

        def forward(self, q, k, v, attention_mask, *, packed_seq_params, **kwargs):
            offsets = packed_seq_params.cu_seqlens_q.tolist()
            masks = [torch.ones(end - start, end - start, dtype=torch.bool).tril()
                     for start, end in zip(offsets[:-1], offsets[1:], strict=True)]
            mask = torch.block_diag(*masks)
            return F.scaled_dot_product_attention(q[None], k[None], v[None], attn_mask=mask)[0]

    def cpu_attention_forward(self, hidden_states, attention_mask, *, packed_seq_params, **kwargs):
        q, k, v = hidden_states.squeeze(1).chunk(3, dim=-1)
        return self.core_attention(q, k, v, attention_mask, packed_seq_params=packed_seq_params), None

    # Keep the native indexer and core-attention route. Replace the base attention
    # projection and Transformer Engine kernel with CPU operations for this test.
    monkeypatch.setattr(qsa.Qwen3VLSelfAttention, "forward", cpu_attention_forward)
    config = SimpleNamespace(
        qsa_force_sparse=False, context_parallel_size=1, sequence_parallel=False,
        qwen4_mrope=True, apply_rope_fusion=False, apply_rotary_pos_emb_in_fp32=False,
        rotary_interleaved=False, kv_channels=4, attention_dropout=0.0,
    )
    attention = qsa.QwenSparseSelfAttention.__new__(qsa.QwenSparseSelfAttention)
    MegatronModule.__init__(attention, config)
    attention.pg_collection = SimpleNamespace(cp=None, tp=None)
    attention.indexer = qsa.QSAIndexer.__new__(qsa.QSAIndexer)
    indexer = attention.indexer
    MegatronModule.__init__(indexer, config)
    indexer.pg_collection = attention.pg_collection
    indexer.compress_ratio, indexer.block_topk = 2, 2
    indexer.n_heads, indexer.kv_heads, indexer.head_dim = 1, 1, 4
    indexer.rotary_interleaved = False
    indexer.index_qk_proj = Projection(12, 8, bias=False).requires_grad_(False)
    indexer.q_layernorm = torch.nn.Identity()
    indexer.k_layernorm = torch.nn.Identity()
    attention.core_attention = qsa.QSACoreAttention(
        config, 1, None, "self", DenseAttention,
    )

    input_ids = torch.arange(13)[None, :]
    packed = action58_packed_seq_params(input_ids, (4, 5, 4))
    assert packed.cu_seqlens_q.tolist() == [0, 4, 9, 13]
    assert packed.cu_seqlens_q is packed.cu_seqlens_kv
    assert packed.total_tokens == 13 and packed.max_seqlen_q == 5
    assert packed.seq_idx.tolist() == [[0] * 4 + [1] * 5 + [2] * 4]
    state = torch.linspace(-1, 1, 13 * 12).view(13, 1, 12)
    rotary = torch.zeros(13, 1, 1, 4)
    labels = torch.arange(13) % 4
    selected = []
    indexer.register_forward_hook(lambda module, args, result: selected.append(result.all_selected))

    def train_step():
        hidden_states = state.detach().requires_grad_()
        output, _ = attention(hidden_states, None, rotary_pos_emb=rotary, packed_seq_params=packed)
        loss = F.cross_entropy(output, labels)
        loss.backward()
        return output, loss, hidden_states.grad

    expected = train_step()
    assert selected == [True]
    assert isinstance(attention.core_attention._selection, qsa.QSASelection)
    action58_qsa.enable_action58_packed_qsa([attention])
    actual = train_step()
    assert selected == [True]
    assert attention.core_attention._selection is qsa._DENSE_QSA_SELECTION
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)

    # Force-sparse and non-Action58 provenance keep the native predicate.
    config.qsa_force_sparse = True
    assert not attention._can_skip_indexer(state, packed)
    config.qsa_force_sparse = False
    untrusted = qsa.PackedSeqParams(
        qkv_format="thd", cu_seqlens_q=packed.cu_seqlens_q, cu_seqlens_kv=packed.cu_seqlens_kv,
        max_seqlen_q=5, max_seqlen_kv=5, total_tokens=13,
    )
    assert not attention._can_skip_indexer(state, untrusted)
    assert not attention._can_skip_indexer(state, replace(packed, cu_seqlens_q_padded=packed.cu_seqlens_q))
    assert not attention._can_skip_indexer(state[:-1], packed)
    assert not attention._can_skip_indexer(state, action58_packed_seq_params(input_ids, (6, 7)))
    with pytest.raises(ValueError, match="cover every position"):
        action58_packed_seq_params(input_ids, (4, 5, 3))

    config.sequence_parallel = True
    monkeypatch.setattr(action58_qsa, "get_pg_size", lambda group: 2)
    tp_metadata = action58_packed_seq_params(torch.arange(14)[None, :], (5, 4, 5))
    tp_hidden = state[:7]
    assert attention._can_skip_indexer(tp_hidden, tp_metadata)
    assert not attention._can_skip_indexer(tp_hidden, packed)

    def compiled_selection(hidden_states, packed_seq_params):
        if attention._can_skip_indexer(hidden_states, packed_seq_params):
            return hidden_states + 1
        return hidden_states - 1

    route = torch.compile(compiled_selection, backend="eager", fullgraph=True, dynamic=True)
    torch.testing.assert_close(route(tp_hidden, tp_metadata), tp_hidden + 1, rtol=0, atol=0)
