"""Compare differentiable indexer features to the pinned native operations."""

import os
from types import SimpleNamespace

import pytest
import torch
from torch import nn


@pytest.mark.skipif(os.environ.get('QWEN_MEGATRON_CPU_CONTRACT') != '1', reason='requires pinned Megatron')
@pytest.mark.parametrize('interleaved', [False, True])
@pytest.mark.parametrize('in_fp32', [False, True])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_indexer_matches_native_pool_norm_and_absolute_rope(interleaved, in_fp32, dtype):
    from megatron.bridge.models.qwen.qwen3.modeling.rope import apply_rotary_pos_emb_absolute
    from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import QSAIndexer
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
            self.n_heads, self.kv_heads, self.head_dim, self.compress_ratio = 2, 1, 4, 4
            self.rotary_interleaved = interleaved
            self.config = SimpleNamespace(apply_rotary_pos_emb_in_fp32=in_fp32,
                                          rotary_interleaved=interleaved, apply_rope_fusion=False)
            self.index_qk_proj = nn.Linear(6, 12, bias=False)
            self.q_layernorm, self.k_layernorm = Norm(), Norm()

    torch.manual_seed(318)
    indexer = Index().to(dtype)
    lengths = [5, 8, 3]
    hidden = torch.randn(sum(lengths), 6).to(dtype)
    frequencies = torch.randn(sum(lengths), 2)
    actual = project_indexer_features(indexer, hidden, frequencies, lengths)
    qk = indexer.index_qk_proj(hidden)
    q = indexer.q_layernorm(qk[:, :8].reshape(-1, 4)).reshape(-1, 1, 2, 4)
    ref_q = apply_rotary_pos_emb_absolute(q, frequencies[:, None, None, :], indexer.config).squeeze(1)
    docs = torch.repeat_interleave(torch.arange(3), torch.tensor(lengths))
    positions = torch.cat([torch.arange(n) for n in lengths])
    pooled, block_positions, block_valid = QSAIndexer._pool_keys(
        indexer, qk[:, 8:], docs, positions, max(lengths), num_docs=3)
    shape = pooled.shape
    normed = indexer.k_layernorm(pooled.reshape(-1, 4))
    starts = torch.tensor([0, 5, 13])
    indices = (starts[:, None] + block_positions).clamp_max(sum(lengths) - 1)
    block_freqs = frequencies[indices.flatten(), None, None, :]
    ref_keys = QSAIndexer._rope_at_positions(
        indexer, normed, block_freqs, torch.arange(normed.shape[0])).reshape(shape)
    torch.testing.assert_close(actual.queries, ref_q)
    for i, keys in enumerate(actual.keys):
        torch.testing.assert_close(keys, ref_keys[i, block_valid[i]])
    q_weights = torch.randn_like(ref_q)
    key_weights = torch.randn_like(ref_keys)
    actual_loss = (actual.queries * q_weights).sum()
    ref_loss = (ref_q * q_weights).sum()
    for i, keys in enumerate(actual.keys):
        actual_loss = actual_loss + (keys * key_weights[i, block_valid[i]]).sum()
        ref_loss = ref_loss + (ref_keys[i, block_valid[i]] * key_weights[i, block_valid[i]]).sum()
    params = tuple(indexer.parameters())
    actual_grads = torch.autograd.grad(actual_loss, params)
    ref_grads = torch.autograd.grad(ref_loss, params)
    for got, want in zip(actual_grads, ref_grads, strict=True):
        torch.testing.assert_close(got, want, atol=0.03 if dtype == torch.bfloat16 else 2e-6,
                                   rtol=0.02 if dtype == torch.bfloat16 else 2e-6)
