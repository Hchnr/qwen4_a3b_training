from types import SimpleNamespace

import pytest
import torch
from torch import nn

from qwen_sft.megatron.flash_next.qsa_indexer import project_indexer_features
from qwen_sft.megatron.flash_next.qsa_loss import qsa_kl_loss


class _Norm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(0.7, 1.3, d))

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * self.weight


class _Index(nn.Module):
    def __init__(self, interleaved=False, in_fp32=False):
        super().__init__()
        self.n_heads, self.kv_heads, self.head_dim, self.compress_ratio = 2, 1, 4, 4
        self.rotary_interleaved = interleaved
        self.config = SimpleNamespace(apply_rotary_pos_emb_in_fp32=in_fp32)
        self.index_qk_proj = nn.Linear(6, 12, bias=False)
        self.q_layernorm, self.k_layernorm = _Norm(4), _Norm(4)


@pytest.mark.parametrize('interleaved', [False, True])
@pytest.mark.parametrize('in_fp32', [False, True])
def test_segmented_indexer_preserves_gradient_and_boundaries(interleaved, in_fp32):
    torch.manual_seed(137)
    module = _Index(interleaved, in_fp32)
    hidden = torch.randn(23, 6, requires_grad=True)
    freqs = torch.randn(23, 2)
    result = project_indexer_features(module, hidden, freqs, [9, 10, 4], valid_lengths=[9, 10, 0])
    assert result.queries.shape == (23, 2, 4)
    assert [tuple(x.shape) for x in result.keys] == [(2, 4), (2, 4), (0, 4)]
    altered = hidden.detach().clone()
    altered[:9] *= 100
    altered[-4:] *= 100
    repeat = project_indexer_features(module, altered, freqs, [9, 10, 4], valid_lengths=[9, 10, 0])
    torch.testing.assert_close(result.queries[9:19], repeat.queries[9:19])
    torch.testing.assert_close(result.keys[1], repeat.keys[1])
    teacher_q, teacher_k = torch.randn(23, 4, 4), torch.randn(23, 2, 4)
    loss = qsa_kl_loss(result.queries, list(result.keys), teacher_q, teacher_k,
                       [9, 10, 4], valid_lengths=[9, 10, 0], budget_blocks=2).loss_sum
    loss.backward()
    assert hidden.grad is None
    grad = module.index_qk_proj.weight.grad
    assert torch.isfinite(grad).all() and grad[:8].abs().sum() > 0 and grad[8:].abs().sum() > 0
    assert module.q_layernorm.weight.grad.abs().sum() > 0
    assert module.k_layernorm.weight.grad.abs().sum() > 0


def test_invalid_metadata_rejected():
    module = _Index()
    hidden, freqs = torch.randn(9, 6), torch.randn(9, 2)
    with pytest.raises(ValueError, match='segment'):
        project_indexer_features(module, hidden, freqs, [8])
    with pytest.raises(ValueError, match='rotary'):
        project_indexer_features(module, hidden, freqs[:, :1], [9])
    module.kv_heads = 2
    with pytest.raises(ValueError, match='one key'):
        project_indexer_features(module, hidden, freqs, [9])
