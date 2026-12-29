"""QSA layer must return the attention loss alongside native layer output."""

import os

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


@pytest.mark.skipif(os.environ.get('QWEN_MEGATRON_CPU_CONTRACT') != '1', reason='requires pinned Megatron')
def test_layer_plumbing_and_checkpoint_preserve_aux_gradient():
    from qwen_sft.megatron.flash_next.qsa_layer import qsa_layer_forward

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(0.8))
        def forward(self, hidden, mask, **kwargs):
            return hidden * self.scale, None, ((hidden - 0.4) * self.scale).square().sum()

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.per_layer_embedding = None
            self.self_attention = Attention()
            self.mlp_scale = nn.Parameter(torch.tensor(1.2))
        def _run_input_layernorm(self, hidden):
            return hidden * 0.5, hidden, ('connection-state',)
        def attention_bda_and_cross_attention(self, out, residual, **kwargs):
            assert kwargs['attn_state'] == ('connection-state',) and out[1] is None
            return residual + out[0], None
        def _forward_mlp(self, hidden, context, **kwargs):
            assert context is None
            return hidden * self.mlp_scale
        def forward(self, hidden):
            return qsa_layer_forward(self, hidden, attention_mask=None, rotary_pos_emb=None,
                                     packed_seq_params=object(), segment_lengths=[8])

    layer = Layer()
    h = torch.randn(8, 1, 3, requires_grad=True)
    observed_hooks = []
    hook = layer.self_attention.register_forward_hook(lambda *args: observed_hooks.append(1))
    output, kl = layer(h)
    expected = torch.autograd.grad(output.square().sum() + kl, (h, *layer.parameters()))
    output2, kl2 = checkpoint(layer, h, use_reentrant=False)
    actual = torch.autograd.grad(output2.square().sum() + kl2, (h, *layer.parameters()))
    for a, b in zip((output, kl, *expected), (output2, kl2, *actual), strict=True):
        torch.testing.assert_close(a, b)
    assert len(observed_hooks) >= 2
    hook.remove()
    layer.per_layer_embedding = object()
    with pytest.raises(ValueError, match='PLE'):
        layer(h)
