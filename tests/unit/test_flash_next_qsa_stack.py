import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from qwen_sft.megatron.flash_next.qsa_stack import run_layers_with_qsa


class TinyLayer(nn.Module):
    def __init__(self, qsa):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.1))
        self.qsa = qsa

    def forward(self, hidden, **kwargs):
        result = hidden * self.scale
        if self.qsa:
            assert kwargs['segment_lengths'] == [4, 4]
            return result, (hidden - 0.2).square().sum() * self.scale
        assert 'segment_lengths' not in kwargs
        return result, None


def test_explicit_stack_retains_per_layer_kl_during_checkpoint_replay():
    layers = nn.ModuleList([TinyLayer(True), TinyLayer(False), TinyLayer(True)])
    initial = torch.randn(8, 1, 3, requires_grad=True)
    kwargs = dict(qsa_layer_indices=[0, 2], attention_mask=None, rotary_pos_emb=None,
                  packed_seq_params=object(), segment_lengths=[4, 4])
    hidden, losses = run_layers_with_qsa(layers, initial, **kwargs)
    loss = hidden.square().sum() + sum(losses)
    expected = torch.autograd.grad(loss, (initial, *layers.parameters()))
    ckpt = lambda fn, x: checkpoint(fn, x, use_reentrant=False)
    hidden2, losses2 = run_layers_with_qsa(layers, initial, **kwargs,
                                            checkpoint_indices=[0, 2], checkpoint_fn=ckpt)
    observed = torch.autograd.grad(hidden2.square().sum() + sum(losses2), (initial, *layers.parameters()))
    assert len(losses) == len(losses2) == 2
    torch.testing.assert_close(hidden, hidden2)
    for a, b in zip((*losses, *expected), (*losses2, *observed), strict=True):
        torch.testing.assert_close(a, b)
    with pytest.raises(ValueError, match='checkpoint'):
        run_layers_with_qsa(layers, initial, **kwargs, checkpoint_indices=[1], checkpoint_fn=ckpt)
