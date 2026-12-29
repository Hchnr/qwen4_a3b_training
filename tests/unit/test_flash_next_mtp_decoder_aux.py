import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from qwen_sft.megatron.flash_next.mtp import MTPInputFusion
from qwen_sft.megatron.flash_next.mtp_decoder import MTPAdapter, MTPDecoder


class QSALayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.8))
        self.calls = []

    def forward(self, hidden, **kwargs):
        self.calls.append(kwargs)
        assert kwargs['mtp'] is True
        assert kwargs['segment_lengths'] == [4, 4]
        assert kwargs['valid_lengths'] == [4, 4]
        return hidden * self.weight, (hidden - 0.2).square().sum() * self.weight


class Mixer(nn.Module):
    def forward(self, hidden):
        return hidden.reshape(*hidden.shape[:-1], 4, -1).mean(-2)


def test_mtp_decoder_keeps_qsa_loss_and_checkpoint_gradients():
    torch.manual_seed(1)
    qsa = QSALayer()
    model = MTPAdapter(MTPInputFusion(3), MTPDecoder(qsa, Mixer(), qsa_auxiliary=True))
    hidden = torch.randn(8, 1, 12, requires_grad=True)
    embedding = torch.randn(8, 1, 3, requires_grad=True)
    calls = []
    hook = qsa.register_forward_hook(lambda *args: calls.append(1))

    def forward(hidden, embedding):
        return model(hidden, embedding, segment_lengths=[4, 4], valid_lengths=[4, 4], query_chunk=3)

    output, kl = forward(hidden, embedding)
    params = (hidden, embedding, *model.parameters())
    expected = torch.autograd.grad(output.square().sum() + kl, params)
    output2, kl2 = checkpoint(forward, hidden, embedding, use_reentrant=False)
    observed = torch.autograd.grad(output2.square().sum() + kl2, params)
    for a, b in zip((output, kl, *expected), (output2, kl2, *observed), strict=True):
        torch.testing.assert_close(a, b)
    assert len(calls) >= 2 and all(x['query_chunk'] == 3 for x in qsa.calls)
    hook.remove()
    with pytest.raises(ValueError, match='document boundaries'):
        model(hidden, embedding)


def test_mtp_rejects_missing_or_nonscalar_auxiliary_loss():
    class Wrong(nn.Module):
        def forward(self, hidden, **kwargs):
            return hidden, None
    decoder = MTPDecoder(Wrong(), Mixer(), qsa_auxiliary=True)
    with pytest.raises(RuntimeError, match='scalar KL'):
        decoder(torch.randn(8, 1, 12), segment_lengths=[8])
    class Vector(nn.Module):
        def forward(self, hidden, **kwargs):
            return hidden, torch.ones(2)
    decoder = MTPDecoder(Vector(), Mixer(), qsa_auxiliary=True)
    with pytest.raises(RuntimeError, match='scalar KL'):
        decoder(torch.randn(8, 1, 12), segment_lengths=[8])
    native = MTPDecoder(Wrong(), Mixer())
    with pytest.raises(ValueError, match='boundaries'):
        native(torch.randn(8, 1, 12), segment_lengths=[8])
