"""CPU checks for the isolated Flash-Next MTP input alignment and fusion."""

import pytest
import torch
from torch.nn import functional as F

from qwen_sft.megatron.flash_next.mtp import MTPInputFusion, gemma_rms_norm, shift_mtp_inputs


def test_shift_next_embedding_and_already_shifted_targets():
    # A [p0,p1,a,b,end,sep] becomes five input positions. A separate B
    # contains a distinctive visual feature at its second position.
    embeddings = torch.arange(16, dtype=torch.float64).reshape(8, 2).requires_grad_()
    labels = torch.tensor([0, 10, 11, 12, 0, 0, 99, 0])
    mask = torch.tensor([0., 1., 1., 1., 0., 0., 1., 0.])
    shifted = shift_mtp_inputs(embeddings, labels, mask, [5, 3])
    assert shifted.labels.tolist() == [10, 11, 12, 0, 0, 99, 0, 0]
    assert shifted.loss_mask.tolist() == [1., 1., 1., 0., 0., 1., 0., 0.]
    assert shifted.next_input_valid.tolist() == [True, True, True, True, False, True, True, False]
    torch.testing.assert_close(shifted.embeddings[5], embeddings[6])
    assert shifted.embeddings[[4, 7]].count_nonzero() == 0
    shifted.embeddings.sum().backward()
    assert embeddings.grad[0].count_nonzero() == embeddings.grad[5].count_nonzero() == 0
    assert torch.equal(embeddings.grad[1:5], torch.ones(4, 2, dtype=torch.float64))
    assert torch.equal(embeddings.grad[6:], torch.ones(2, 2, dtype=torch.float64))


def test_shift_padding_and_next_document_cannot_leak():
    x = torch.arange(24, dtype=torch.float64).reshape(8, 3)
    labels = torch.arange(8)
    mask = torch.ones(8)
    a = shift_mtp_inputs(x, labels, mask, [5, 3], valid_lengths=[3, 2])
    modified = x.clone()
    modified[3:] = 5000
    b = shift_mtp_inputs(modified, labels, mask, [5, 3], valid_lengths=[3, 2])
    torch.testing.assert_close(a.embeddings[:5], b.embeddings[:5])
    assert a.next_input_valid.tolist() == [True, True, False, False, False, True, False, False]
    assert a.labels.tolist() == [1, 2, 0, 0, 0, 6, 0, 0]
    assert a.loss_mask.tolist() == [1, 1, 0, 0, 0, 1, 0, 0]
    with pytest.raises(ValueError, match="segment lengths"):
        shift_mtp_inputs(x, labels, mask, [5, 3], valid_lengths=[6, 2])


def test_gemma_rmsnorm_uses_one_plus_raw_gamma():
    x = torch.tensor([[1., 2., 3., 4.]], dtype=torch.float64)
    w = torch.tensor([.1, -.2, .3, -.4], dtype=torch.float64)
    expected = x / torch.sqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6) * (1 + w)
    torch.testing.assert_close(gemma_rms_norm(x, w), expected)
    with pytest.raises(ValueError):
        gemma_rms_norm(x, w[:2])


def test_fusion_full_width_norm_before_four_stream_projection():
    torch.manual_seed(22)
    fusion = MTPInputFusion(3, dtype=torch.float64)
    with torch.no_grad():
        fusion.pre_fc_norm_hidden.weight.copy_(torch.linspace(-.2, .3, 12))
        fusion.pre_fc_norm_embedding.weight.copy_(torch.tensor([.1, .2, -.1]))
    h = torch.arange(1., 25., dtype=torch.float64).reshape(2, 12).requires_grad_()
    e = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    result = fusion(h, e)
    h_norm = h / torch.sqrt(h.square().mean(-1, keepdim=True) + 1e-6)
    h_norm = h_norm * (1 + fusion.pre_fc_norm_hidden.weight)
    e_norm = e / torch.sqrt(e.square().mean(-1, keepdim=True) + 1e-6)
    e_norm = e_norm * (1 + fusion.pre_fc_norm_embedding.weight)
    expected = (F.linear(h_norm.reshape(2, 4, 3), fusion.fc_hidden.weight)
                + F.linear(e_norm, fusion.fc_embedding.weight).unsqueeze(1)).reshape(2, 12)
    torch.testing.assert_close(result, expected)
    result.square().sum().backward()
    for p in (h, e, *fusion.parameters()):
        assert p.grad is not None and p.grad.abs().sum() > 0
    assert set(fusion.state_dict()) == {'pre_fc_norm_hidden.weight', 'pre_fc_norm_embedding.weight',
                                        'fc_hidden.weight', 'fc_embedding.weight'}


def test_combined_gradients_add_and_image_feature_receives_gradient():
    torch.manual_seed(99)
    fusion = MTPInputFusion(2, dtype=torch.float64)
    inputs = torch.randn(4, 2, dtype=torch.float64, requires_grad=True)
    hidden = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([0, 1, 0, 0])
    mask = torch.tensor([0., 1., 0., 0.], dtype=torch.float64)
    shifted = shift_mtp_inputs(inputs, labels, mask, [4])
    # The second input is an already merged image feature.
    mtp = fusion(hidden, shifted.embeddings)[0].sum()
    main = inputs.square().sum() + hidden.square().sum()
    params = (inputs, hidden, *fusion.parameters())
    g1 = torch.autograd.grad(main, params, retain_graph=True, allow_unused=True)
    g2 = torch.autograd.grad(mtp, params, retain_graph=True, allow_unused=True)
    together = torch.autograd.grad(main + mtp, params, allow_unused=True)
    for a, b, c, p in zip(g1, g2, together, params):
        expected = (a if a is not None else torch.zeros_like(p)) + (b if b is not None else torch.zeros_like(p))
        torch.testing.assert_close(c, expected)
    assert g2[0][1].abs().sum() > 0


def test_bf16_fusion_preserves_shape_and_dtype():
    fusion = MTPInputFusion(4, dtype=torch.bfloat16)
    out = fusion(torch.randn(3, 2, 16, dtype=torch.bfloat16), torch.randn(3, 2, 4, dtype=torch.bfloat16))
    assert out.shape == (3, 2, 16) and out.dtype == torch.bfloat16 and torch.isfinite(out).all()
    with pytest.raises(ValueError):
        fusion(torch.randn(3, 2, 15), torch.randn(3, 2, 4))
