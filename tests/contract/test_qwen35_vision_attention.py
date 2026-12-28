from types import SimpleNamespace

import pytest
import torch

from qwen_sft.megatron.vision_attention import _packed_frames, _per_frame_attention


def frames(device):
    cu = torch.tensor([0, 44, 44 + 204, 44 + 204 + 204], dtype=torch.int32, device=device)
    return _packed_frames(lambda grid: SimpleNamespace(
        qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, cu_seqlens_q_padded=None,
        cu_seqlens_kv_padded=None, max_seqlen_q=torch.tensor(204, device=device),
    ), None)


def test_vision_uses_frame_boundaries_and_rejects_other_masks():
    params = frames("cpu")
    assert params.max_seqlen_q == params.max_seqlen_kv == 204
    assert type(params.max_seqlen_q) is int
    x = torch.zeros(452, 16, 72, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="unmasked"):
        _per_frame_attention(None, x, x, x, None, attn_mask_type=SimpleNamespace(name="causal"),
                             packed_seq_params=params, attention_bias=None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs BF16 CUDA")
def test_fa2_matches_independent_fp32_frames_and_gradients():
    from flash_attn import flash_attn_varlen_func
    from megatron.core.transformer.enums import AttnMaskType

    torch.manual_seed(81)
    # Native projections can return a strided V. Repeated lengths are distinct frames.
    qkv = torch.randn(452, 16, 3, 72, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    params = frames(qkv.device)
    out = _per_frame_attention(flash_attn_varlen_func, *qkv.unbind(2), None,
                               attn_mask_type=AttnMaskType.no_mask, attention_bias=None,
                               packed_seq_params=params)
    reference = qkv.detach().float().requires_grad_()
    answers = []
    for frame in reference.split([44, 204, 204]):
        q, k, v = (x.transpose(0, 1) for x in frame.unbind(2))
        scores = (q @ k.transpose(-1, -2)) * (72 ** -0.5)
        answers.append((scores.softmax(dim=-1) @ v).transpose(0, 1))
    ref = torch.cat(answers)
    dy = torch.randn_like(out)
    out.backward(dy)
    ref.backward(dy.float())
    for actual, expected in [(out, ref), *zip(qkv.grad.unbind(2), reference.grad.unbind(2))]:
        assert (actual.float() - expected).norm() / expected.norm() < 0.012
    out = _per_frame_attention(flash_attn_varlen_func, *qkv.unbind(2), None,
                               attn_mask_type=AttnMaskType.no_mask, attention_bias=None,
                               packed_seq_params=params)
    first, = torch.autograd.grad(out[:44].sum(), qkv)
    assert first[:44].abs().sum() > 0 and torch.count_nonzero(first[44:]) == 0
