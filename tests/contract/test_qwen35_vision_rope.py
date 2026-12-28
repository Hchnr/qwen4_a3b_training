import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from qwen_sft.config import load_run_settings


def test_rope_recipe_is_single_change_from_bf16_gva():
    runs = Path(__file__).resolve().parents[2] / "configs/run"
    gva = load_run_settings(runs / "qwen35_8gpu_fsdp2_c_b32k_gb16_fuse_gva.toml")
    rope = load_run_settings(runs / "qwen35_8gpu_fsdp2_c_b32k_gb16_fuse_gva_vrope.toml")
    assert replace(rope.train, fused_vision_absolute_rope=False) == gva.train
    assert rope.fingerprint != gva.fingerprint


def test_dispatch_is_scoped_and_falls_back_for_language_or_differentiable_angles():
    attn = pytest.importorskip("megatron.bridge.models.qwen.qwen3.modeling.attention")
    from qwen_sft.megatron.vision_rope import fused_vision_absolute_rope

    cfg = SimpleNamespace(rotary_interleaved=False, apply_rotary_pos_emb_in_fp32=True, apply_rope_fusion=False)
    native = attn.apply_rotary_pos_emb_absolute
    q = torch.randn(5, 16, 72, dtype=torch.bfloat16, requires_grad=True)
    f = torch.randn(5, 1, 1, 72, requires_grad=True)
    cu = torch.tensor([0,2,5],dtype=torch.int32)
    with fused_vision_absolute_rope():
        torch.testing.assert_close(attn.apply_rotary_pos_emb_absolute(q, f, cfg, cu), native(q, f, cfg, cu))
        cfg._qwen35_fused_vision_absolute_rope = True
        y = attn.apply_rotary_pos_emb_absolute(q, f, cfg, cu)
        assert torch.autograd.grad(y.float().sum(), f)[0].isfinite().all()
    assert attn.apply_rotary_pos_emb_absolute is native


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("interleaved", [False, True])
def test_actual_kernel_matches_packed_native_q_and_k(device, interleaved):
    if device == "cpu" and os.getenv("TRITON_INTERPRET") != "1":
        pytest.skip("set TRITON_INTERPRET=1 for the actual Triton kernel on CPU")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA kernel contract requires an idle GPU")
    attn = pytest.importorskip("megatron.bridge.models.qwen.qwen3.modeling.attention")
    from qwen_sft.megatron.vision_rope import _Angles, _VisionRotation, _dispatch

    torch.manual_seed(39)
    cfg = SimpleNamespace(rotary_interleaved=interleaved, apply_rotary_pos_emb_in_fp32=True,
                          apply_rope_fusion=False, _qwen35_fused_vision_absolute_rope=True)
    # Nonuniform phases across packed segments and unequal phases in the two paired lanes.
    # Force noncontiguous frequency storage and noncontiguous, disjoint views of a shared projection.
    t = 135
    angles = _Angles()
    freqs = torch.randn(t, 1, 1, 144, device=device)[...,::2]
    cu = torch.tensor([0, 1, 68, t], device=device, dtype=torch.int32)
    qkv = torch.randn(t, 16, 3, 72, dtype=torch.bfloat16, device=device, requires_grad=True)
    q, k = qkv[:, :, 0], qkv[:, :, 1]
    defs = attn.apply_rotary_pos_emb_absolute
    expected = [defs(tensor, freqs, cfg, cu) for tensor in (q,k)]
    if device == "cpu":
        # Triton 3.6's CPU interpreter truncates implicit FP32 -> BF16 stores.
        # Execute the kernel's FP32 arithmetic on the true BF16 input values,
        # then delegate BF16 round-to-nearest-even to torch. CUDA below tests
        # the same kernel's actual BF16 loads, stores and adjoint.
        out = [_VisionRotation.apply(tensor.float(), freqs, interleaved, angles).to(torch.bfloat16)
               for tensor in (q,k)]
    else:
        out = [_dispatch(defs, angles, tensor, freqs, cfg, cu) for tensor in (q,k)]
        assert all("VisionRotationBackward" in type(x.grad_fn).__name__ for x in out)
    assert angles.get(freqs)[0] is angles.get(freqs)[0]
    upstream = [torch.randn(t, 16, 144, dtype=qkv.dtype, device=device)[..., ::2] for _ in out]
    g = torch.autograd.grad(out, qkv, upstream)[0]
    reference_g = torch.autograd.grad(expected, qkv, upstream)[0]
    for actual, reference in zip([*out,g], [*expected,reference_g], strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    prior = angles.get(freqs)
    freqs.add_(0.1)
    current = angles.get(freqs)
    assert prior[0] is not current[0]
    torch.testing.assert_close(current[0], freqs.cos(), rtol=0, atol=0)


def test_only_the_27_native_vision_attentions_are_marked():
    attn = pytest.importorskip("megatron.bridge.models.qwen.qwen3.modeling.attention")
    from qwen_sft.megatron.vision_rope import mark_vision_absolute_rope

    vision_cfg = SimpleNamespace(num_attention_heads=16, kv_channels=72,
                                 apply_rotary_pos_emb_in_fp32=True, apply_rope_fusion=False)
    language = torch.nn.Module()
    language.config = SimpleNamespace()
    layers = []
    for _ in range(27):
        m = attn.Qwen3VLSelfAttention.__new__(attn.Qwen3VLSelfAttention)
        torch.nn.Module.__init__(m)
        m.config = vision_cfg
        layers.append(SimpleNamespace(self_attention=m))
    model = SimpleNamespace(language_model=language, vision_model=SimpleNamespace(decoder=SimpleNamespace(layers=layers)))
    mark_vision_absolute_rope([model])
    assert vision_cfg._qwen35_fused_vision_absolute_rope
    assert not hasattr(language.config, "_qwen35_fused_vision_absolute_rope")
    language.config = vision_cfg
    with pytest.raises(ValueError, match="separate"):
        mark_vision_absolute_rope([model])
