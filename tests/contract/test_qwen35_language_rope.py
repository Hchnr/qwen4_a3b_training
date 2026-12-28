import json
import os
import statistics
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from qwen_sft.config import load_run_settings
from qwen_sft.megatron.language_rope import _Angles, _dispatch


def test_language_partial_rope_recipe_changes_one_setting():
    runs = Path(__file__).resolve().parents[2] / "configs/run"
    cfg = load_run_settings(runs / "qwen35_bf16_16128_g32_balance_fixed_masked_norm_core24_te_gdn_pack_balance_language_rope.toml")
    base = load_run_settings(runs / "qwen35_bf16_16128_g32_balance_fixed_masked_norm_core24_te_gdn_pack_balance.toml")
    assert cfg == replace(base, train=replace(base.train, fused_language_absolute_rope=True))
    with pytest.raises(ValueError):
        replace(cfg, data=replace(cfg.data, precompute_mrope=False)).validate()


def test_flashqla_compact_language_rope_recipe_changes_one_setting():
    runs = Path(__file__).resolve().parents[2] / "configs/run"
    cfg = load_run_settings(
        runs / "qwen35_bf16_16128_g32_flashqla_core21_compact_language_rope_validate24.toml"
    )
    base = load_run_settings(runs / "qwen35_bf16_16128_g32_flashqla_core21_compact_validate24.toml")
    assert cfg == replace(base, train=replace(base.train, fused_language_absolute_rope=True))


def test_marks_only_native_language_attention_and_falls_back_for_other_inputs():
    attn = pytest.importorskip("megatron.bridge.models.qwen.qwen3.modeling.attention")
    from qwen_sft.megatron.language_rope import mark_language_absolute_rope

    lang = SimpleNamespace(num_attention_heads=16, num_query_groups=4, kv_channels=256, mrope_section=[11, 11, 10],
                           context_parallel_size=1, apply_rotary_pos_emb_in_fp32=False, apply_rope_fusion=False,
                           rotary_interleaved=False)
    vis = SimpleNamespace()

    def layer(cfg):
        m = object.__new__(attn.Qwen3VLSelfAttention)
        torch.nn.Module.__init__(m)
        m.config = cfg
        return m

    model = SimpleNamespace(language_model=torch.nn.ModuleList([layer(lang) for _ in range(8)]), vision_model=layer(vis))
    assert mark_language_absolute_rope([model]) == [model]
    assert lang._qwen35_language_absolute_rope and not hasattr(vis, "_qwen35_language_absolute_rope")
    model.vision_model.config = lang
    with pytest.raises(ValueError, match="separate"):
        mark_language_absolute_rope([model])
    x, freqs = torch.empty(7, 16, 256, dtype=torch.bfloat16), torch.empty(7, 1, 1, 64, requires_grad=True)
    assert _dispatch(lambda x, *args, **kwargs: x, _Angles(), x, freqs, lang, None) is x


def _inputs(tokens, device):
    # Three THD documents and their M-RoPE height/width positions, including a
    # jump backward at each document boundary and distinct spatial frequencies.
    from megatron.bridge.models.qwen.qwen3.modeling.rope import Qwen3VLMultimodalRotaryEmbedding

    offsets = [0, tokens // 5, 3 * tokens // 5, tokens]
    seq = torch.cat([torch.arange(b - a, device=device) for a, b in zip(offsets, offsets[1:])])
    positions = torch.stack((seq, seq // 17, seq % 29)).unsqueeze(1)
    group = SimpleNamespace(size=lambda: 1)
    embed = Qwen3VLMultimodalRotaryEmbedding(256, rotary_percent=0.25, rotary_base=10_000_000, cp_group=group)
    freqs = embed(positions, mrope_section=[11, 11, 10], cp_group=group).contiguous()
    return freqs, torch.tensor(offsets, dtype=torch.int32, device=device)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_partial_rope_native_bridge_bitwise_and_timing():
    from megatron.bridge.models.qwen.qwen3.modeling.rope import apply_rotary_pos_emb_absolute
    from qwen_sft.megatron.language_rope import _run

    torch.manual_seed(977)
    bench = os.environ.get("QWEN35_BENCH_LANGUAGE_ROPE") == "1"
    tokens = 16128 if bench else 383
    freqs, offsets = _inputs(tokens, "cuda")
    cfg = SimpleNamespace(_qwen35_language_absolute_rope=True, apply_rotary_pos_emb_in_fp32=False,
                          apply_rope_fusion=False, rotary_interleaved=False)
    native = partial(apply_rotary_pos_emb_absolute, freqs=freqs, config=cfg, cu_seqlens=offsets)
    angles = _Angles()
    fast = partial(_dispatch, apply_rotary_pos_emb_absolute, angles, freqs=freqs, config=cfg, cu_seqlens=offsets)
    for heads in (16, 4):
        # Noncontiguous token stride and BF16 input, as supported by the fused path.
        x = torch.randn(tokens, heads + 1, 256, dtype=torch.bfloat16, device="cuda")[:, :heads].requires_grad_()
        dy = torch.randn_like(x)
        original, candidate = native(x), fast(x)
        base_grad, = torch.autograd.grad(original, x, dy)
        new_grad, = torch.autograd.grad(candidate, x, dy)
        for a, b in ((original, candidate), (base_grad, new_grad), (original[..., 64:], x[..., 64:]),
                     (new_grad[..., 64:], dy[..., 64:])):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        # Asymmetric paired frequencies detect using a lane's own sine in dX.
        unequal = freqs.clone()
        unequal[..., :32] += 0.19
        y = apply_rotary_pos_emb_absolute(x, unequal, cfg, offsets)
        z = _run(x, unequal, angles)
        torch.testing.assert_close(y, z, rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(y, x, dy)[0], torch.autograd.grad(z, x, dy)[0], rtol=0, atol=0)
        if bench:
            compiled = torch.compile(native, dynamic=False, options={"triton.cudagraphs": False, "emulate_precision_casts": True})
            samples = {}
            for label, fn, backward in (("original_compiled_fwd", compiled, False), ("candidate_fwd", fast, False),
                                        ("original_eager_replay_bwd", native, True), ("candidate_replay_bwd", fast, True)):
                pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(25)]
                for start, stop in pairs:
                    start.record()
                    stop.record()
                torch.cuda.synchronize()
                for start, stop in pairs:
                    with torch.set_grad_enabled(backward):
                        start.record()
                        out = fn(x)
                        if backward:
                            torch.autograd.grad(out, x, dy)
                        stop.record()
                torch.cuda.synchronize()
                samples[label] = [start.elapsed_time(stop) for start, stop in pairs][5:]
            print(json.dumps({"heads": heads, "device_ms": samples,
                              "median_ms": {k: statistics.median(v) for k, v in samples.items()}}), flush=True)
    assert angles.calls >= 2
