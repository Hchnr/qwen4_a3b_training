import inspect
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from qwen_sft.config import load_run_settings
from qwen_sft.megatron.gdn_gva import enable_fla_grouped_value_heads


def test_grouped_and_fused_input_are_distinct_recipes():
    runs = Path(__file__).resolve().parents[2] / "configs/run"
    baseline = load_run_settings(runs / "qwen35_8gpu_fsdp2_c_b32k_gb16_fuse.toml")
    gva = load_run_settings(runs / "qwen35_8gpu_fsdp2_c_b32k_gb16_fuse_gva.toml")
    fused = load_run_settings(runs / "qwen35_8gpu_fsdp2_c_b32k_gb16_fuse_gdninput.toml")
    assert replace(gva.train, fla_grouped_value_heads=False) == baseline.train
    assert replace(fused.train, fused_gdn_input=False) == baseline.train
    assert len({baseline.fingerprint, gva.fingerprint, fused.fingerprint}) == 3
    engine = load_run_settings(runs / "qwen35_bf16_16128_g32_balance_grid_te_gdn.toml")
    engine_fused = load_run_settings(runs / "qwen35_bf16_16128_g32_balance_grid_te_gdn_fused_input.toml")
    assert engine_fused == replace(engine, train=replace(engine.train, fused_gdn_input=True))
    with pytest.raises(ValueError, match="Grouped FLA"):
        replace(engine, train=replace(engine.train, fla_grouped_value_heads=True)).validate()
    with pytest.raises(ValueError, match="Choose grouped FLA"):
        replace(gva, train=replace(gva.train, fused_gdn_input=True)).validate()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="packed FLA forward/backward requires a CUDA device",
))])
def test_grouped_gdn_inputs_and_gradients(monkeypatch, device):
    gdn = pytest.importorskip("megatron.core.ssm.gated_delta_net")
    from megatron.core import jit
    from megatron.core.ssm.gated_delta_net import common

    cls = gdn.GatedDeltaNet
    monkeypatch.setattr(jit, "jit_fuser", lambda fn: fn)
    monkeypatch.setattr(cls, "_compute_gates", inspect.unwrap(cls._compute_gates))
    monkeypatch.setattr(cls, "_prepare_input_for_gated_delta_rule", inspect.unwrap(cls._prepare_input_for_gated_delta_rule))
    if device == "cpu":
        # FLA's l2norm only runs on a GPU. Use one identical CPU normalizer for both paths.
        monkeypatch.setattr(common, "l2norm", lambda x: torch.nn.functional.normalize(x.float(), dim=-1).to(x))

    modules = torch.nn.ModuleList()
    for _ in range(24):
        m = cls.__new__(cls)
        torch.nn.Module.__init__(m)
        m.tp_size = m.cp_size = 1
        m.num_key_heads, m.num_value_heads = 16, 32
        m.key_head_dim = m.value_head_dim = 128
        m.qk_dim_local_tp, m.v_dim_local_tp = 16 * 128, 32 * 128
        m.config = SimpleNamespace(deterministic_mode=False)
        m.use_qk_l2norm = True
        m.gdn_pre_gated_delta_rule_fusion = False
        m.gdn_backend = "fla"
        modules.append(m)

    torch.manual_seed(29)
    steps, heads, dim = 133, 32, 128
    inputs = [
        torch.randn(*shape, device=device, dtype=dtype).requires_grad_()
        for shape, dtype in (
            ((1, steps, 2 * heads * dim), torch.bfloat16), ((1, steps, heads, dim), torch.bfloat16),
            ((heads,), torch.float32), ((heads,), torch.float32),
            ((1, steps, heads), torch.bfloat16), ((1, steps, heads), torch.bfloat16),
        )
    ]
    qkv, gate, decay, bias, beta, alpha = inputs
    args = (qkv, gate, decay, bias, 1, steps, beta, alpha)
    native = modules[0]._prepare_input_for_gated_delta_rule(*args)
    enable_fla_grouped_value_heads([SimpleNamespace(language_model=modules)])
    compact = modules[0]._prepare_input_for_gated_delta_rule(*args)
    assert all("_prepare_input_for_gated_delta_rule" in vars(m) for m in modules)
    assert compact["q"].shape[2] == compact["k"].shape[2] == heads // 2
    assert all(t.is_contiguous() for t in compact.values())
    expanded = dict(compact)
    for name in ("q", "k"):
        expanded[name] = compact[name].repeat_interleave(2, dim=2)
    for key in native:
        torch.testing.assert_close(expanded[key], native[key], rtol=0, atol=0)
    if device == "cpu":
        # All six projections, including both gate parameters, receive nonuniform upstream gradients.
        upstream = {k: torch.randn_like(t) for k, t in native.items()}

        def objective(prepared):
            return sum((prepared[k].float() * upstream[k]).sum() for k in upstream)

        before, after = objective(native), objective(expanded)
    else:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        cu = torch.tensor([0, 2, 67, steps], dtype=torch.int32, device=device)

        def run(inputs):
            out, _ = chunk_gated_delta_rule(**{k: v for k, v in inputs.items() if k != "gate"}, cu_seqlens=cu)
            return out * inputs["gate"]

        expected, actual = run(native), run(compact)
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.002)
        upstream = torch.randn_like(actual)
        before, after = (expected.float() * upstream).sum(), (actual.float() * upstream).sum()
    native_grad = torch.autograd.grad(before, inputs)
    compact_grad = torch.autograd.grad(after, inputs)
    for actual, expected in zip(compact_grad, native_grad, strict=True):
        if device == "cpu":
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        else:
            # Reducing value-head gradients within FLA changes BF16 accumulation order.
            assert torch.isfinite(actual).all()
            relative = (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-6)
            assert relative < 0.02


def _packed_fusion_inputs():
    from megatron.core.ssm import gated_delta_net as gdn

    torch.manual_seed(61)
    cls = gdn.GatedDeltaNet
    m = cls.__new__(cls)
    torch.nn.Module.__init__(m)
    m.tp_size = m.cp_size = 1
    m.num_key_heads = m.num_k_heads_local_tp = 16
    m.num_value_heads = m.num_v_heads_local_tp = 32
    m.key_head_dim = m.value_head_dim = 128
    m.qk_dim_local_tp, m.v_dim_local_tp = 16 * 128, 32 * 128
    m.config = SimpleNamespace(deterministic_mode=False)
    m.activation, m.conv_bias, m.use_qk_l2norm = "silu", False, True
    conv_dim = 2 * m.qk_dim_local_tp + m.v_dim_local_tp
    m.conv1d = torch.nn.Conv1d(conv_dim, conv_dim, 4, groups=conv_dim, bias=False, device="cuda", dtype=torch.bfloat16)
    m.A_log = torch.nn.Parameter(torch.randn(32, device="cuda"))
    m.dt_bias = torch.nn.Parameter(torch.randn(32, device="cuda"))
    lengths = [2, 65, 66]
    seq_len = sum(lengths)
    cu = torch.tensor([0, 2, 67, seq_len], device="cuda", dtype=torch.int32)
    seq_idx = torch.arange(3, dtype=torch.int32).repeat_interleave(torch.tensor(lengths))[None, :].cuda()
    width = conv_dim + m.v_dim_local_tp + 2 * m.num_value_heads
    proj = torch.randn(seq_len, 1, width, dtype=torch.bfloat16, device="cuda", requires_grad=True)

    return m, proj, cu, seq_idx


@pytest.mark.skipif(not torch.cuda.is_available(), reason="streamed pre-GDN fusion requires a CUDA device")
def test_packed_qwen35_streamed_input_fusion():
    from megatron.core.fusions.fused_pre_gated_delta_rule import causal_conv1d_bwd_function

    if causal_conv1d_bwd_function is None:
        pytest.skip("requires the paired causal-conv1d extension")
    m, proj, cu, seq_idx = _packed_fusion_inputs()
    seq_len = proj.shape[0]
    native = m.pre_gated_delta_rule(proj, 1, seq_len, 1, None, cu_seqlens_q=cu)
    fused = m._fused_streamed_pre_gated_delta_rule(proj, cu_seqlens_q=cu, seq_idx=seq_idx)
    inputs = (proj, m.conv1d.weight, m.A_log, m.dt_bias)
    grads = tuple(torch.randn_like(x) for x in native)
    native_grads = torch.autograd.grad(native, inputs, grad_outputs=grads)
    fused_grads = torch.autograd.grad(fused, inputs, grad_outputs=grads)
    for actual, expected in zip((*fused, *fused_grads), (*native, *native_grads), strict=True):
        assert actual.shape == expected.shape
        relative = (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-6)
        assert relative < 0.02


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires Hopper TE GDN and native causal-conv1d")
def test_hopper_te_with_fused_packed_input_and_segment_gradients():
    from megatron.core.extensions.transformer_engine import TEGatedDeltaNetAttention
    from transformer_engine.pytorch import RMSNorm
    from megatron.core.fusions.fused_pre_gated_delta_rule import causal_conv1d_bwd_function

    assert causal_conv1d_bwd_function is not None, "Hopper fusion contract requires the paired causal-conv1d"
    m, proj, cu, seq_idx = _packed_fusion_inputs()
    engine = TEGatedDeltaNetAttention(32, 128, 128, 1).cuda()
    # The 9B recipe uses fused post-core normalization with Qwen's shifted gamma.
    m.config.gdn_gated_output_norm_fusion = True
    m.out_norm = RMSNorm(128, eps=1e-6, device="cuda", params_dtype=torch.bfloat16, zero_centered_gamma=True)

    def forward(x, *, fused, ids=None):
        if fused:
            q, k, v, z, beta, g = m._fused_streamed_pre_gated_delta_rule(x, cu_seqlens_q=cu, seq_idx=ids)
        else:
            q, k, v, z, beta, g = m.pre_gated_delta_rule(x, 1, x.shape[0], 1, None, cu_seqlens_q=cu)
        assert q.shape == k.shape == v.shape == (1, x.shape[0], 32, 128)
        y, _ = engine(q, k, v, g, beta, use_qk_l2norm_in_kernel=False, cu_seqlens=cu)
        return m._apply_gated_norm(y, z)

    native = forward(proj, fused=False)
    fused = forward(proj, fused=True, ids=seq_idx)
    # Only the middle packed sample contributes to this backward.
    dy = torch.zeros_like(native)
    dy[:, 2:67].normal_()
    inputs = (proj, m.conv1d.weight, m.A_log, m.dt_bias, m.out_norm.weight)
    ref_grads = torch.autograd.grad(native, inputs, dy)
    grads = torch.autograd.grad(fused, inputs, dy)
    for name, got, ref in zip(("output", "projected", "conv", "A_log", "dt_bias", "norm"),
                              (fused, *grads), (native, *ref_grads), strict=True):
        difference = (got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-8)
        assert torch.isfinite(difference) and difference < .02, f"{name} relative L2 {difference}"
    assert torch.count_nonzero(grads[0][:2]) == torch.count_nonzero(grads[0][67:]) == 0

    with torch.no_grad():
        generated_ids = forward(proj, fused=True)
        torch.testing.assert_close(generated_ids, fused, atol=0, rtol=0)
        changed = proj.detach().clone()
        changed[:2].neg_()
        changed[67:].neg_()
        isolated = forward(changed, fused=True, ids=seq_idx)
        torch.testing.assert_close(isolated[:, 2:67], fused[:, 2:67], atol=0, rtol=0)
