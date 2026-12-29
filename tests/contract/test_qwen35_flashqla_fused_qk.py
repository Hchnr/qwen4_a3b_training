"""Exact packed GDN gradient routing and a single-H100 reference gate."""

from contextlib import nullcontext
from dataclasses import replace
from itertools import accumulate
import json
import os
from pathlib import Path
import random
from statistics import median
import sys
from types import SimpleNamespace

import pytest
import torch

from qwen_sft.config import load_run_settings
from qwen_sft.megatron import gdn_flashqla_qk as fused
from qwen_sft.megatron.gdn_gva import _prepare_grouped_inputs


_RUNS = Path(__file__).resolve().parents[2] / "configs/run"
_RECIPE = "qwen35_bf16_16128_g32_core24_attn8_vgroup3_strided_gate_dynamo16_decoder_slab"
_TOKENS = 16128


def test_fused_qk_recipe_is_single_variable():
    baseline = load_run_settings(_RUNS / f"{_RECIPE}_validate24.toml")
    candidate = load_run_settings(_RUNS / f"{_RECIPE}_fused_qk_backward_validate24.toml")
    assert candidate == replace(baseline, train=replace(baseline.train, fused_flashqla_qk_backward=True))
    assert "fused_flashqla_qk_backward" not in baseline.snapshot_dict()["train"]
    assert candidate.snapshot_dict()["train"]["fused_flashqla_qk_backward"] is True
    for changes in ({"strided_gdn_gate": False}, {"gdn_core_recompute_positions": ()},
                    {"fused_flashqla_qk_backward": 1}):
        with pytest.raises(ValueError, match="Fused FlashQLA QK backward requires"):
            replace(candidate, train=replace(candidate.train, **changes)).validate()
    with pytest.raises(ValueError, match="strided gate requires"):
        replace(candidate, train=replace(candidate.train, fused_gdn_layout=True)).validate()


def test_compact_input_preparation_compiles_for_both_modes():
    tokens = 5
    projected = torch.randn(1, tokens, 8192, dtype=torch.bfloat16)
    gate = torch.empty(1, tokens, 32, 128, dtype=torch.bfloat16)
    decay = torch.empty(1, tokens, 32, dtype=torch.float32)
    beta = torch.empty_like(decay)
    mixer = SimpleNamespace(
        qk_dim_local_tp=2048, v_dim_local_tp=4096, num_key_heads=16,
        num_value_heads=32, key_head_dim=128, value_head_dim=128,
        _compute_gates=lambda *args: (decay, {"beta": beta}),
    )
    prep = torch.compile(_prepare_grouped_inputs, backend="eager", fullgraph=True)
    norm = lambda qk: qk * 2
    base = prep(mixer, norm, projected, gate, None, None, 1, tokens, strided_gate=True)
    packed = prep(mixer, norm, projected, gate, None, None, 1, tokens, strided_gate=True,
                  packed_qk_backward=True)
    assert packed["k"] is None
    assert packed["q"].is_contiguous() and packed["q"].shape == (1, tokens, 32, 128)
    assert torch.equal(torch.cat((base["q"], base["k"]), dim=2), packed["q"] * 2)
    for key in ("v", "g", "gate", "beta"):
        assert torch.equal(base[key], packed[key]) if key == "v" else base[key] is packed[key]


def test_native_state_offsets_and_five_gradient_routes(monkeypatch):
    raw = torch.randn(1, 5, 32, 128, dtype=torch.bfloat16, requires_grad=True)
    value = torch.randn_like(raw, requires_grad=True)
    decay = torch.ones(1, 5, 32, requires_grad=True)
    beta = torch.full_like(decay, .5, requires_grad=True)
    cu = torch.tensor([0, 2, 5], dtype=torch.int32)
    h = torch.empty(1, 2, 32, 128, 128, dtype=raw.dtype)
    a = torch.empty(1, 5, 32, 64, dtype=raw.dtype)
    cumulative = decay.detach().clone()
    norm = raw.detach().clone()
    rstd = torch.ones_like(decay, requires_grad=False)
    seen = []

    def norm_fn(inp):
        assert inp is raw
        q, k = (x.contiguous() for x in norm.chunk(2, dim=2))
        return q, k, norm, rstd

    def forward(q, k, v, g, b, **kwargs):
        assert v is value and g is decay and b is beta
        assert q.shape == k.shape == (1, 5, 16, 128)
        assert kwargs["cu_seqlens"] is cu and not kwargs["auto_cp"] and not kwargs["output_h"]
        seen.append("forward")
        return cumulative, a, v.detach().clone(), None, None, None

    def native_h(**kwargs):
        seen.append("prepare_h")
        assert kwargs["g"] is cumulative and kwargs["a"] is a and kwargs["cu_seqlens"] is cu
        assert kwargs["v"] is value and kwargs["output_h"] and not kwargs["output_final_state"]
        return h, None, None

    def native_backward(**kwargs):
        seen.append("backward")
        assert kwargs["h"] is h and kwargs["a"] is a and kwargs["cu_seqlens"] is cu
        assert kwargs["do"].is_contiguous() and kwargs["dht"] is None and not kwargs["output_dh0"]
        return torch.full_like(norm, 2), torch.full_like(norm, 3), torch.full_like(value, 4),             torch.full_like(decay, 5), torch.full_like(beta, 6), None

    def fused_epilogue(dq, dk, normalized, rs):
        seen.append("epilogue")
        assert normalized is norm and rs is rstd
        assert (dq == 2).all() and (dk == 3).all()
        return torch.cat((dq[:, :, ::2], dk[:, :, ::2]), dim=2)

    def reverse_cumsum(g, **kwargs):
        assert kwargs == {"chunk_size": 64, "reverse": True, "cu_seqlens": cu, "zero_last_chunk": True}
        return g * 2

    kernels = SimpleNamespace(
        chunk_gated_delta_rule_fwd=forward, fused_gdr_h=native_h,
        fused_gdr_bwd=native_backward, chunk_local_cumsum=reverse_cumsum,
    )
    monkeypatch.setitem(sys.modules, "flash_qla.ops.gated_delta_rule", SimpleNamespace(chunk=kernels))
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(fused, "_normalize_qk", norm_fn)
    monkeypatch.setattr(fused, "_reduce_and_normalize", fused_epilogue)
    output = fused._PackedFlashQLAGroupedQK.apply(raw, value, decay, beta, cu, True)
    upstream = torch.ones_like(norm.transpose(1, 2).contiguous()).transpose(1, 2)
    dqk, dv, dg, db = torch.autograd.grad(output, (raw, value, decay, beta), upstream)
    dq, dk = dqk.chunk(2, dim=2)
    for actual, expected in zip((dq, dk, dv, dg, db), (2, 3, 4, 10, 6), strict=True):
        assert (actual == expected).all()
    assert seen == ["forward", "prepare_h", "backward", "epilogue"]


def _load_layout(path, rank, micro):
    with Path(path).open() as stream:
        for line in stream:
            row = json.loads(line)
            if (row["iteration"], row["rank"], row["execution_microbatch"], row["execution_rank"]) != (5, rank, micro, rank):
                continue
            lengths = tuple(row["segment_lengths"])
            assert sum(lengths) == row["physical_sequence_length"] == _TOKENS
            assert min(lengths) > 0 and any(length % 64 for length in lengths)
            assert row["padding_tokens"] > 0 and not row.get("logical_segment_lengths")
            return lengths, row["input_ids_hash"]
    raise AssertionError(f"Missing trace layout for rank {rank}, microbatch {micro}")


def _reference_gdn(raw, v, g, beta, cu):
    from fla.modules.norm.l2norm import l2norm
    from flash_qla import chunk_gated_delta_rule

    q, k = l2norm(raw).chunk(2, dim=2)
    return chunk_gated_delta_rule(
        q.contiguous(), k.contiguous(), v, g, beta, cu_seqlens=cu, auto_cp=False, is_train=True,
    )[0]


def _candidate_gdn(raw, v, g, beta, cu):
    return fused.packed_flashqla_grouped_qk(raw, v, g, beta, cu, True)


def _bitwise(actual, expected, name):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, name
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all(), name
    actual_bytes = actual.contiguous().flatten().view(torch.uint8)
    expected_bytes = expected.contiguous().flatten().view(torch.uint8)
    if not torch.equal(actual_bytes, expected_bytes):
        error = actual.float() - expected.float()
        relative = error.norm() / expected.float().norm().clamp_min(1e-20)
        raise AssertionError(f"{name} differs: abs_max={error.abs().max().item()} rel_l2={relative.item()}")


def _inputs(tokens, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    raw, v = torch.randn((2, 1, tokens, 32, 128), device="cuda", generator=gen,
                         dtype=torch.bfloat16).unbind()
    g, beta = torch.randn((2, 1, tokens, 32), device="cuda", generator=gen).unbind()
    g, beta = -torch.nn.functional.softplus(g) * .08, beta.sigmoid()
    return tuple(t.requires_grad_() for t in (raw, v, g, beta)), gen


def _run(fn, inputs, cu, grad):
    output = fn(*inputs, cu)
    backward = torch.autograd.grad(output, inputs, grad)
    return (output, *backward[0].chunk(2, dim=2), *backward[1:])


def _independent_float32_recurrence(raw, v, g, beta, lengths):
    # Direct differentiable delta-rule recurrence without any FlashQLA
    # kernels, blocks, low-precision states or normalization primitives.
    rstd = torch.rsqrt(raw.square().sum(dim=-1, keepdim=True) + 1e-6)
    q, k = ((raw * rstd).repeat_interleave(2, dim=2).chunk(2, dim=2))
    samples = []
    start = 0
    for length in lengths:
        state = raw.new_zeros((32, 128, 128))
        for i in range(start, start + length):
            qt, kt, vt = q[0, i], k[0, i], v[0, i]
            state = state * g[0, i, :, None, None].exp()
            predicted = torch.bmm(kt[:, None], state).squeeze(1)
            residual = (vt - predicted) * beta[0, i, :, None]
            state = state + kt[:, :, None] * residual[:, None, :]
            read = torch.bmm(qt[:, None], state).squeeze(1) * (128 ** -0.5)
            samples.append(read)
        start += length
    return torch.stack(samples).unsqueeze(0)


def _check_fp32_reference():
    lengths = (65, 79)
    cu = torch.tensor([0, *accumulate(lengths)], dtype=torch.int32, device="cuda")
    inputs, gen = _inputs(sum(lengths), 734)
    upstream = torch.randn(inputs[1].shape, dtype=torch.bfloat16, device="cuda", generator=gen)
    outputs = _run(_candidate_gdn, inputs, cu, upstream)
    fp32 = tuple(p.detach().float().requires_grad_() for p in inputs)
    output = _independent_float32_recurrence(*fp32, lengths)
    gradients = torch.autograd.grad(output, fp32, upstream.float())
    expected = (output, *gradients[0].chunk(2, dim=2), *gradients[1:])
    for name, limit, actual, reference in zip(
        ("output", "q", "k", "v", "g", "beta"), (.01, .02, .02, .02, .02, .02), outputs, expected, strict=True,
    ):
        assert torch.isfinite(actual).all() and torch.isfinite(reference).all()
        relative = ((actual.float() - reference).norm() / reference.norm().clamp_min(1e-20)).item()
        assert relative <= limit, (name, relative, limit)
        print({"fp32_relative_l2": relative, "direction": name, "limit": limit}, flush=True)


def _benchmark(inputs, cu, upstream):
    methods = {"native": _reference_gdn, "fused": _candidate_gdn}
    times = {name: [] for name in methods}
    rng = random.Random(163)
    for _ in range(12):
        for name in rng.sample(tuple(methods), len(methods)):
            before, after = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            before.record()
            _run(methods[name], inputs, cu, upstream)
            after.record()
            after.synchronize()
            times[name].append(before.elapsed_time(after))
    spans = {name: median(items) for name, items in times.items()}
    print({"median_ms": spans, "all_ms": times, "save_ms_per_gdn": spans["native"] - spans["fused"]}, flush=True)
    return spans["native"] - spans["fused"]


@pytest.mark.skipif(os.environ.get("QWEN_FLASHQLA_FUSED_QK_GATE") != "1", reason="explicit single H100 gate")
def test_real_layout_and_independent_fp32_flashqla_gate():
    from qwen_sft.megatron.packing import action58_cpu_offsets, action58_packed_seq_params

    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (9, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    paths = os.environ["QWEN_FLASHQLA_FUSED_QK_TRACES"].split(os.pathsep)
    assert len(paths) == 2
    for index, (path, rank, micro) in enumerate(zip(paths, (0, 6), (0, 3), strict=True)):
        lengths, digest = _load_layout(path, rank, micro)
        token_ids = torch.empty((1, _TOKENS), dtype=torch.long, device="cuda")
        pack = action58_packed_seq_params(token_ids, lengths, retain_host_offsets=True)
        cu = pack.cu_seqlens_q
        assert pack.cu_seqlens_kv is cu and action58_cpu_offsets(cu).cpu.tolist() == [0, *accumulate(lengths)]
        inputs, gen = _inputs(_TOKENS, 421 + index)
        start, stop = tuple(accumulate(lengths))[2:4]
        sparse = torch.zeros_like(inputs[1])
        sparse[:, start:stop].normal_(generator=gen)
        dense = torch.randn(inputs[1].shape, dtype=torch.bfloat16, device="cuda", generator=gen)
        for upstream in (sparse, dense):
            native = _run(_reference_gdn, inputs, cu, upstream)
            observed = _run(_candidate_gdn, inputs, cu, upstream)
            for name, actual, reference in zip(("output", "q", "k", "v", "g", "beta"), observed, native, strict=True):
                _bitwise(actual, reference, f"pack {index} {name}")
                if upstream is sparse and name != "output":
                    assert actual[:, :start].count_nonzero() == actual[:, stop:].count_nonzero() == 0
            del native, observed
        print({"input_ids_sha256": digest, "segments": lengths,
               "stride_qk": inputs[0].stride(), "stride_v": inputs[1].stride()}, flush=True)
        _benchmark(inputs, cu, dense)
        del inputs, sparse, dense
    _check_fp32_reference()


@pytest.mark.skipif(os.environ.get("QWEN_FLASHQLA_FUSED_QK_FSDP_GATE") != "1",
                    reason="explicit two-H100 native FSDP2 gate")
def test_two_rank_native_gdn_checkpoints_and_fp32_adam(tmp_path):
    from functools import partial

    from megatron.core.jit import jit_fuser
    from megatron.core.ssm.gated_delta_net.common import l2norm
    from megatron.core.transformer.spec_utils import build_module
    from torch import distributed as dist, nn
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from transformer_engine.pytorch.optimizers import FusedAdam

    from qwen_sft.megatron.ffn_norm_replay import configure_projection_norm_replay, ffn_norm_replay
    from qwen_sft.megatron.gdn_conv import packed_gdn_cuda_convolution
    from qwen_sft.megatron.gdn_core_recompute import _forward
    from qwen_sft.megatron.gdn_flashqla import FlashQLAGatedDeltaNetAttention
    from qwen_sft.megatron.gdn_gva import _prepare_grouped_inputs
    from qwen_sft.megatron.packed_gdn import _resolve_packed_offsets
    from qwen_sft.megatron.packing import action58_packed_seq_params
    from test_qwen35_gdn_core_recompute import build_spec

    assert int(os.environ["WORLD_SIZE"]) == torch.cuda.device_count() == 2
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    assert torch.cuda.get_device_capability(rank) == (9, 0)
    device = torch.device("cuda", rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("nccl", device_id=device)
    try:
        groups = [dist.new_group([peer]) for peer in range(2)]
        mesh = init_device_mesh("cuda", (2,))
        provider, cfg, pg = build_spec(
            tmp_path, "cuda", recipe=_RUNS / f"{_RECIPE}_validate24.toml", model_group=groups[rank],
        )

        class TwoGDNLayers(nn.Module):
            def __init__(self):
                super().__init__()
                self.mixers = nn.ModuleList()

            def forward(self, x, pack):
                for mixer in self.mixers:
                    output, bias = mixer(x, attention_mask=None, packed_seq_params=pack)
                    assert bias is None
                    x = x + output
                return x

        def prepare(candidate):
            torch.manual_seed(3092)
            model = TwoGDNLayers()
            for position in (0, 2):
                layer = build_module(provider.hybrid_stack_spec().submodules.gdn_layer, config=cfg,
                                     layer_number=position + 1, pg_collection=pg)
                mixer = layer.self_attention
                mixer.core_attention = mixer.gated_delta_rule = FlashQLAGatedDeltaNetAttention(
                    fused_qk_backward=candidate,
                )
                mixer._prepare_input_for_gated_delta_rule = partial(
                    jit_fuser(_prepare_grouped_inputs), mixer, l2norm, strided_gate=True,
                    packed_qk_backward=candidate,
                )
                mixer._resolve_cu_seqlens = partial(_resolve_packed_offsets, mixer._resolve_cu_seqlens)
                mixer.forward = partial(_forward, mixer)
                configure_projection_norm_replay(mixer.in_proj)
                with torch.no_grad():
                    for name, parameter in mixer.named_parameters():
                        if "norm" in name and parameter.ndim == 1:
                            parameter.fill_(1)
                        else:
                            parameter.normal_(0, .02)
                model.mixers.append(fully_shard(mixer, mesh=mesh))
            fully_shard(model, mesh=mesh)
            params = dict(model.named_parameters())
            assert all(p.placements[0].is_shard(0) and p.to_local().numel() < p.numel() for p in params.values())
            masters = {name: nn.Parameter(param.to_local().detach().float().clone()) for name, param in params.items()}
            optimizer = FusedAdam(masters.values(), lr=1e-4)
            return model, params, masters, optimizer

        reference = prepare(False)
        candidate = prepare(True)
        assert reference[1].keys() == candidate[1].keys()
        for name, tensor in candidate[1].items():
            _bitwise(tensor.to_local(), reference[1][name].to_local(), f"initial {name}")
        lengths = ((26, 72, 30), (70, 69, 53), (21, 101, 6), (35, 92, 65))
        with packed_gdn_cuda_convolution(), ffn_norm_replay():
            for step in range(3):
                for model, _, _, optimizer in (reference, candidate):
                    model.zero_grad(set_to_none=True)
                    optimizer.zero_grad(set_to_none=True)
                for micro, documents in enumerate(lengths):
                    gen = torch.Generator(device=device).manual_seed(3000 + 100 * rank + 10 * step + micro)
                    tokens = sum(documents)
                    seed = torch.randn((tokens, 1, 4096), device=device, dtype=torch.bfloat16, generator=gen)
                    pack = action58_packed_seq_params(
                        torch.empty((1, tokens), dtype=torch.long, device=device), documents,
                        retain_host_offsets=True,
                    )
                    begin, end = tuple(accumulate(documents))[:2]
                    upstream = torch.zeros_like(seed)
                    upstream[begin:end].normal_(generator=gen)
                    traces = []
                    for model, _, _, _ in (reference, candidate):
                        x = seed.detach().clone().requires_grad_(True)
                        out = model(x, pack)
                        (out.float().mul(upstream.float()).sum() / (4 * out.numel())).backward()
                        assert x.grad[:begin].count_nonzero() == x.grad[end:].count_nonzero() == 0
                        traces.append((out.detach(), x.grad.detach()))
                    for name, got, expected in zip(("output", "input_gradient"), traces[1], traces[0], strict=True):
                        _bitwise(got, expected, f"{step=} {micro=} {name}")
                    for key, parameter in candidate[1].items():
                        _bitwise(parameter.grad.to_local(), reference[1][key].grad.to_local(),
                                 f"{step=} {micro=} grad {key}")
                for model, parameters, masters, optimizer in (reference, candidate):
                    for key, param in parameters.items():
                        masters[key].grad = param.grad.to_local().detach().float().clone()
                    optimizer.step()
                    with torch.no_grad():
                        for key, param in parameters.items():
                            param.to_local().copy_(masters[key].to(torch.bfloat16))
                for name, master in candidate[2].items():
                    _bitwise(master, reference[2][name], f"{step=} master {name}")
                    _bitwise(candidate[1][name].to_local(), reference[1][name].to_local(), f"{step=} weight {name}")
                    for key in ("exp_avg", "exp_avg_sq"):
                        got = candidate[3].state[master][key]
                        expected = reference[3].state[reference[2][name]][key]
                        assert got.is_cuda and got.dtype == torch.float32
                        _bitwise(got, expected, f"{step=} {key} {name}")
                print({"rank": rank, "update": step + 1, "status": "PASS", "gradient_accumulation": 4,
                       "packed_lengths": lengths}, flush=True)
    finally:
        dist.destroy_process_group()
