"""Packed SM90 FlashQLA replay state and native multi-layer autograd gate."""

from contextlib import nullcontext
from dataclasses import replace
from functools import partial
import gc
from itertools import accumulate
import json
import os
from pathlib import Path
import random
import statistics
import sys
from types import SimpleNamespace
from unittest.mock import patch
import weakref

import pytest
import torch
from torch import distributed as dist

from qwen_sft.config import load_run_settings
from qwen_sft.megatron.gdn_flashqla_replay import replay_flashqla_chunk

_RUNS = Path(__file__).resolve().parents[2] / "configs/run"
_BASENAME = "qwen35_bf16_16128_g32_core24_attn8_vgroup3_strided_gate_dynamo16_decoder_slab"
_BASE = _RUNS / f"{_BASENAME}_validate24.toml"
_CANDIDATE = _RUNS / f"{_BASENAME}_gdn_state_validate24.toml"
_TOKENS = 16_128


def test_recipe_only_changes_flashqla_state_replay():
    original, candidate = map(load_run_settings, (_BASE, _CANDIDATE))
    assert candidate == replace(original, train=replace(original.train, gdn_flashqla_reuse_replayed_state=True))
    assert "gdn_flashqla_reuse_replayed_state" not in original.snapshot_dict()["train"]
    assert candidate.snapshot_dict()["train"]["gdn_flashqla_reuse_replayed_state"] is True
    for changes in ({"strided_gdn_gate": False}, {"gdn_core_recompute_positions": ()},
                    {"gdn_flashqla_reuse_replayed_state": 1}):
        with pytest.raises(ValueError, match="FlashQLA replay state requires"):
            replace(candidate, train=replace(candidate.train, **changes)).validate()


def test_replay_state_lifetime_host_identity_and_backward_contract(monkeypatch):
    weak_states = []
    cu = torch.tensor([0, 1, 3], dtype=torch.int32)
    g = torch.zeros(1, 3, 32, requires_grad=True)
    beta = torch.zeros_like(g, requires_grad=True)
    q = torch.zeros(1, 3, 16, 128, dtype=torch.bfloat16, requires_grad=True)
    k = torch.zeros_like(q, requires_grad=True)
    v = torch.zeros(1, 3, 32, 128, dtype=torch.bfloat16, requires_grad=True)

    def fwd(q_, k_, v_, g_, b_, **options):
        assert (q_, k_, v_, g_, b_) == (q, k, v, g, beta)
        assert options == {"scale": 128 ** -0.5, "cu_seqlens": cu, "output_final_state": False, "output_h": True,
                           "auto_cp": False, "state_v_first": False, "enable_fwd_cp_cache": False, "is_train": True}
        state = torch.empty(1, 2, 32, 128, 128, dtype=q_.dtype)
        weak_states.append(weakref.ref(state))
        return g_.clone(), torch.zeros(1, 3, 32, 64), v_.clone(), state, None, None

    def bwd(**options):
        assert options["h"] is weak_states[-1]() and options["cu_seqlens"] is cu
        assert options["do"].is_contiguous() and options["dht"] is None and not options["output_dh0"]
        assert not options["state_v_first"] and options["scale"] == 128 ** -0.5
        return torch.ones_like(v), torch.ones_like(v), options["do"], torch.ones_like(g), torch.ones_like(beta), None

    def group_reduce(grad, heads):
        assert heads == 16
        return grad.unflatten(2, (16, 2)).sum(3)

    def reverse_scan(dg, **options):
        assert options == {"chunk_size": 64, "reverse": True, "cu_seqlens": cu, "zero_last_chunk": True}
        return dg * 3

    kernels = SimpleNamespace(chunk_gated_delta_rule_fwd=fwd, fused_gdr_bwd=bwd,
                              group_reduce_vector=group_reduce, chunk_local_cumsum=reverse_scan)
    monkeypatch.setitem(sys.modules, "flash_qla.ops.gated_delta_rule", SimpleNamespace(chunk=kernels))
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    cu._flash_qla_prepared_varlen = SimpleNamespace(
        cp_context=SimpleNamespace(is_inter=False, is_intra=False, cu_seqlens=cu))
    with pytest.raises(ValueError, match="contiguous packed offsets"):
        replay_flashqla_chunk(q, k, v, g, beta, torch.arange(6, dtype=torch.int32)[::2])
    cu._flash_qla_prepared_varlen.cp_context.is_intra = True
    with pytest.raises(ValueError, match="context-parallel-free"):
        replay_flashqla_chunk(q, k, v, g, beta, cu)
    cu._flash_qla_prepared_varlen.cp_context.is_intra = False

    # The outputs stay live across three passes; the temporary state must die
    # after each backward even though the user still holds the outputs.
    outputs = []
    for _ in range(3):
        result = replay_flashqla_chunk(q, k, v, g, beta, cu)
        outputs.append(result)
        assert weak_states[-1]() is not None
        grad = torch.ones(1, 32, 3, 128, dtype=q.dtype).transpose(1, 2)
        all_grads = torch.autograd.grad(result, (q, k, v, g, beta), grad)
        for actual, expected in zip(all_grads, (2, 2, 1, 3, 1), strict=True):
            assert (actual == expected).all()
        assert weak_states[-1]() is None


def _verified_trace_pack(path, owner, slot):
    with Path(path).open() as lines:
        for line in lines:
            row = json.loads(line)
            if (row["iteration"], row["rank"], row["execution_microbatch"], row["execution_rank"]) != (5, owner, slot, owner):
                continue
            lengths = tuple(row["segment_lengths"])
            assert row["physical_sequence_length"] == sum(lengths) == _TOKENS
            assert min(lengths) > 0 and len(lengths) > 2 and any(n % 64 for n in lengths)
            assert row["padding_tokens"] > 0 and not row.get("logical_segment_lengths")
            assert all(len(row[key]) == 64 for key in ("input_ids_hash", "labels_hash", "mask_hash"))
            return lengths, row["input_ids_hash"]
    raise AssertionError(f"Missing original 16128-row pack in trace: rank {owner}, slot {slot}")


def _equal(actual, expected, name):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, name
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all(), name
    assert torch.equal(actual.contiguous().reshape(-1).view(torch.uint8),
                       expected.contiguous().reshape(-1).view(torch.uint8)), name


def _state_and_core_grad_gate(lengths, pack, seed):
    from flash_qla.ops.gated_delta_rule import chunk

    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.nn.functional.normalize(torch.randn(1, _TOKENS, 16, 128, device="cuda", generator=gen), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(1, _TOKENS, 16, 128, device="cuda", generator=gen), dim=-1)
    v = torch.randn(1, _TOKENS, 32, 128, device="cuda", dtype=torch.bfloat16, generator=gen)
    raw = torch.randn(2, 1, _TOKENS, 32, device="cuda", generator=gen)
    g, beta = -torch.nn.functional.softplus(raw[0]) * 0.08, raw[1].sigmoid()
    inputs = tuple(t.requires_grad_() for t in (q.bfloat16(), k.bfloat16(), v, g, beta))
    cu = pack.cu_seqlens_q
    with torch.no_grad():
        cumulative, a, o, state, _, _ = chunk.chunk_gated_delta_rule_fwd(
            *inputs, cu_seqlens=cu, output_h=True, auto_cp=False, output_final_state=False, is_train=True,
        )
        h, _, _ = chunk.fused_gdr_h(k=inputs[1], v=v, a=a, g=cumulative, b=beta, output_final_state=False,
                                    output_h=True, cu_seqlens=cu)
        assert h.shape == (1, sum((n + 63) // 64 for n in lengths), 32, 128, 128)
        _equal(state, h, "packed replay state")
    del cumulative, a, o, state, h

    start, stop = tuple(accumulate(lengths))[2:4]
    upstream = torch.zeros_like(v)
    upstream[:, start:stop].normal_(generator=gen)
    ref, _ = chunk.chunk_gated_delta_rule(*inputs, cu_seqlens=cu, auto_cp=False, is_train=True)
    got = replay_flashqla_chunk(*inputs, cu)
    _equal(got, ref, "packed FlashQLA output")
    expected = torch.autograd.grad(ref, inputs, upstream)
    actual = torch.autograd.grad(got, inputs, upstream)
    for name, observed, baseline in zip(("q", "k", "v", "g", "beta"), actual, expected, strict=True):
        _equal(observed, baseline, name)
        assert observed[:, :start].count_nonzero() == observed[:, stop:].count_nonzero() == 0, name


def _run_layers_gate(tmp_path, packs, lengths):
    from flash_qla.ops.gated_delta_rule import chunk
    from megatron.core.activation_policy.recompute.checkpointing import is_activation_recomputing
    from megatron.core.jit import jit_fuser
    from megatron.core.ssm.gated_delta_net.common import l2norm
    from megatron.core.transformer.spec_utils import build_module
    from qwen_sft.megatron.ffn_norm_replay import configure_projection_norm_replay, ffn_norm_replay
    from qwen_sft.megatron.gdn_conv import packed_gdn_cuda_convolution
    from qwen_sft.megatron.gdn_core_recompute import _forward
    from qwen_sft.megatron.gdn_flashqla import FlashQLAGatedDeltaNetAttention
    from qwen_sft.megatron.gdn_gva import _prepare_grouped_inputs
    from qwen_sft.megatron.packed_gdn import _resolve_packed_offsets
    from test_qwen35_gdn_core_recompute import build_spec

    provider, cfg, pg = build_spec(tmp_path, "cuda", recipe=_BASE, model_group=dist.group.WORLD)
    layers = torch.nn.ModuleList()
    offsets_seen = []

    def record_offsets(_module, _args, kwargs):
        offsets_seen.append((kwargs["cu_seqlens"], is_activation_recomputing()))

    torch.manual_seed(3092)
    for position in (0, 2):
        layer = build_module(provider.hybrid_stack_spec().submodules.gdn_layer, config=cfg,
                             layer_number=position + 1, pg_collection=pg)
        mixer = layer.self_attention
        mixer.core_attention = mixer.gated_delta_rule = FlashQLAGatedDeltaNetAttention()
        mixer.gated_delta_rule.register_forward_pre_hook(record_offsets, with_kwargs=True)
        mixer._prepare_input_for_gated_delta_rule = partial(jit_fuser(_prepare_grouped_inputs), mixer, l2norm,
                                                           strided_gate=True)
        mixer._resolve_cu_seqlens = partial(_resolve_packed_offsets, mixer._resolve_cu_seqlens)
        mixer.forward = partial(_forward, mixer)
        configure_projection_norm_replay(mixer.in_proj)
        with torch.no_grad():
            for name, param in mixer.named_parameters():
                if "norm" in name and param.ndim == 1:
                    param.fill_(1)
                else:
                    param.normal_(0, 0.02)
        layers.append(mixer)

    hidden = torch.randn(_TOKENS, 1, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    douts = [torch.zeros_like(hidden), torch.zeros_like(hidden)]
    for layout, dy in zip(lengths, douts, strict=True):
        start, stop = tuple(accumulate(layout))[2:4]
        dy[start:stop].normal_()

    def run(enabled, capture):
        layers.zero_grad(set_to_none=True)
        offsets_seen.clear()
        for mixer in layers:
            mixer.gated_delta_rule.reuse_replayed_state = enabled
        snapshots = []
        for pack, layout, dy in zip(packs, lengths, douts, strict=True):
            hidden.grad = None
            y = hidden
            for mixer in layers:
                output, bias = mixer(y, attention_mask=None, packed_seq_params=pack)
                assert bias is None
                y = y + output
            y.backward(dy)
            assert hidden.grad is not None
            if capture:
                start, stop = tuple(accumulate(layout))[2:4]
                assert hidden.grad[:start].count_nonzero() == hidden.grad[stop:].count_nonzero() == 0
                snapshots.extend((y.detach().cpu(), hidden.grad.detach().cpu()))
        expected = tuple((pack.cu_seqlens_q, replay) for pack in packs for replay in (False, False, True, True))
        assert len(offsets_seen) == len(expected)
        assert all(actual[0] is needed[0] and actual[1] == needed[1]
                   for actual, needed in zip(offsets_seen, expected, strict=True))
        if capture:
            snapshots.extend(param.grad.detach().cpu() for param in layers.parameters())
        return snapshots

    state_refs = []
    native = chunk.chunk_gated_delta_rule_fwd

    def observe(*args, **kwargs):
        value = native(*args, **kwargs)
        if kwargs["output_h"]:
            assert is_activation_recomputing()
            state_refs.append(weakref.ref(value[3]))
        return value

    with packed_gdn_cuda_convolution(), ffn_norm_replay():
        reference = run(False, True)
        repeat = run(False, True)
        with patch.object(chunk, "chunk_gated_delta_rule_fwd", observe):
            actual = run(True, True)
        gc.collect()
        assert len(state_refs) == 4 and all(ref() is None for ref in state_refs)
        names = ["pack0/output", "pack0/dX", "pack1/output", "pack1/dX", *(n for n, _ in layers.named_parameters())]
        for name, candidate, original, native_repeat in zip(names, actual, reference, repeat, strict=True):
            if name in ("pack0/output", "pack0/dX", "pack1/output", "pack1/dX"):
                _equal(candidate, original, name)
            else:
                # Native causal-conv weight reductions may reorder FP32 atomics.
                base = original.float()
                denominator = base.norm().clamp_min(1e-20)
                r0 = (native_repeat.float() - base).norm() / denominator
                r1 = (candidate.float() - base).norm() / denominator
                assert r0 <= .002 and r1 <= max(.00025, 2 * float(r0)), (name, float(r0), float(r1))
        del actual, reference, repeat

        # Same stream, random A/B ordering, events enclosing both packed
        # microbatches and both layer replays. This is a local kernel gate.
        rng = random.Random(33)
        results = {False: [], True: []}
        peaks = {False: [], True: []}
        for _ in range(10):
            for enabled in rng.sample((False, True), 2):
                torch.cuda.reset_peak_memory_stats()
                start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                start.record()
                run(enabled, False)
                stop.record()
                stop.synchronize()
                results[enabled].append(start.elapsed_time(stop))
                peaks[enabled].append(torch.cuda.max_memory_allocated() / 2**30)
        native, candidate = (statistics.median(results[enabled]) for enabled in (False, True))
        native_peak, candidate_peak = (max(peaks[enabled]) for enabled in (False, True))
        print({"native_ms": native, "replay_state_ms": candidate, "native_gib": native_peak,
               "replay_state_gib": candidate_peak, "timing_samples": results,
               "promote": native - candidate >= .5 and candidate_peak - native_peak <= .5}, flush=True)


@pytest.mark.skipif(os.environ.get("QWEN_GDN_REPLAY_STATE_GATE") != "1", reason="explicit single-H100 gate")
def test_real_packed_sm90_flashqla_state_and_two_native_mixer_gradients(tmp_path):
    from qwen_sft.megatron.packing import action58_cpu_offsets, action58_packed_seq_params

    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (9, 0)
    paths = os.environ["QWEN_GDN_REPLAY_STATE_TRACES"].split(os.pathsep)
    data = [_verified_trace_pack(path, owner, microbatch)
            for path, owner, microbatch in zip(paths, (0, 6), (0, 3), strict=True)]
    lengths = [part for part, _ in data]
    ids = torch.empty(1, _TOKENS, dtype=torch.long, device="cuda")
    packs = [action58_packed_seq_params(ids, layout, retain_host_offsets=True) for layout in lengths]
    for index, (layout, pack, (_, digest)) in enumerate(zip(lengths, packs, data, strict=True)):
        host = action58_cpu_offsets(pack.cu_seqlens_q)
        assert host.cpu.tolist() == [0, *accumulate(layout)] and pack.cu_seqlens_q is pack.cu_seqlens_kv
        _state_and_core_grad_gate(layout, pack, 4349 + index)
        print({"pack_input_sha256": digest, "offsets": host.cpu.tolist()}, flush=True)

    dist.init_process_group("nccl", init_method=(tmp_path / "pg").as_uri(), rank=0, world_size=1)
    try:
        _run_layers_gate(tmp_path, packs, lengths)
    finally:
        dist.destroy_process_group()
