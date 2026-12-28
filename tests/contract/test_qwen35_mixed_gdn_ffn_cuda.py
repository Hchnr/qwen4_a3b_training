"""Two-H100 correctness gate for mixed FFN retention and GDN core replay.

This is an experimental gate, not a switch that enables the production recipe.
The config guard still rejects fewer than 32 retained FFNs with GDN core replay.
Launch only on idle GPUs with the environment described in the companion README.
The gate has two real GDN and two real FFN layers with the original 4096/12352/
12288 widths, and 60 parameter-free placeholders. It does not prove full-model
24K behavior, vision behavior, memory usage, or long-run convergence.
"""

import os
from copy import copy
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import distributed as dist, nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from test_qwen35_gdn_core_recompute import FLASHQLA_RECIPE, build_spec, cpu_group


REAL_POSITIONS = (0, 1, 60, 61)
CORE_POSITIONS = (0, 60)
RETAINED_FFN_POSITIONS = (61,)
OFFSETS = ((0, 16, 64, 128), (0, 32, 64, 128), (0, 64, 96, 128))


def _segments_by_position(decoder):
    indices = {id(layer): index for index, layer in enumerate(decoder.layers)}
    return [(tuple(indices[id(layer)] for layer in segment.layers),
             segment.config.recompute_method, segment.config.recompute_num_layers)
            for segment in decoder._qwen35_replay_segments]


def _check_mixed_segments(decoder):
    """Fail closed if the two mixed adjacency cases are not scheduled as intended."""
    segments = _segments_by_position(decoder)
    assert ((0,), "block", 0) in segments  # GDN core is directly entered.
    assert ((1,), "uniform", 1) in segments  # Adjacent FFN is fully replayed.
    assert ((60, 61), "block", 0) in segments  # GDN core and retained FFN.
    assert [position for positions, _, _ in segments for position in positions] == list(range(64))


@pytest.mark.parametrize("broken", [None, "lost_layer", "replayed_core", "wrong_ffn"])
def test_mixed_schedule_guard_fails_closed(broken):
    layers = [object() for _ in range(64)]
    groups = [((0,), "block", 0), ((1,), "uniform", 1)]
    groups.extend(((position,), "uniform", 1) for position in range(2, 60))
    groups.extend([((60, 61), "block", 0), ((62,), "uniform", 1), ((63,), "uniform", 1)])
    if broken == "lost_layer":
        groups.pop(2)
    elif broken == "replayed_core":
        groups[0] = ((0,), "uniform", 1)
    elif broken == "wrong_ffn":
        groups[1] = ((1,), "block", 0)
    decoder = SimpleNamespace(layers=layers, _qwen35_replay_segments=[
        SimpleNamespace(layers=tuple(layers[position] for position in positions),
                        config=SimpleNamespace(recompute_method=method, recompute_num_layers=count))
        for positions, method, count in groups
    ])
    if broken is None:
        _check_mixed_segments(decoder)
    else:
        with pytest.raises(AssertionError):
            _check_mixed_segments(decoder)


def _make_language(tmp_path, tp, mesh, device, *, candidate, meta_only=False):
    from megatron.bridge.models.qwen.qwen3.modeling.attention import Qwen3VLSelfAttention
    from megatron.core.jit import jit_fuser
    from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
    from megatron.core.ssm.gated_delta_net.common import l2norm
    from megatron.core.ssm.mlp_layer import MLPLayer
    from megatron.core.transformer.spec_utils import build_module
    from qwen_sft.megatron.gdn_core_recompute import _forward, configure_gdn_core_recompute
    from qwen_sft.megatron.gdn_flashqla import FlashQLAGatedDeltaNetAttention
    from qwen_sft.megatron.gdn_gva import _prepare_grouped_inputs
    from qwen_sft.megatron.packed_gdn import _resolve_packed_offsets
    from qwen_sft.megatron.recompute import configure_qwen35_replay_segments

    if meta_only:
        assert device.type == "meta" and mesh is None
    else:
        assert device.type == "cuda" and mesh is not None
    builder, cfg, pg = build_spec(tmp_path, "meta" if meta_only else "cuda",
                                  recipe=FLASHQLA_RECIPE, model_group=tp)
    assert cfg.params_dtype == torch.bfloat16 and cfg.fp8 is None and cfg.fp4 is None
    assert not cfg.cpu_offloading and not cfg.fine_grained_activation_offloading
    cfg.recompute_method = "uniform"
    cfg.recompute_num_layers = 1
    spec = builder.hybrid_stack_spec().submodules

    class FakeMixerLayer(nn.Module):
        def __init__(self, pos):
            super().__init__()
            self.config = cfg
            mixer_type = Qwen3VLSelfAttention if pos % 8 == 6 else GatedDeltaNet
            self.self_attention = mixer_type.__new__(mixer_type)
            nn.Module.__init__(self.self_attention)

        def forward(self, x, **kwargs):
            return x.clone()

    class FakeFFN(MLPLayer):
        def __init__(self):
            nn.Module.__init__(self)
            self.config = cfg

        def forward(self, x, **kwargs):
            return x.clone(), None

    layers = []
    for position in range(64):
        if position in REAL_POSITIONS:
            native_spec = spec.gdn_layer if position % 2 == 0 else spec.mlp_layer
            layer = build_module(native_spec, config=cfg, layer_number=position + 1, pg_collection=pg)
            layer.to(device)
            # Same initialized weights for both models and both DP ranks.
            torch.manual_seed(2104 + position)
            if not meta_only:
                torch.cuda.manual_seed_all(2104 + position)
            with torch.no_grad():
                for name, parameter in layer.named_parameters():
                    if "norm" in name and parameter.ndim == 1:
                        parameter.fill_(1)
                    else:
                        parameter.normal_(0, 0.02)
        else:
            layer = FakeFFN() if position % 2 else FakeMixerLayer(position)
        layers.append(layer)

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList(layers)
            self.config = cfg
            self.num_layers_per_pipeline_rank = 64
            self.pg_collection = pg

    class Language(nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = Decoder()

        def forward(self, x, metadata):
            from megatron.core.models.hybrid import hybrid_block

            return hybrid_block.checkpointed_forward(
                self.decoder, hidden_states=x, attention_mask=None, context=None, context_mask=None,
                rotary_pos_emb=None, attention_bias=None, packed_seq_params=metadata,
                use_inner_quantization_context=False,
            )

    model = Language()
    holder = [SimpleNamespace(language_model=SimpleNamespace(decoder=model.decoder))]
    if candidate:
        configure_qwen35_replay_segments(
            holder, retain_positions=RETAINED_FFN_POSITIONS, retain_mixers=CORE_POSITIONS,
            recompute_swiglu=True, recompute_ffn_norm=True,
        )
        _check_mixed_segments(model.decoder)
        # Match the production hook order: native TE first, FlashQLA second.
        configure_gdn_core_recompute(holder, positions=CORE_POSITIONS, recompute_input_norm=True)
        assert all(getattr(model.decoder.layers[position].self_attention.forward, "func", None) is _forward
                   for position in CORE_POSITIONS)
    else:
        # Same native loop and FSDP wrapping without activation replay.
        model.decoder.config = copy(cfg)
        model.decoder.config.recompute_method = "block"
        model.decoder.config.recompute_num_layers = 0

    for position in CORE_POSITIONS:
        mixer = model.decoder.layers[position].self_attention
        mixer.core_attention = mixer.gated_delta_rule = FlashQLAGatedDeltaNetAttention()
        mixer._prepare_input_for_gated_delta_rule = partial(jit_fuser(_prepare_grouped_inputs), mixer, l2norm)
        mixer._resolve_cu_seqlens = partial(_resolve_packed_offsets, mixer._resolve_cu_seqlens)

    if not meta_only:
        # Use the production static compiler options before FSDP installs hooks.
        model.compile(backend="inductor", fullgraph=False, dynamic=False,
                      options={"triton.cudagraphs": False, "emulate_precision_casts": True})
        for position in REAL_POSITIONS:
            fully_shard(model.decoder.layers[position], mesh=mesh, reshard_after_forward=True)
        fully_shard(model, mesh=mesh, reshard_after_forward=True)
    return model


def test_native_mixed_model_meta_wiring(cpu_group, tmp_path, monkeypatch):
    # Import native TE/Bridge before simulating a CUDA-capable meta build; TE
    # import itself probes the real CUDA driver on a GPU-less controller.
    from megatron.bridge.models.qwen.qwen3.modeling.attention import Qwen3VLSelfAttention  # noqa: F401
    from qwen_sft.megatron.gdn_core_recompute import _forward
    from qwen_sft.megatron.gdn_flashqla import FlashQLAGatedDeltaNetAttention
    from qwen_sft.megatron.packed_gdn import _resolve_packed_offsets
    from qwen_sft.megatron.swiglu_recompute import _retained_swiglu_forward

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("meta"))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (9, 0))
    model = _make_language(tmp_path, cpu_group, None, torch.device("meta"), candidate=True, meta_only=True)
    _check_mixed_segments(model.decoder)
    for position in CORE_POSITIONS:
        mixer = model.decoder.layers[position].self_attention
        assert mixer.in_proj.weight.shape == (12352, 4096)
        assert mixer.out_proj.weight.shape == (4096, 4096)
        assert getattr(mixer.forward, "func", None) is _forward
        assert getattr(mixer._resolve_cu_seqlens, "func", None) is _resolve_packed_offsets
        assert type(mixer.gated_delta_rule) is FlashQLAGatedDeltaNetAttention
    assert getattr(model.decoder.layers[61].mlp.forward, "func", None) is _retained_swiglu_forward
    assert getattr(model.decoder.layers[1].mlp.forward, "func", None) is not _retained_swiglu_forward


def _exact(actual, reference, name):
    assert torch.isfinite(actual).all() and torch.isfinite(reference).all(), name
    torch.testing.assert_close(actual, reference, rtol=0, atol=0, check_dtype=True,
                               msg=lambda message: f"{name}: {message}")


def _local_grads(parameters):
    result = {}
    for name, parameter in parameters.items():
        assert parameter.grad is not None, f"Missing gradient for {name}"
        assert parameter.grad.placements[0].is_shard(0), name
        result[name] = parameter.grad.to_local().detach().clone()
    return result


def _metadata(offsets, device):
    from qwen_sft.megatron.packing import action58_packed_seq_params

    ids = torch.zeros((1, offsets[-1]), dtype=torch.long, device=device)
    lengths = tuple(end - start for start, end in zip(offsets, offsets[1:]))
    return action58_packed_seq_params(ids, lengths, retain_host_offsets=True)


def test_metadata_gate_uses_checked_host_offsets():
    from qwen_sft.megatron.packed_gdn import _resolve_packed_offsets
    from qwen_sft.megatron.packing import action58_cpu_offsets

    metadata = _metadata(OFFSETS[0], torch.device("cpu"))
    q = metadata.cu_seqlens_q
    assert q is metadata.cu_seqlens_kv
    assert tuple(q.tolist()) == OFFSETS[0]
    assert tuple(action58_cpu_offsets(q).cpu.tolist()) == OFFSETS[0]
    sentinel = object()
    native = lambda *_args, **_kwargs: sentinel
    assert _resolve_packed_offsets(native, None, q, OFFSETS[0][-1], "q") is q
    q[1] += 1  # Mutation invalidates the retained host copy and must fall back.
    assert action58_cpu_offsets(q) is None
    assert _resolve_packed_offsets(native, None, q, OFFSETS[0][-1], "q") is sentinel


@pytest.mark.skipif(os.environ.get("QWEN35_MIXED_GDN_FFN_CUDA_GATE") != "1",
                    reason="explicit two-H100 mixed-replay correctness gate")
def test_native_flashqla_mixed_replay_ga3_multistep_adam(tmp_path, monkeypatch):
    from qwen_sft.megatron.compile import megatron_compiler_boundaries
    from qwen_sft.megatron.ffn_norm_replay import ffn_norm_replay
    from qwen_sft.megatron.gdn_conv import packed_gdn_cuda_convolution
    from qwen_sft.megatron.packed_gdn import _equal_with_identity
    from qwen_sft.megatron.recompute import qwen35_grouped_replay
    from qwen_sft.megatron import gdn_flashqla_replay_h as replay_h

    h_gate = os.environ.get("QWEN35_FLASHQLA_REPLAY_H_FSDP_GATE") == "1"
    events = []
    original_h = replay_h.replay_h_gdn
    def record_h(*args, **kwargs):
        events.append(1)
        return original_h(*args, **kwargs)
    if h_gate:
        monkeypatch.setattr(replay_h, "replay_h_gdn", record_h)
    # Each replay-h test microbatch includes a document crossing CHUNK_SIZE=64;
    # shorter-only documents yield zero initial chunk states and are vacuous.
    offsets_list = ((0, 80, 96, 128), (0, 24, 104, 128),
                    (0, 12, 101, 128), (0, 15, 80, 128)) if h_gate else OFFSETS

    assert torch.__version__.startswith("2.12.0a0+0291f960b6"), torch.__version__
    assert os.environ.get("WORLD_SIZE") == "2", "Launch exactly two ranks with torchrun"
    assert torch.cuda.is_available(), "CUDA is required when the explicit gate is enabled"
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    assert torch.cuda.get_device_capability(device) == (9, 0), "Requires two H100 GPUs"
    dist.init_process_group("nccl")
    try:
        groups = [dist.new_group([i]) for i in range(2)]
        mesh = init_device_mesh("cuda", (2,))
        models = {name: _make_language(tmp_path, groups[rank], mesh, device, candidate=(name == "candidate"))
                  for name in ("reference", "candidate")}
        replay_events = {"core0": [], "core60": [], "ffn1": [], "ffn61": []}

        def record(key):
            def hook(_module, _args):
                replay_events[key].append(torch.is_grad_enabled())
            return hook

        candidate_layers = models["candidate"].decoder.layers
        for position in CORE_POSITIONS:
            candidate_layers[position].self_attention.gated_delta_rule.register_forward_pre_hook(
                record(f"core{position}"))
        for position in (1, 61):
            candidate_layers[position].register_forward_pre_hook(record(f"ffn{position}"))
        params = {name: dict(model.named_parameters()) for name, model in models.items()}
        assert params["reference"].keys() == params["candidate"].keys()
        assert params["reference"] and all(parameter.device.type == "cuda"
                                           for parameter in params["reference"].values())
        masters = {name: {key: nn.Parameter(parameter.to_local().detach().float().clone())
                          for key, parameter in named.items()} for name, named in params.items()}
        optimizers = {name: torch.optim.AdamW(values.values(), lr=1e-4)
                      for name, values in masters.items()}
        for key in params["reference"]:
            _exact(params["candidate"][key].to_local(), params["reference"][key].to_local(), key)

        with (megatron_compiler_boundaries(qwen4=False, qwen35_bf16=True, torch_fsdp2=True),
              ffn_norm_replay(), packed_gdn_cuda_convolution(), qwen35_grouped_replay(),
              patch.object(torch, "equal", _equal_with_identity)):
            for step in range(3):
                for model in models.values():
                    model.zero_grad(set_to_none=True)
                for micro, offsets in enumerate(offsets_list):
                    generator = torch.Generator(device=device).manual_seed(6000 + rank * 100 + step * len(offsets_list) + micro)
                    seed = torch.randn((128, 1, 4096), generator=generator, device=device, dtype=torch.bfloat16)
                    upstream = torch.randn(seed.shape, generator=generator, device=device, dtype=torch.bfloat16)
                    metadata = _metadata(offsets, device)
                    outputs, input_grads, param_grads = {}, {}, {}
                    for name, model in models.items():
                        if h_gate:
                            monkeypatch.setenv("QWEN35_EXPERIMENT_FLASHQLA_REPLAY_H", "1" if name == "candidate" else "0")
                        before_h = len(events)
                        before = {key: len(value) for key, value in replay_events.items()}
                        x = seed.detach().clone().requires_grad_(True)
                        y = model(x, metadata)
                        forward_end = {key: len(value) for key, value in replay_events.items()}
                        (y.float().mul(upstream.float()).sum() / (len(offsets_list) * y.numel())).backward()
                        if h_gate:
                            assert len(events) - before_h == (2 if name == "candidate" else 0)
                        if name == "candidate":
                            for key in ("core0", "core60", "ffn1"):
                                assert False in replay_events[key][before[key]:forward_end[key]], key
                                assert True in replay_events[key][forward_end[key]:], key
                            assert True in replay_events["ffn61"][before["ffn61"]:forward_end["ffn61"]]
                        assert x.grad is not None
                        outputs[name] = y.detach().clone()
                        input_grads[name] = x.grad.detach().clone()
                        param_grads[name] = _local_grads(params[name])
                    _exact(outputs["candidate"], outputs["reference"], f"output {step=} {micro=}")
                    _exact(input_grads["candidate"], input_grads["reference"], f"input gradient {step=} {micro=}")
                    for key in params["reference"]:
                        _exact(param_grads["candidate"][key], param_grads["reference"][key],
                               f"parameter gradient {key} {step=} {micro=}")
                for name, named in params.items():
                    for key, parameter in named.items():
                        masters[name][key].grad = parameter.grad.to_local().detach().float().clone()
                    optimizers[name].step()
                    for key, parameter in named.items():
                        with torch.no_grad():
                            parameter.to_local().copy_(masters[name][key].to(torch.bfloat16))
                    optimizers[name].zero_grad(set_to_none=True)
                for key in params["reference"]:
                    _exact(params["candidate"][key].to_local(), params["reference"][key].to_local(), key)
                    _exact(masters["candidate"][key], masters["reference"][key], f"master {key}")
                    for field in ("exp_avg", "exp_avg_sq"):
                        for name in ("reference", "candidate"):
                            state = optimizers[name].state[masters[name][key]][field]
                            assert state.device.type == "cuda" and state.dtype == torch.float32
                        _exact(optimizers["candidate"].state[masters["candidate"][key]][field],
                               optimizers["reference"].state[masters["reference"][key]][field],
                               f"{field} {key}")
            # Packed documents must stay independent in both schedules. Change
            # surrounding documents, supervise only the middle one, and compare
            # its outputs, the entire input gradient, and every parameter grad.
            metadata = _metadata(OFFSETS[1], device)
            start, end = OFFSETS[1][1:3]
            generator = torch.Generator(device=device).manual_seed(7200 + rank)
            source = torch.randn((128, 1, 4096), generator=generator, device=device, dtype=torch.bfloat16)
            isolated = {}
            for name, model in models.items():
                cases = []
                for perturb in (False, True):
                    model.zero_grad(set_to_none=True)
                    value = source.clone()
                    if perturb:
                        value[:start].neg_()
                        value[end:].neg_()
                    x = value.detach().requires_grad_(True)
                    y = model(x, metadata)
                    y[start:end].float().square().mean().backward()
                    assert x.grad is not None
                    assert not x.grad[:start].count_nonzero() and not x.grad[end:].count_nonzero()
                    cases.append((y[start:end].detach().clone(), x.grad.detach().clone(), _local_grads(params[name])))
                for index in (0, 1):
                    _exact(cases[1][index], cases[0][index], f"packed isolation {name} {index}")
                for key in params[name]:
                    _exact(cases[1][2][key], cases[0][2][key], f"packed isolation gradient {name} {key}")
                isolated[name] = cases[0]
            for index in (0, 1):
                _exact(isolated["candidate"][index], isolated["reference"][index], f"packed parity {index}")
            for key in params["reference"]:
                _exact(isolated["candidate"][2][key], isolated["reference"][2][key],
                       f"packed parameter gradient {key}")
        torch.cuda.synchronize()
        print(f"MIXED_NATIVE_FLASHQLA_FSDP_GA3_ADAM_PASS rank={rank}", flush=True)
    finally:
        dist.destroy_process_group()
