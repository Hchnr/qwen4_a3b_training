"""Qwen3.5 native gated THD attention, full versus projection-preserving replay."""

import os
from collections import Counter
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import distributed as dist, nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from qwen_sft.megatron.attention_core_recompute import _forward, configure_attention_core_recompute
from test_qwen35_gdn_core_recompute import CONFIGS, _ResidualLayer, build_spec, cpu_group, packed

RECIPE = CONFIGS / "qwen35_bf16_16128_g32_balance_fixed_masked_norm_core24_te_gdn_pack_balance_master_remainders_attn4.toml"
POSITIONS = (38, 46, 54, 62)


@pytest.mark.parametrize("gdn_backend", ["fla", "transformer_engine"])
def test_prewrap_native_attention_and_replay_schedule(cpu_group, tmp_path, gdn_backend):
    from megatron.core.extensions import transformer_engine as te
    from megatron.core.transformer.spec_utils import build_module
    from qwen_sft.megatron.ffn_norm_replay import _projection
    from qwen_sft.megatron.recompute import configure_qwen35_replay_segments

    if gdn_backend == "transformer_engine" and not te.HAVE_TE_GDN:
        pytest.skip("requires native TE gated delta attention")
    model, cfg, pg = build_spec(tmp_path, "meta", recipe=RECIPE, model_group=cpu_group)
    cfg.gdn_kernel_backend = gdn_backend
    spec = model.hybrid_stack_spec().submodules
    spec.attention_layer.params["rotary_dim"] = int(model.kv_channels * model.rotary_percent)
    with (
        patch.object(torch.cuda, "is_available", lambda: True),
        patch.object(torch.cuda, "current_device", lambda: torch.device("meta")),
        patch.object(torch.cuda, "get_device_capability", lambda *args: (9, 0)),
    ):
        stack = {"G": spec.gdn_layer, "*": spec.attention_layer, "-": spec.mlp_layer}
        layers = nn.ModuleList(build_module(stack[c], config=cfg, layer_number=i + 1, pg_collection=pg)
                               for i, c in enumerate(model.hybrid_layer_pattern))
    decoder = SimpleNamespace(layers=layers, config=cfg, num_layers_per_pipeline_rank=64, pg_collection=pg)
    members = [SimpleNamespace(language_model=SimpleNamespace(decoder=decoder))]
    hooks = {h.func: h for h in model.pre_wrap_hooks if isinstance(h, partial)}
    hooks[configure_qwen35_replay_segments](members)
    hooks[configure_attention_core_recompute](members)
    for pos in range(6, 64, 8):
        attn = layers[pos].self_attention
        assert (getattr(attn.forward, "func", None) is _forward) == (pos in POSITIONS)
        assert (getattr(attn.linear_qkv.forward, "func", None) is _projection) == (pos in POSITIONS)
        assert decoder._qwen35_replay_segments[pos // 2].config.recompute_num_layers == int(pos not in POSITIONS)
        if pos in POSITIONS:
            assert not attn.supports_two_stage_attention()


def _check_sharded_pair(layer, widths, device):
    from megatron.core.tensor_parallel import checkpoint
    from qwen_sft.megatron.ffn_norm_replay import configure_projection_norm_replay, ffn_norm_replay
    from qwen_sft.megatron.gdn_core_recompute import _atomic_mixer

    attn = layer.self_attention
    assert type(attn).forward is not _forward
    counts, offsets_seen, out_inputs = Counter(), [], []

    def count(module, args, key):
        counts[key] += 1
        if key == "out":
            inp, = args
            out_inputs.append((inp.detach(), inp.detach().clone()))

    for name, mod in (("qkv", attn.linear_qkv), ("out", attn.linear_proj),
                      ("qnorm", attn.q_layernorm), ("knorm", attn.k_layernorm)):
        mod.register_forward_pre_hook(partial(count, key=name))

    def core(module, args, kwargs):
        assert kwargs["packed_seq_params"].qkv_format == "thd"
        offsets_seen.append(tuple(kwargs["packed_seq_params"].cu_seqlens_q.tolist()))
        assert args[0].dtype == torch.bfloat16 and args[0].ndim == 3
        counts["core"] += 1

    attn.core_attention.register_forward_pre_hook(core, with_kwargs=True)
    rank = dist.get_rank()
    fully_shard(layer, mesh=init_device_mesh(device, (dist.get_world_size(),)))
    initial = {n: p.detach().to_local().clone() for n, p in layer.named_parameters()}
    offsets = ((0, 32 + rank, 87, 128), (0, 17, 65 + rank, 111, 128))
    metadata = [packed(c, device) for c in offsets]
    torch.manual_seed(529 + rank)
    hidden = [torch.randn(128, 1, widths, device=device, dtype=torch.bfloat16).requires_grad_()
              for _ in metadata]
    dim = attn.hidden_size_per_attention_head
    frequencies = []
    douts = []
    for x, c in zip(hidden, offsets, strict=True):
        pos = torch.cat([torch.arange(b - a, device=device) for a, b in zip(c, c[1:])])
        half = max(1, dim // 8)
        bands = torch.arange(1, half + 1, device=device).reciprocal()
        angles = pos[:, None] * bands[None, :]
        frequencies.append(torch.cat((angles, angles), -1)[:, None, None, :].contiguous())
        dy = torch.zeros_like(x)
        dy[c[1]:c[2]].normal_()
        douts.append(dy)

    def run(selective):
        counts.clear()
        offsets_seen.clear()
        out_inputs.clear()
        layer.zero_grad(set_to_none=True)
        for x in hidden:
            x.grad = None
        ys = []
        for x, rope, pack in zip(hidden, frequencies, metadata, strict=True):
            def call(t, rope=rope, pack=pack):
                return layer(t, attention_mask=None, rotary_pos_emb=rope, packed_seq_params=pack)[0]

            y = call(x) if selective else checkpoint(call, False, x, tp_group=attn.pg_collection.tp)
            ys.append(y)
        if selective:
            assert all(t.untyped_storage().nbytes() == 0 for t, _ in out_inputs)
        for i in (1, 0):
            ys[i].backward(douts[i])
            a, b = offsets[i][1:3]
            dx = hidden[i].grad
            assert dx[:a].count_nonzero() == dx[b:].count_nonzero() == 0
            assert dx[a:b].count_nonzero() > 0
            if selective:
                torch.testing.assert_close(*out_inputs[i], atol=0, rtol=0)
        assert counts == dict(qkv=2 if selective else 4, out=2 if selective else 4, core=4, qnorm=4, knorm=4)
        assert offsets_seen == list(offsets) + list(reversed(offsets))
        gradients = {}
        for name, param in layer.named_parameters():
            assert param.grad is not None, name
            shard = param.grad.to_local()
            assert torch.isfinite(shard).all() and shard.count_nonzero() > 0, name
            if dist.get_world_size() > 1:
                assert param.grad.placements[0].is_shard(0) and shard.numel() < param.numel()
            gradients[name] = shard.clone()
        torch.optim.SGD(layer.parameters(), lr=0.25, foreach=False).step()
        updated = {n: p.detach().to_local().clone() for n, p in layer.named_parameters()}
        assert any(not torch.equal(updated[n], original) for n, original in initial.items())
        return [y.detach() for y in ys], [x.grad.clone() for x in hidden], gradients, updated

    reference = run(False)
    with torch.no_grad():
        for n, p in layer.named_parameters():
            p.to_local().copy_(initial[n])
    attn.forward = partial(_forward, attn)
    attn.supports_two_stage_attention = _atomic_mixer
    if device == "cuda":
        configure_projection_norm_replay(attn.linear_qkv)
    with ffn_norm_replay() if device == "cuda" else nullcontext():
        actual = run(True)
    for got, ref in zip(actual, reference, strict=True):
        if isinstance(got, dict):
            assert got.keys() == ref.keys()
            for key in ref:
                torch.testing.assert_close(got[key], ref[key], rtol=0, atol=0, msg=lambda m: f"{key}: {m}")
        else:
            for x, y in zip(got, ref, strict=True):
                torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_cpu_native_thd_gating_and_sharded_gradients(cpu_group, monkeypatch):
    from megatron.bridge.models.qwen.qwen3.modeling.attention import Qwen3VLSelfAttention
    from megatron.core.tensor_parallel import random
    from megatron.core.transformer.enums import AttnMaskType

    monkeypatch.setattr(random, "_get_all_rng_states", lambda: (None, None, None))
    monkeypatch.setattr(random, "_set_all_rng_states", lambda *_: None)
    monkeypatch.setattr(random, "_fork_rng", nullcontext)
    monkeypatch.setattr(random, "_get_recompute_rng_states", lambda: (None, ()))
    monkeypatch.setattr(random, "_replay_rng_states", lambda *_: nullcontext())

    class Projection(nn.Linear):
        def forward(self, x):
            return super().forward(x), None

    class Core(nn.Module):
        def forward(self, q, k, v, mask, *, attn_mask_type, attention_bias, packed_seq_params):
            assert mask is None and attn_mask_type == AttnMaskType.causal and attention_bias is None
            offsets = packed_seq_params.cu_seqlens_q.tolist()
            pieces = [Qwen3VLSelfAttention._local_causal_attention(
                q[a:b, None], k[a:b, None], v[a:b, None], q.shape[-1] ** -0.5
            ) for a, b in zip(offsets, offsets[1:])]
            return torch.cat(pieces, 0)

    torch.manual_seed(981)
    a = object.__new__(Qwen3VLSelfAttention)
    nn.Module.__init__(a)
    a.config = SimpleNamespace(no_rope_freq=None, flash_decode=False, attention_output_gate=True,
                               num_query_groups=2, test_mode=False, apply_rope_fusion=False,
                               rotary_interleaved=False, apply_rotary_pos_emb_in_fp32=False)
    a.layer_number = 7
    a.world_size = 1
    a.num_query_groups_per_partition, a.num_attention_heads_per_partition, a.hidden_size_per_attention_head = 2, 4, 8
    a.pg_collection = SimpleNamespace(cp=cpu_group, tp=cpu_group)
    a.attn_mask_type = AttnMaskType.causal
    a.checkpoint_core_attention = False
    a.linear_qkv = Projection(32, 96, bias=False)
    a.linear_proj = Projection(32, 32, bias=False)
    a.q_layernorm, a.k_layernorm = nn.RMSNorm(8), nn.RMSNorm(8)
    a.core_attention = Core()
    _check_sharded_pair(_ResidualLayer(a).to(torch.bfloat16), 32, "cpu")


@pytest.mark.skipif(not torch.cuda.is_available() or os.environ.get("WORLD_SIZE") != "2",
                    reason="launch with torchrun --standalone --nproc-per-node=2")
def test_cuda_two_rank_native_te_and_sharded_gradients(tmp_path):
    from megatron.bridge.models.qwen.qwen3.modeling.attention import Qwen3VLSelfAttention
    from megatron.core.extensions.transformer_engine import TEDotProductAttention
    from qwen_sft.config import load_run_settings
    from megatron.core.transformer.spec_utils import build_module

    assert Path(load_run_settings(RECIPE).model.hf_path).is_dir(), "The CUDA gate requires the pinned model configuration"
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        groups = [dist.new_group([rank]) for rank in range(2)]
        model, cfg, pg = build_spec(tmp_path, "cuda", recipe=RECIPE, model_group=groups[dist.get_rank()])
        spec = model.hybrid_stack_spec().submodules.attention_layer
        spec.params["rotary_dim"] = int(model.kv_channels * model.rotary_percent)
        layer = build_module(spec, config=cfg, layer_number=39, pg_collection=pg)
        assert type(layer.self_attention) is Qwen3VLSelfAttention
        assert isinstance(layer.self_attention.core_attention, TEDotProductAttention)
        assert layer.self_attention.linear_qkv.weight.shape == (10240, 4096)
        assert layer.self_attention.linear_proj.weight.shape == (4096, 4096)
        torch.manual_seed(173)
        with torch.no_grad():
            for name, param in layer.named_parameters():
                if param.ndim == 1 and "norm" in name:
                    param.fill_(1)
                else:
                    param.normal_(0, 0.02)
        _check_sharded_pair(layer, 4096, "cuda")
    finally:
        dist.destroy_process_group()
