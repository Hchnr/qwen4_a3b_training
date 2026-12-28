"""Two-H100 real-shape attention gate, opt-in; no benchmark is implied.

Launch from the checkout with the fixed environment, e.g.:
  QWEN35_ATTN_GA4_GATE=1 python -m torch.distributed.run --standalone \
      --nproc-per-node=2 -m pytest -q -s tests/contract/test_qwen35_attention_ga4_realshape.py

Uses real 16,128-token THD boundaries from the recorded best-run pack
assignments, but deliberately generated hidden states and RoPE angles. It
does not include the vision tower or the complete language model.
"""

import json
import os
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import pytest
import torch
from torch import distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from qwen_sft.megatron.attention_core_recompute import _forward
from qwen_sft.megatron.ffn_norm_replay import configure_projection_norm_replay, ffn_norm_replay
from qwen_sft.megatron.fsdp import _torch_fsdp2_adam_storage
from qwen_sft.megatron.gdn_core_recompute import _atomic_mixer
from qwen_sft.megatron.language_rope import fused_language_absolute_rope
from test_qwen35_attention_core_recompute import RECIPE
from test_qwen35_gdn_core_recompute import build_spec
from tools.attention_ga4_gate.capture import BoundaryCapture
from tools.attention_ga4_gate.metrics import reconstruct_fp32_master, tensor_statistics
from tools.attention_ga4_gate.trace import execution_segments


_TRACE = ("/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/results/"
          "master-16128-core19-lrope-visionstack-headag-validate24-1229a/trace")


def _local(t):
    return t.to_local() if hasattr(t, "to_local") else t


def _stage(message):
    print(f"ATTN_REAL_GA4_STAGE rank={os.environ.get('RANK', '?')} {message}", flush=True)


def _require(condition, name):
    passed = torch.tensor(int(bool(condition)), dtype=torch.int32,
                          device=torch.device("cuda", torch.cuda.current_device()))
    dist.all_reduce(passed, op=dist.ReduceOp.MIN)
    if not passed.item():
        raise AssertionError(f"distributed requirement failed: {name}; local={bool(condition)}")


def _same(a, b, name):
    _stage(f"compare {name} begin")
    failure = None
    try:
        a, b = _local(a), _local(b)
        assert a.dtype == b.dtype and a.shape == b.shape, name
        if os.environ.get("QWEN35_ATTN_METRICS_ONLY") == "1":
            stats = tensor_statistics(a, b)
            stats.update(rank=dist.get_rank(), comparison=name)
            print("ATTN_METRIC " + json.dumps(stats, sort_keys=True, allow_nan=False), flush=True)
            assert not stats.get("nonfinite_actual", 0) and not stats.get("nonfinite_reference", 0), name
        else:
            if a.is_floating_point():
                assert torch.isfinite(a).all() and torch.isfinite(b).all(), name
            torch.testing.assert_close(a, b, rtol=0, atol=0, msg=lambda msg: f"{name}: {msg}")
    except Exception as exc:
        failure = str(exc)
    # Neither rank may start the next FSDP collective after its peer has
    # failed a local comparison. Keep the exact zero-tolerance criterion.
    passed = torch.tensor(int(failure is None), dtype=torch.int32,
                          device=torch.device("cuda", torch.cuda.current_device()))
    dist.all_reduce(passed, op=dist.ReduceOp.MIN)
    if not passed.item():
        raise AssertionError(f"distributed comparison failed for {name}; local detail: {failure}")
    _stage(f"compare {name} done")


def _positions(lengths, device):
    return torch.cat([torch.arange(n, device=device, dtype=torch.float32) for n in lengths])


def _inputs(width, lengths, *, device, rank, step, micro, isolate):
    base_seed = int(os.environ.get("QWEN35_ATTN_SEED", "84711"))
    generator = torch.Generator(device=device).manual_seed(base_seed + rank * 1000 + step * 4 + micro)
    x = torch.randn((sum(lengths), 1, width), generator=generator, device=device,
                    dtype=torch.bfloat16).requires_grad_()
    positions = _positions(lengths, device)
    bands = torch.arange(1, 33, device=device, dtype=torch.float32).reciprocal()
    angle = positions[:, None] * bands[None, :]
    rope = torch.cat((angle, angle), dim=-1)[:, None, None, :].contiguous()
    dy = torch.randn(x.shape, generator=generator, device=device, dtype=torch.bfloat16) * 0.001
    if isolate:
        # The second real document is separated by an actual THD boundary.
        start, end = lengths[0], lengths[0] + lengths[1]
        dy[:start] = 0
        dy[end:] = 0
    return x, rope, dy


def _packed(physical, logical, device):
    from qwen_sft.megatron.packing import action58_packed_seq_params

    # The helper only needs shape and device; do not allocate a duplicate
    # 16,128-token input on GPU merely to describe the boundaries.
    ids = torch.empty((1, sum(physical)), dtype=torch.int64, device=device)
    return action58_packed_seq_params(ids, physical, logical_segment_lengths=logical,
                                      retain_host_offsets=True)


@pytest.mark.skipif(os.environ.get("QWEN35_ATTN_GA4_GATE") != "1", reason="explicit two-H100 gate")
def test_real_shape_thd_ga4_sharded_attention_and_adam(tmp_path):
    from megatron.core import optimizer
    from megatron.core.optimizer import OptimizerConfig
    from megatron.core.tensor_parallel import checkpoint
    from megatron.core.transformer.spec_utils import build_module
    from transformer_engine.pytorch.optimizers import FusedAdam

    assert os.environ.get("WORLD_SIZE") == "2", "launch with two torchrun ranks"
    assert torch.cuda.is_available(), "CUDA required when gate is explicitly enabled"
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    assert torch.cuda.get_device_capability(device) == (9, 0), "requires H100 SM90"
    assert optimizer.Adam is FusedAdam, "pinned TE FusedAdam is required"
    dist.init_process_group("nccl")
    try:
        rank = dist.get_rank()
        _stage("process group initialized")
        trace = Path(os.environ.get("QWEN35_ATTN_TRACE_DIR", _TRACE))
        layouts = execution_segments(trace, execution_rank=rank, iterations=(5, 6, 7))
        assert len(layouts) == 12 and all(sum(p) == 16128 and len(p) > 1 for p, _ in layouts)
        _stage("trace layouts validated")
        groups = [dist.new_group([i]) for i in range(2)]
        mesh = init_device_mesh("cuda", (2,))
        names = ("baseline_a", "baseline_b", "selective")
        layers, params, wrappers = {}, {}, {}
        opt_cfg = OptimizerConfig(bf16=True, params_dtype=torch.bfloat16, use_distributed_optimizer=False)
        for name in names:
            _stage(f"build {name} begin")
            model, cfg, pg = build_spec(tmp_path, "cuda", recipe=RECIPE, model_group=groups[rank])
            # The gated kernel dispatch is the same one as the current recipe.
            cfg._qwen35_language_absolute_rope = True
            spec = model.hybrid_stack_spec().submodules.attention_layer
            spec.params["rotary_dim"] = int(model.kv_channels * model.rotary_percent)
            layer = build_module(spec, config=cfg, layer_number=39, pg_collection=pg)
            attn = layer.self_attention
            assert attn.linear_qkv.weight.shape == (10240, 4096)
            assert attn.linear_proj.weight.shape == (4096, 4096)
            torch.manual_seed(173)
            torch.cuda.manual_seed_all(173)
            with torch.no_grad():
                for param_name, param in layer.named_parameters():
                    if param.ndim == 1 and "norm" in param_name:
                        param.fill_(1)
                    else:
                        param.normal_(0, 0.02)
            if name == "selective":
                attn.forward = partial(_forward, attn)
                attn.supports_two_stage_attention = _atomic_mixer
                configure_projection_norm_replay(attn.linear_qkv)
            fully_shard(layer, mesh=mesh, reshard_after_forward=True)
            _stage(f"build {name} sharded")
            layers[name], params[name] = layer, dict(layer.named_parameters())
            with _torch_fsdp2_adam_storage(bf16_moments=False, master_remainders=True):
                adam = optimizer.Adam(layer.parameters(), lr=1e-5, betas=(0.9, 0.95), eps=1e-8,
                                      weight_decay=0.1, adam_w_mode=True)
                wrappers[name] = optimizer.Float16OptimizerWithFloat16Params(adam, opt_cfg, None, None)
            _stage(f"build {name} optimizer ready")
        for name in names[1:]:
            _stage(f"initial compare {name} begin")
            assert params[name].keys() == params["baseline_a"].keys()
            for key in params[name]:
                _same(params[name][key], params["baseline_a"][key], f"initial {name} {key}")
            _stage(f"initial compare {name} done")

        capture = BoundaryCapture() if os.environ.get("QWEN35_ATTN_BOUNDARY_DIAGNOSTIC") == "1" else None
        capture_micro = int(os.environ.get("QWEN35_ATTN_CAPTURE_MICRO", "4"))
        if capture is not None and capture_micro not in range(1, 5):
            raise ValueError("QWEN35_ATTN_CAPTURE_MICRO must be 1, 2, 3 or 4")
        if capture is not None:
            for name in names:
                attn = layers[name].self_attention
                for label, module in (("qkv", attn.linear_qkv), ("qnorm", attn.q_layernorm),
                                      ("knorm", attn.k_layernorm), ("sdpa", attn.core_attention),
                                      ("out", attn.linear_proj)):
                    capture.attach(name, module, label)

        with ExitStack() as stack:
            stack.enter_context(ffn_norm_replay())
            stack.enter_context(fused_language_absolute_rope())
            for step in range(3):
                for wrapper in wrappers.values():
                    wrapper.zero_grad()
                for micro in range(4):
                    _stage(f"step={step + 1} micro={micro + 1} begin")
                    if capture is not None:
                        capture.enabled = step == 0 and micro == capture_micro - 1
                    physical, logical = layouts[step * 4 + micro]
                    packed = _packed(physical, logical, device)
                    isolate = micro == 0
                    seed, rope, dy = _inputs(4096, physical, device=device, rank=rank, step=step,
                                             micro=micro, isolate=isolate)
                    outputs, input_grads = {}, {}
                    for name in names:
                        _stage(f"step={step + 1} micro={micro + 1} {name} forward begin")
                        layer = layers[name]
                        x = seed.detach().clone().requires_grad_()

                        def call(t):
                            return layer(t, attention_mask=None, rotary_pos_emb=rope,
                                         packed_seq_params=packed)[0]

                        y = call(x) if name == "selective" else checkpoint(
                            call, False, x, tp_group=groups[rank]
                        )
                        _stage(f"step={step + 1} micro={micro + 1} {name} backward begin")
                        y.backward(dy)
                        # FSDP2 reductions can be asynchronous. Make every
                        # lane finish on both ranks before scheduling another.
                        torch.cuda.synchronize()
                        dist.barrier()
                        _stage(f"step={step + 1} micro={micro + 1} {name} backward done")
                        _require(x.grad is not None, f"input gradient present {name}")
                        if isolate:
                            start, end = physical[0], physical[0] + physical[1]
                            isolated = (not torch.count_nonzero(x.grad[:start])
                                        and not torch.count_nonzero(x.grad[end:])
                                        and bool(torch.count_nonzero(x.grad[start:end])))
                            _require(isolated, f"THD document isolation {name}")
                        outputs[name], input_grads[name] = y.detach(), x.grad.detach()
                    if capture is not None and capture.enabled:
                        for lane in names[1:]:
                            for label in ("qkv", "qnorm", "knorm", "sdpa", "out"):
                                for phase in ("forward", "backward"):
                                    diff = capture.difference(lane, label, phase)
                                    print(f"ATTN_BOUNDARY rank={rank} lane={lane} layer={label} "
                                          f"phase={phase} {json.dumps(diff, sort_keys=True)}", flush=True)
                        capture.enabled = False
                        capture.clear()
                        dist.barrier()
                    for name in names[1:]:
                        _stage(f"step={step + 1} micro={micro + 1} compare {name} begin")
                        _same(outputs[name], outputs["baseline_a"], f"output step={step} micro={micro} {name}")
                        _same(input_grads[name], input_grads["baseline_a"], f"dx step={step} micro={micro} {name}")
                        for key in params[name]:
                            _require(params[name][key].grad is not None and
                                     params["baseline_a"][key].grad is not None,
                                     f"parameter gradient present {name} {key}")
                            _same(params[name][key].grad, params["baseline_a"][key].grad,
                                  f"gradient step={step} micro={micro} {name} {key}")
                        _stage(f"step={step + 1} micro={micro + 1} compare {name} done")
                    dist.barrier()
                    del outputs, input_grads, seed, dy, rope
                for wrapper in wrappers.values():
                    assert not wrapper.prepare_grads()
                _stage(f"step={step + 1} Adam prepare done")
                for name in names[1:]:
                    for key in params[name]:
                        _same(params[name][key].decoupled_grad, params["baseline_a"][key].decoupled_grad,
                              f"fp32 prepared grad step={step} {name} {key}")
                for wrapper in wrappers.values():
                    assert wrapper.step_with_ready_grads()
                _stage(f"step={step + 1} Adam step done")
                for name in names[1:]:
                    for key in params[name]:
                        _same(params[name][key], params["baseline_a"][key], f"bf16 weight {step} {name} {key}")
                        state = wrappers[name].optimizer.state[params[name][key]]
                        baseline = wrappers["baseline_a"].optimizer.state[params["baseline_a"][key]]
                        _same(reconstruct_fp32_master(_local(params[name][key]), _local(state["master_param"])),
                              reconstruct_fp32_master(_local(params["baseline_a"][key]),
                                                      _local(baseline["master_param"])),
                              f"fp32 reconstructed master {step} {name} {key}")
                        for field in ("master_param", "exp_avg", "exp_avg_sq"):
                            assert field in state and field in baseline, (key, field)
                            _same(state[field], baseline[field], f"Adam {field} {step} {name} {key}")
                if os.environ.get("QWEN35_ATTN_METRICS_ONLY") == "1":
                    print(f"ATTN_METRICS_ONLY_STEP rank={rank} step={step + 1} COLLECTED", flush=True)
                else:
                    print(f"ATTN_REAL_GA4_GATE_STEP rank={rank} step={step + 1} PASS", flush=True)
        torch.cuda.synchronize()
        if os.environ.get("QWEN35_ATTN_METRICS_ONLY") == "1":
            print(f"ATTN_METRICS_ONLY_COMPLETE rank={rank} updates=3 acceptance=NOT_EVALUATED", flush=True)
            pytest.fail("metrics-only diagnostic is not an acceptance gate", pytrace=False)
        print(f"ATTN_REAL_GA4_GATE_PASS rank={rank} 16128 THD GA4 updates=3", flush=True)
    finally:
        dist.destroy_process_group()
