"""Real checkpoint/fixture 2-GPU visual-subgraph gate. NOT a training benchmark.

Three real layers only; no language mask, mRoPE, videos or no-image coverage.
RNG paths are continuous per lane. All mismatch failures are hard stops.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from checkpoint import load_layer_weights, load_other_weights
from fixture import load_fixture, arrangement, cumulative_frames


def fingerprint(t):
    t = t.detach().contiguous().cpu().reshape(-1).view(torch.uint8)
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()


def rng_get(tracker):
    return (torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone(),
            {k: v.clone() for k, v in tracker.get_states().items()})


def rng_set(tracker, state):
    torch.set_rng_state(state[0]); torch.cuda.set_rng_state(state[1]); tracker.set_states(state[2])


def rng_digest(state):
    return (fingerprint(state[0]), fingerprint(state[1]),
            tuple((k, fingerprint(v)) for k, v in sorted(state[2].items())))


def probe(tracker):
    vals = [torch.rand(8), torch.rand(8, device='cuda').cpu()]
    for name in sorted(tracker.get_states()):
        with tracker.fork(name):
            vals.append(torch.rand(8, device='cuda').cpu())
    return [fingerprint(v) for v in vals]


def compare(name, a, b, log):
    if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise AssertionError(f'{name}: shape or finite mismatch')
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    diff = (a-b).abs()
    err, norm = torch.linalg.vector_norm(diff).item(), torch.linalg.vector_norm(b).item()
    rel = err/max(norm, 1e-30)
    # Log absolute and relative tails, including their denominator convention.
    ar = diff/(b.abs()+1e-8)
    record = {'name': name, 'rel_l2': rel, 'max_abs': diff.max().item() if diff.numel() else 0,
              'p99_abs': diff.kthvalue(max(1, (99*diff.numel()+99)//100)).values.item() if diff.numel() else 0,
              'p99_rel_floor1e-8': ar.kthvalue(max(1, (99*ar.numel()+99)//100)).values.item() if diff.numel() else 0,
              'max_rel_floor1e-8': ar.max().item() if diff.numel() else 0}
    log.write(json.dumps(record)+'\n'); log.flush()
    if err > .015*norm + 1e-8 * (b.numel()**.5):
        raise AssertionError(f'{name}: relative L2 {rel:.6g} exceeds 0.015')


def local(t):
    return t.to_local() if hasattr(t, 'to_local') else t


def build(provider, weights, others, candidate):
    from megatron.bridge.models.qwen.qwen3.modeling import model as bridge
    from qwen_sft.megatron.vision_dedup_validation import validation_forward
    cfg = bridge.get_vision_model_config(provider.vision_config, megatron_config=provider)
    assert (cfg.num_layers, cfg.cuda_graph_impl, cfg.recompute_granularity, cfg.recompute_method,
            cfg.recompute_num_layers, cfg.hidden_dropout, cfg.attention_dropout) == (27,'none','full','uniform',1,0,0)
    assert not cfg.deepstack_visual_indexes and cfg.context_parallel_size == 1
    cfg.num_layers = len(weights)
    cfg.deepstack_visual_indexes = []
    spec = bridge.get_vit_layer_with_transformer_engine_spec()
    spec.submodules.self_attention.module = bridge.Qwen3VLSelfAttention
    merger = bridge.PatchMergerSubmodules(patch_norm=bridge.TENorm, linear_fc1=bridge.TEColumnParallelLinear,
                                          linear_fc2=bridge.TERowParallelLinear)
    class Stage(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_model = bridge.Qwen3VLVisionModel(cfg, spec, merger,
                pg_collection=bridge.ProcessGroupCollection.use_mpu_process_groups())
            self.language_model = nn.Module(); self.language_model.decoder = nn.Module()
            self.language_model.decoder.layers = nn.ModuleList(); self.language_model.output_layer = nn.Identity()
            self.binding = None
        def forward(self, pixels, grid):
            if candidate:
                return validation_forward(self.vision_model, self.binding, validation_only=True)
            return self.vision_model(hidden_states=pixels, grid_thw=grid)
    stage = Stage().to(device='cuda', dtype=torch.bfloat16).train()
    params = dict(stage.vision_model.named_parameters())
    expected = dict(others)
    for i, layer in enumerate(weights):
        expected.update({f'decoder.layers.{i}.{name}': t for name, t in layer.items()})
    if params.keys() != expected.keys():
        raise ValueError(f'checkpoint/model parameter mismatch {params.keys() ^ expected.keys()}')
    with torch.no_grad():
        for name, p in params.items():
            if p.shape != expected[name].shape: raise ValueError(f'checkpoint shape {name}')
            p.copy_(expected[name])
    return stage


def make_lane(provider, weights, others, candidate, rank):
    import torch.distributed as dist
    from megatron.core import tensor_parallel
    from megatron.core.distributed import torch_fully_sharded_data_parallel as native
    from qwen_sft.megatron.fsdp import _torch_fsdp2_dense_schedule
    from qwen_sft.megatron.compile import compile_model
    torch.manual_seed(3201); tensor_parallel.model_parallel_cuda_manual_seed(3201)
    stage = build(provider, weights, others, candidate)
    initial = {n: fingerprint(p) for n,p in stage.named_parameters()}
    gathered = [None]*dist.get_world_size(); dist.all_gather_object(gathered, initial)
    if any(x != initial for x in gathered): raise AssertionError('initial parameters differ across ranks')
    # Mirrors best static per-unit visual compilation (no CUDA graphs).
    for unit in (stage.vision_model.patch_embed, *stage.vision_model.decoder.layers, stage.vision_model.merger):
        unit.compile(backend='inductor', fullgraph=False, dynamic=False,
                     options={'triton.cudagraphs': False, 'emulate_precision_casts': True})
    with _torch_fsdp2_dense_schedule(forward_prefetch=False, accumulate_layers=0,
                                     accumulate_vision=True, vision_stack=True):
        wrapper = native.TorchFullyShardedDataParallel(
            SimpleNamespace(transformer_impl='transformer_engine', recompute_granularity='full'),
            SimpleNamespace(reshard_after_forward=True, finalize=lambda: None), stage, process_group=dist.group.WORLD)
    masters = {name: nn.Parameter(local(p).detach().float().clone()) for name,p in stage.named_parameters()}
    optimizer = torch.optim.AdamW(list(masters.values()), lr=1e-5, foreach=False)
    return {'stage':stage, 'wrapper':wrapper, 'master':masters, 'opt':optimizer, 'initial':initial}


def lane_step(lane, update, images, tracker, rank, lane_rng, expected_rng=None):
    from qwen_sft.megatron.vision_dedup_validation import build_plan, transfer_for_validation
    from qwen_sft.megatron.vision_grid import attach_host_vision_grid
    from torch.distributed.fsdp import FSDPModule
    rng_set(tracker, lane_rng)
    stage = lane['stage']; stage.zero_grad(set_to_none=True); lane['opt'].zero_grad(set_to_none=True)
    results, states = {}, []
    def record(entry):
        if expected_rng is not None and (len(states) >= len(expected_rng) or entry != expected_rng[len(states)]):
            raise AssertionError(f'RNG divergence at {entry[0]} microbatch {entry[1]}')
        states.append(entry)
    for micro in range(4):
        pix, grid = arrangement(images, micro)
        plan = build_plan(pix, grid)
        binding = transfer_for_validation(plan, 'cuda')
        attach_host_vision_grid(grid, binding.grid)
        stage.binding = binding
        output, deep = lane['wrapper'](binding.pixels, binding.grid)
        if deep or not torch.isfinite(output).all(): raise AssertionError('invalid forward')
        record(('forward', micro, rng_digest(rng_get(tracker))))
        results[f'output/{micro}'] = output.detach().cpu().clone()
        generator = torch.Generator(device='cuda').manual_seed(6000 + rank*100 + update*4 + micro)
        upstream = torch.randn(output.shape, dtype=torch.float32, device='cuda', generator=generator).to(output.dtype)
        output.backward(upstream)
        record(('backward', micro, rng_digest(rng_get(tracker))))
        record(('probe', micro, probe(tracker)))
        owner = stage.vision_model.decoder
        if not isinstance(owner, FSDPModule): raise AssertionError('vision decoder is not FSDP2')
        group, = owner._get_fsdp_state()._fsdp_param_groups
        if group.is_unsharded != (micro < 3): raise AssertionError('GA4 vision residency mismatch')
        stage.binding = None
    for name,p in stage.named_parameters():
        if p.grad is None: raise AssertionError(f'missing gradient {name}')
        g = local(p.grad).detach().float()
        if not torch.isfinite(g).all(): raise AssertionError(f'nonfinite gradient {name}')
        results['grad/'+name] = g.cpu().clone()
        lane['master'][name].grad = g.clone()
    lane['opt'].step()
    with torch.no_grad():
        for name,p in stage.named_parameters():
            m = lane['master'][name]; local(p).copy_(m.to(dtype=p.dtype))
            results['master/'+name] = m.detach().cpu().clone()
            results['weight/'+name] = local(p).detach().cpu().clone()
            for key in ('exp_avg', 'exp_avg_sq'):
                results[key+'/'+name] = lane['opt'].state[m][key].cpu().clone()
    return results, states, rng_get(tracker)


def main(args):
    import torch.distributed as dist
    from megatron.core import parallel_state, tensor_parallel
    from megatron.core.num_microbatches_calculator import init_num_microbatches_calculator, destroy_num_microbatches_calculator
    from qwen_sft.config import load_run_settings
    from qwen_sft.megatron.recipe import build_recipe
    rank, local_rank, world = (int(os.environ[x]) for x in ('RANK','LOCAL_RANK','WORLD_SIZE'))
    if world != 2: raise ValueError('requires exactly two GPUs')
    torch.cuda.set_device(local_rank); dist.init_process_group('nccl')
    parallel_state.initialize_model_parallel()
    init_num_microbatches_calculator(rank, global_batch_size=8, micro_batch_size=1, data_parallel_size=2)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    log = (out/f'rank{rank}.jsonl').open('w', buffering=1)
    try:
        settings = load_run_settings(args.config)
        provider = build_recipe(settings, out/f'scratch-{rank}').model
        images = load_fixture(args.fixture)
        for slot in range(4):
            _, grid = arrangement(images, slot)
            log.write(json.dumps({'slot':slot, 'full_grid':grid.tolist(), 'full_frame_cu':cumulative_frames(grid),
                                  'unique_grid':grid[:3].tolist(), 'unique_frame_cu':cumulative_frames(grid[:3]),
                                  'real_pixels_synthetic_arrangement':slot != 0})+'\n')
        weights = [load_layer_weights(args.checkpoint, i) for i in range(3)]
        others = load_other_weights(args.checkpoint)
        lanes = [make_lane(provider, weights, others, i==2, rank) for i in range(3)]
        if any(lane['initial'] != lanes[0]['initial'] for lane in lanes): raise AssertionError('lane initial mismatch')
        tracker = tensor_parallel.get_cuda_rng_tracker()
        # One common start, followed by independent continuous lane states.
        initial_rng = rng_get(tracker); lane_rng = [initial_rng for _ in lanes]
        for update in range(args.updates):
            values, rngs = [], []
            for i, lane in enumerate(lanes):
                log.write(json.dumps({'event':'lane_begin', 'update':update, 'lane':i,
                                      'dynamo_counters_process_cumulative':str(torch._dynamo.utils.counters)})+'\n')
                try:
                    value, rng_trace, lane_rng[i] = lane_step(lane, update, images, tracker, rank, lane_rng[i], rngs[0] if i else None)
                except AssertionError as exc:
                    label = ('native baseline' if i < 2 else 'candidate')
                    raise AssertionError(f'{label} lane {i}, update {update}: {exc}') from exc
                if i and rng_trace != rngs[0]: raise AssertionError(f'RNG mismatch lane {i}, update {update}')
                values.append(value); rngs.append(rng_trace)
                log.write(json.dumps({'event':'lane_done', 'update':update, 'lane':i,
                                      'dynamo_counters_process_cumulative':str(torch._dynamo.utils.counters)})+'\n')
            if any(v.keys() != values[0].keys() for v in values): raise AssertionError('output key mismatch')
            for key in values[0]:
                for a,b in ((0,1),(0,2),(1,2)):
                    compare(f'update{update}/{a}v{b}/{key}', values[a][key], values[b][key], log)
            log.write(json.dumps({'update':update, 'rng_equal':True, 'tensors_per_lane':len(values[0]),
                                  'dynamo_counters':str(torch._dynamo.utils.counters)})+'\n')
            del values
        print(json.dumps({'rank':rank,'status':'PASS','updates':args.updates,
                          'note':'3-layer visual subgraph only; NOT full model or performance'}), flush=True)
        dist.barrier()
    finally:
        log.close(); destroy_num_microbatches_calculator(); parallel_state.destroy_model_parallel(); dist.destroy_process_group()

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True); p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--fixture', required=True); p.add_argument('--output', required=True)
    p.add_argument('--updates', type=int, default=3)
    main(p.parse_args())
