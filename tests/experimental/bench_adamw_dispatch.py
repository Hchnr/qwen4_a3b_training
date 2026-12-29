"""Compare CPU AdamW auto dispatch and fused; synthetic, not training MFU."""
import argparse
import json
import statistics
import time

import torch
from bench_cpu_adamw_overlap import make_case, serial


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bucket-mib', type=int, default=64)
    parser.add_argument('--buckets', type=int, default=8)
    parser.add_argument('--shards', type=int, default=16)
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--steps', type=int, default=6)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    assert min(args.bucket_mib, args.buckets, args.shards, args.steps, args.threads, args.warmup) > 0
    torch.set_num_threads(args.threads)
    elements = args.bucket_mib * 1024 * 1024 // 4
    auto, auto_buckets = make_case(elements, args.buckets, args.shards, None)
    fused, fused_buckets = make_case(elements, args.buckets, args.shards, True)
    auto_stage = torch.empty(elements, dtype=torch.float32, pin_memory=True)
    fused_stage = torch.empty(elements, dtype=torch.float32, pin_memory=True)
    # Same deterministic, nonuniform BF16 weights and FP32 gradients across cases.
    with torch.no_grad():
        for i, (ab, fb) in enumerate(zip(auto_buckets, fused_buckets, strict=True)):
            for j, (a, f) in enumerate(zip(ab.shards, fb.shards, strict=True)):
                a.grad.uniform_(-.03, .03, generator=torch.Generator(device='cuda').manual_seed(1000 + 31*i + j))
                f.grad.copy_(a.grad)
                # Small nonuniform variation to exercise rounding and all state fields.
                a.weight.uniform_(-.1, .1, generator=torch.Generator(device='cuda').manual_seed(2000 + 31*i + j))
                f.weight.copy_(a.weight)
                a.master.copy_(a.weight, non_blocking=True)
                f.master.copy_(f.weight, non_blocking=True)
    torch.cuda.synchronize()
    samples = {name: [] for name in ('auto', 'fused')}
    cpu_samples = {name: [] for name in samples}
    for iteration in range(args.warmup + args.steps):
        order = [('auto', auto, auto_buckets, auto_stage), ('fused', fused, fused_buckets, fused_stage)]
        if iteration % 2:
            order.reverse()
        for name, opt, buckets, staging in order:
            cpu_start, wall_start = time.process_time(), time.perf_counter()
            serial(opt, buckets, staging)
            wall, cpu = time.perf_counter() - wall_start, time.process_time() - cpu_start
            if iteration >= args.warmup:
                samples[name].append(wall)
                cpu_samples[name].append(cpu)
    fields = {key: {'max_abs': 0., 'exact_elements': 0, 'elements': 0, 'allclose_rtol_2e-5_atol_1e-7': True}
              for key in ('grad', 'weight', 'master', 'exp_avg', 'exp_avg_sq', 'step')}
    for ab, fb in zip(auto_buckets, fused_buckets, strict=True):
        for a, f in zip(ab.shards, fb.shards, strict=True):
            pairs = {'grad': (a.grad, f.grad), 'weight': (a.weight, f.weight), 'master': (a.master, f.master)}
            pairs.update({k: (auto.state[a.master][k], fused.state[f.master][k])
                          for k in ('exp_avg', 'exp_avg_sq', 'step')})
            for key, (left, right) in pairs.items():
                left, right = left.detach().float(), right.detach().float()
                item = fields[key]
                item['max_abs'] = max(item['max_abs'], float((left - right).abs().max().item()))
                item['exact_elements'] += int(torch.eq(left, right).sum().item())
                item['elements'] += left.numel()
                item['allclose_rtol_2e-5_atol_1e-7'] &= bool(torch.allclose(left, right, rtol=2e-5, atol=1e-7))
    result = {'args': vars(args), 'wall_samples_seconds': samples, 'cpu_samples_seconds': cpu_samples,
              'median_wall_seconds': {k: statistics.median(v) for k,v in samples.items()},
              'median_process_cpu_seconds': {k: statistics.median(v) for k,v in cpu_samples.items()},
              'group_modes': {k: [{key: g.get(key) for key in ('fused','foreach','capturable','differentiable')}
                                  for g in opt.param_groups] for k,opt in (('auto',auto),('fused',fused))},
              'comparison': fields, 'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(),
              'gpu_name': torch.cuda.get_device_name(),
              'note': 'synthetic isolated AdamW microbenchmark, no optimizer-trajectory equivalence claim'}
    print(json.dumps(result, indent=2))
    if not all(item['allclose_rtol_2e-5_atol_1e-7'] for item in fields.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
