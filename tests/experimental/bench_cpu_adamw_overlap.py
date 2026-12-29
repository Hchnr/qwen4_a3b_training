"""Isolated GPU/host-memory microbenchmark; not a training MFU measurement."""
import argparse
import json
import statistics
import time

import torch
from qwen_sft.megatron.flash_next.cpu_adamw_overlap import Bucket, Shard, overlap_bucket_updates
from qwen_sft.megatron.fsdp_optimizer import _transfer


def make_case(bucket_elems, buckets, shard_count, fused):
    assert bucket_elems % shard_count == 0
    size = bucket_elems // shard_count
    weights = [torch.full((size,), .125, dtype=torch.bfloat16, device='cuda')
               for _ in range(buckets * shard_count)]
    grads = [torch.full((size,), .01, dtype=torch.float32, device='cuda')
             for _ in weights]
    masters = [torch.empty(size, dtype=torch.float32, pin_memory=True) for _ in weights]
    for weight, master in zip(weights, masters, strict=True):
        _transfer(master, weight)
    torch.cuda.current_stream().synchronize()
    opt = torch.optim.AdamW([{'params': masters}], lr=1e-4, betas=(.9, .95), fused=fused)
    shard_list = [Shard(w, g, m) for w, g, m in zip(weights, grads, masters, strict=True)]
    packed = [Bucket(0, tuple(shard_list[i:i + shard_count]))
              for i in range(0, len(shard_list), shard_count)]
    return opt, packed


@torch.no_grad()
def serial(optimizer, buckets, staging):
    group = optimizer.param_groups[0]
    original = group['params']
    try:
        for bucket in buckets:
            offset = 0
            for shard in bucket.shards:
                count = shard.grad.numel()
                view = staging[offset:offset + count].view(shard.grad.shape)
                _transfer(view, shard.grad)
                shard.master.grad = view
                offset += count
            torch.cuda.current_stream().synchronize()
            group['params'] = [s.master for s in bucket.shards]
            try:
                optimizer.step()
            finally:
                group['params'] = []
                for shard in bucket.shards:
                    shard.master.grad = None
            for shard in bucket.shards:
                _transfer(shard.weight, shard.master)
            torch.cuda.current_stream().synchronize()
    finally:
        group['params'] = original


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bucket-mib', type=int, default=64)
    parser.add_argument('--buckets', type=int, default=8)
    parser.add_argument('--shards', type=int, default=16)
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--steps', type=int, default=6)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--mode', choices=('fused', 'auto'), default='fused')
    args = parser.parse_args()
    if min(args.bucket_mib, args.buckets, args.shards, args.steps, args.threads) < 1 or args.warmup < 1:
        parser.error('all dimensions and warmup must be positive')
    torch.set_num_threads(args.threads)
    elements = args.bucket_mib * 1024 * 1024 // 4
    fused = True if args.mode == 'fused' else None
    serial_opt, serial_buckets = make_case(elements, args.buckets, args.shards, fused)
    overlap_opt, overlap_buckets = make_case(elements, args.buckets, args.shards, fused)
    serial_stage = torch.empty(elements, dtype=torch.float32, pin_memory=True)
    overlap_stage = [torch.empty(elements, dtype=torch.float32, pin_memory=True) for _ in range(2)]
    torch.cuda.synchronize()
    measurements = {'serial': [], 'overlap': []}
    for iteration in range(args.warmup + args.steps):
        order = [('serial', serial_opt, serial_buckets), ('overlap', overlap_opt, overlap_buckets)]
        if iteration % 2:
            order.reverse()
        for name, opt, buckets in order:
            start = time.perf_counter()
            if name == 'serial':
                serial(opt, buckets, serial_stage)
            else:
                overlap_bucket_updates(opt, buckets, overlap_stage)
            elapsed = time.perf_counter() - start
            if iteration >= args.warmup:
                measurements[name].append(elapsed)
    matching = True
    for l, r in zip(serial_buckets, overlap_buckets, strict=True):
        for left, right in zip(l.shards, r.shards, strict=True):
            matching &= torch.equal(left.weight, right.weight) and torch.equal(left.master, right.master)
            for key in ('step', 'exp_avg', 'exp_avg_sq'):
                matching &= torch.equal(serial_opt.state[left.master][key], overlap_opt.state[right.master][key])
    group_modes = [{key: group.get(key) for key in ('fused', 'foreach', 'differentiable', 'capturable')}
                   for group in overlap_opt.param_groups]
    result = {'args': vars(args), 'group_modes': group_modes, 'samples_seconds': measurements,
              'median_seconds': {k: statistics.median(v) for k, v in measurements.items()},
              'bitwise_state_and_weights_match': bool(matching),
              'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(),
              'gpu_name': torch.cuda.get_device_name(),
              'note': 'synthetic isolated microbenchmark; not an end-to-end training result or MFU'}
    print(json.dumps(result, indent=2))
    if not matching:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
