#!/usr/bin/env python3
"""Opt-in two-rank GPU DCP writer probe; not a model training benchmark."""
import argparse
import json
import os
from pathlib import Path
import threading
import time

import psutil
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from qwen_sft.megatron.flash_next.streaming_dcp import StreamingFileSystemWriter


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind', required=True, choices=['native', 'stream'])
    p.add_argument('--phase', required=True, choices=['save', 'load'])
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--count', type=int, default=12)
    p.add_argument('--elements', type=int, default=33554432)  # 64 MiB BF16
    args = p.parse_args()
    rank, local = int(os.environ['RANK']), int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl')
    device = torch.device('cuda', local)
    path = args.root / f'ckpt-{args.kind}'
    own = {}
    for i in range(args.count):
        value = float(i + rank * 32)
        own[f'gpu_{i}'] = (torch.full((args.elements,), value, dtype=torch.bfloat16, device=device)
                           if args.phase == 'save' else torch.empty(args.elements, dtype=torch.bfloat16, device=device))
    bases = []
    for i in range(8):
        base = torch.arange(8388608, dtype=torch.float32)  # 32 MiB storage, 16 MiB view
        bases.append(base)
        own[f'cpu_view_{i}'] = base[::2] if args.phase == 'save' else torch.empty(4194304)
    state = {'owners': {str(rank): own}}
    torch.cuda.synchronize()
    dist.barrier()
    process = psutil.Process()
    initial = process.memory_info().rss
    samples = [initial]
    stopped = threading.Event()
    def sample():
        while not stopped.wait(.05):
            samples.append(process.memory_info().rss)
    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    start = time.monotonic()
    try:
        if args.phase == 'save':
            writer = StreamingFileSystemWriter(path) if args.kind == 'stream' else dcp.FileSystemWriter(path)
            dcp.save(state, storage_writer=writer)
        else:
            dcp.load(state, checkpoint_id=path)
        torch.cuda.synchronize()
        dist.barrier()
        elapsed = time.monotonic() - start
    finally:
        stopped.set()
        monitor.join()
    if args.phase == 'load':
        for i in range(args.count):
            if not torch.all(own[f'gpu_{i}'] == float(i + rank * 32)).item():
                raise AssertionError(f'GPU tensor mismatch: rank={rank} item={i}')
        expected = torch.arange(8388608, dtype=torch.float32)[::2]
        for i in range(8):
            if not torch.equal(own[f'cpu_view_{i}'], expected):
                raise AssertionError(f'CPU view mismatch: rank={rank} item={i}')
    result = {'rank': rank, 'kind': args.kind, 'phase': args.phase, 'elapsed_seconds': elapsed,
              'rss_initial_bytes': initial, 'rss_peak_bytes': max(samples),
              'rss_peak_delta_bytes': max(samples) - initial,
              'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'gpu_tensors': args.count, 'gpu_bytes_each': args.elements * 2,
              'cpu_view_bytes_each': 4194304 * 4, 'full_tensor_comparison': args.phase == 'load'}
    result_path = args.root / f'{args.kind}-{args.phase}-rank{rank}.json'
    result_path.write_text(json.dumps(result, indent=2) + '\n')
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
