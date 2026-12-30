"""Compare real Action58 prefixes and update-level denominators for WORLD16 GA.

Run as 16 CPU/Gloo ranks using the pinned runtime and immutable source/config
snapshot. This checks input and denominator identity; it does not run a model or
establish gradient equivalence. Output contains hashes and counts, not images.
"""
import argparse
import hashlib
import json
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from qwen_sft.config import load_run_settings
from qwen_sft.data.action58 import LoaderRuntime, build_action58_loader
from qwen_sft.megatron.flash_next.update_batch import UpdateBatchBuffer, batch_loss_counts


def tensor_digest(tensor):
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256(f'{value.dtype}/{tuple(value.shape)}\0'.encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def batch_signature(batch, delivered):
    counts = batch_loss_counts(batch)
    return {
        'tokens': tensor_digest(batch.input_ids),
        'labels': tensor_digest(batch.labels),
        'mask': tensor_digest(batch.loss_mask),
        'pixels': tensor_digest(batch.pixel_values),
        'grid': tensor_digest(batch.image_grid_thw),
        'segments': list(batch.segment_lengths),
        'physical': batch.lengths.physical,
        'delivered': delivered.to_record(),
        'counts': [counts.ce, counts.mtp, *counts.qsa],
    }


def audit_one(config, ga, output, baseline):
    settings = load_run_settings(config)
    if settings.gradient_accumulation(16) != ga:
        raise ValueError('config GA does not match requested GA')
    runtime = LoaderRuntime()
    try:
        loader = build_action58_loader(settings, runtime, dp_group=dist.group.WORLD)
        buffer = UpdateBatchBuffer(loader, accumulation=ga, dp_group=dist.group.WORLD,
                                   reduction_device='cpu')
        prefix = []
        with output.open('x') as log:
            for step in range(1, 16 // ga + 1):
                actual = buffer.begin_update()
                local_counts = [0] * 15
                for _ in range(ga):
                    batch = next(buffer)
                    # begin_update staged all GA records; cursor identifies the delivered slot.
                    signature = batch_signature(batch, loader.pending[buffer.cursor - 1])
                    for index, value in enumerate(signature['counts']):
                        local_counts[index] += value
                    prefix.append(signature)
                expected = torch.tensor(local_counts, dtype=torch.int64)
                dist.all_reduce(expected, op=dist.ReduceOp.SUM)
                found = [actual.ce, actual.mtp, *actual.qsa]
                if found != expected.tolist():
                    raise AssertionError('staged global counts differ from independent all-reduce')
                loader.commit_update(step)
                buffer.finish_update()
                log.write(json.dumps({'step': step, 'ga': ga, 'global_counts': found,
                                      'prefix': prefix[-ga:]}, sort_keys=True) + '\n')
                log.flush()
        if len(prefix) != 16 or (baseline is not None and prefix != baseline):
            raise AssertionError('GA data prefix differs from GA1')
        return prefix
    finally:
        runtime.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    dist.init_process_group('gloo', timeout=timedelta(minutes=30))
    try:
        if dist.get_world_size() != 16:
            raise ValueError('audit requires WORLD16')
        rank = dist.get_rank()
        args.output.mkdir(parents=True, exist_ok=True)
        baseline = None
        for ga in (1, 2, 4, 8, 16):
            suffix = '' if ga == 1 else f'_ga{ga}'
            config = args.config_dir / f'flash_next_16gpu_2k_frozen_engram_bucketed{suffix}_diagnostic.toml'
            prefix = audit_one(config, ga, args.output / f'rank{rank:02d}-ga{ga}.jsonl', baseline)
            if baseline is None:
                baseline = prefix
        with (args.output / f'rank{rank:02d}-complete.json').open('x') as out:
            json.dump({'rank': rank, 'world_size': 16, 'ga': [1, 2, 4, 8, 16],
                       'prefix_batches': 16, 'gradient_equivalence': 'NOT_TESTED'}, out)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
