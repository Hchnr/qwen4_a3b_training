"""Audit measured optimizer state capacity; no model execution or GPU usage.

Reads per-rank CPU optimizer event logs and the local HF safetensors headers.
Matching total counts cannot prove that shards have no overlap or gaps; that
requires a global parameter-coordinate audit. Capacity excludes all tensors
other than the reported optimizer arrays and does not establish peak memory.
"""
import argparse
import glob
import json
import math
import re
from pathlib import Path

from qwen_sft.assets import (QWEN38_FLASH_NEXT_HF_REVISION, inspect_weights,
                             model_revision)


def summarize_rank_logs(node_paths, gpu_capacity_mib, expected_world):
    if gpu_capacity_mib <= 0 or expected_world <= 0:
        raise ValueError('capacity and world size must be positive')
    ranks = {}
    nodes = []
    for directory in node_paths:
        paths = sorted(glob.glob(str(Path(directory) / 'rank_*.jsonl')))
        if not paths:
            raise ValueError(f'no rank logs found in {directory}')
        node = []
        for path in paths:
            match = re.fullmatch(r'rank_(\d+)\.jsonl', Path(path).name)
            if match is None:
                raise ValueError(f'bad rank filename {path}')
            expected = int(match.group(1))
            events = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
            finished = [e for e in events if e.get('phase') == 'initialize_complete']
            if len(finished) != 1 or finished[0].get('rank') != expected:
                raise ValueError(f'expected exactly one matching initialize_complete in {path}')
            if expected in ranks:
                raise ValueError(f'duplicate rank {expected}')
            arrays = finished[0]['allocated_bytes']
            master, m, v = (arrays[k] for k in ('master', 'exp_avg', 'exp_avg_sq'))
            if any(type(x) is not int or x < 0 or x % 4 for x in (master, m, v)) or master != m or m != v:
                raise ValueError(f'invalid FP32 AdamW array sizes in {path}')
            ranks[expected] = master
            node.append(expected)
        nodes.append(node)
    if set(ranks) != set(range(expected_world)):
        raise ValueError(f'rank inventory mismatch: got {sorted(ranks)}, expected {expected_world} ranks')
    return {
        'rank_master_bytes': dict(sorted(ranks.items())),
        'optimizer_elements_total': sum(ranks.values()) // 4,
        'optimizer_three_arrays_bytes_total': sum(ranks.values()) * 3,
        'gpu_capacity_bytes_total': gpu_capacity_mib * (1 << 20) * expected_world,
        'nodes': [{'ranks': sorted(node),
                   'three_arrays_bytes': sum(ranks[i] for i in node) * 3,
                   'gpu_capacity_bytes': gpu_capacity_mib * (1 << 20) * len(node)} for node in nodes],
        'caveat': 'aggregate counts do not prove global shard-coordinate uniqueness or completeness',
    }


def checkpoint_inventory(root):
    if model_revision(root) != QWEN38_FLASH_NEXT_HF_REVISION:
        raise ValueError('unexpected checkpoint revision')
    tensors = inspect_weights(root)
    bf16 = {name: math.prod(item.shape) for name, item in tensors.items() if item.dtype == 'BF16'}
    engram = sum(n for name, n in bf16.items() if '.ngram_embedding.shard_' in name)
    total = sum(bf16.values())
    if not engram:
        raise ValueError('frozen Engram table not found')
    return {'bf16_elements': total, 'frozen_engram_elements': engram,
            'expected_trainable_elements': total - engram, 'bf16_tensors': len(bf16)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--events', required=True, nargs='+', help='node-local CPU optimizer event directories')
    parser.add_argument('--model', type=Path, required=True, help='pinned HF model directory')
    parser.add_argument('--gpu-capacity-mib', type=int, required=True, help='observed HBM MiB per GPU')
    parser.add_argument('--world-size', type=int, default=16)
    args = parser.parse_args()
    result = summarize_rank_logs(args.events, args.gpu_capacity_mib, args.world_size)
    result['checkpoint'] = checkpoint_inventory(args.model)
    result['element_delta'] = result['optimizer_elements_total'] - result['checkpoint']['expected_trainable_elements']
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
