#!/usr/bin/env python3
"""Aggregate opt-in rank-local Flash-Next step audit files (never estimates MFU)."""
import argparse
import json
from pathlib import Path

from qwen_sft.megatron.flash_next.mfu_runtime import aggregate_rank_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('iteration_dir', type=Path)
    parser.add_argument('--iteration', type=int, required=True)
    parser.add_argument('--world-size', type=int, required=True)
    args = parser.parse_args()
    records = [json.loads(path.read_text()) for path in sorted(args.iteration_dir.glob('rank_*.json'))]
    print(json.dumps(aggregate_rank_records(records, iteration=args.iteration, world_size=args.world_size),
                     indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
