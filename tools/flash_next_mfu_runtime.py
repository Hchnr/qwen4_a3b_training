#!/usr/bin/env python3
"""Aggregate opt-in rank-local Flash-Next step audit files (never estimates MFU)."""
import argparse
import json
from pathlib import Path

from qwen_sft.megatron.flash_next.mfu_runtime import aggregate_rank_records, runtime_to_trace_audits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('iteration_dir', type=Path)
    parser.add_argument('--iteration', type=int, required=True)
    parser.add_argument('--world-size', type=int, required=True)
    parser.add_argument('--trace-audits-out', type=Path,
                        help='new file for dense-path useful-work inputs; never an MFU result')
    args = parser.parse_args()
    records = [json.loads(path.read_text()) for path in sorted(args.iteration_dir.glob('rank_*.json'))]
    summary = aggregate_rank_records(records, iteration=args.iteration, world_size=args.world_size)
    if args.trace_audits_out is not None:
        audits = runtime_to_trace_audits(records, iteration=args.iteration, world_size=args.world_size)
        with args.trace_audits_out.open('x', encoding='utf-8') as stream:
            json.dump(audits, stream, indent=2, allow_nan=False)
            stream.write('\n')
        summary['trace_audit_records_written'] = len(audits)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
