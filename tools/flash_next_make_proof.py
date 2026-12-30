#!/usr/bin/env python3
"""Create a new integrity binding for a fully audited Flash-Next staging run.

This JSON is not a signature and cannot itself authorize training. A fresh
load must rehash all shards and replay the actual HF byte comparison.
"""
import argparse
import json
from pathlib import Path

from qwen_sft.megatron.flash_next.verified_import import build_import_proof


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-directory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    proof = build_import_proof(args.run_directory, args.output)
    print(json.dumps({'proof': str(args.output.resolve()), 'kind': proof['kind'],
                      'training_use': proof['training_use']}, indent=2))


if __name__ == '__main__':
    main()
