"""Validate a completed prior-stage diagnostic before using it as evidence."""
import json
import sys
from pathlib import Path


def validate_prior(root, archive, fixture, layout):
    root = Path(root)
    if (root / 'exit').read_bytes() != b'0\n' or (root / 'train.exit').read_bytes() != b'0\n':
        raise ValueError('prior supervisor/training process did not exit cleanly')
    for rank in range(2):
        result = json.loads((root / 'gate' / f'rank-{rank}.json').read_text())
        if not (result['rank'] == rank and result['status'] == 'PASS_LOCAL' and result['world'] == 2
                and result['layers'] == 3 and result['layout'] == layout and result['ga'] == 4
                and result['static_compile'] and not result['pixel_grads']
                and result['archive_sha256'] == archive and result['fixture_sha256'] == fixture):
            raise ValueError(f'prior rank {rank} evidence does not match the required stage')


if __name__ == '__main__':
    if len(sys.argv) != 5:
        raise SystemExit('usage: prior.py <result-root> <archive-sha> <fixture-sha> <layout>')
    validate_prior(*sys.argv[1:])
