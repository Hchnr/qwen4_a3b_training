"""Validate every resident FSDP group's configured sync at each physical call."""
import argparse
import json
from pathlib import Path


def verify(root, *, steps, world_size, calls_per_step):
    if not 1 <= steps <= 3 or calls_per_step not in (2, 4) or world_size < 1:
        raise ValueError('invalid residency scope')
    for rank in range(world_size):
        path = Path(root)/f'residency-rank-{rank:05d}.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if len(rows) != steps * calls_per_step:
            raise ValueError(f'missing resident FSDP calls: {path}')
        for index, row in enumerate(rows):
            final = index % calls_per_step == calls_per_step - 1
            if (row['call'], row['microbatches'], row['final']) != (index + 1, calls_per_step, final):
                raise ValueError(f'invalid residency sequence: {path} call {index+1}')
            if (not row['reduce_grads'] or len(row['reduce_grads']) != len(row['reshard_after_backward'])
                    or any(value is not final for value in row['reduce_grads'] + row['reshard_after_backward'])):
                raise ValueError(f'wrong resident FSDP synchronization flags: {path} call {index+1}')
    return {'status': 'PASS', 'world_size': world_size, 'steps': steps, 'calls_per_step': calls_per_step,
            'scope': 'FSDP reduce_grads and reshard_after_backward flags; not an NCCL collective trace'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('reference', type=Path); p.add_argument('paired', type=Path)
    p.add_argument('--steps', type=int, required=True); p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    result = {'reference': verify(a.reference, steps=a.steps, world_size=8, calls_per_step=4),
              'paired': verify(a.paired, steps=a.steps, world_size=8, calls_per_step=2)}
    with a.out.open('x') as f:
        json.dump(result, f, indent=2)
    print('PASS', flush=True)


if __name__ == '__main__':
    main()
