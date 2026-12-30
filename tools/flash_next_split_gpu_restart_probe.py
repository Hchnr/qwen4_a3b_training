"""Two separate synthetic GPU processes: FP32 checkpoint then exact resume."""
import os
from pathlib import Path
import sys
import tempfile

import torch
from tests.unit.test_flash_next_split_adamw_reference import gradients, make
from tools.flash_next_split_adamw_reference import SplitAdamWReference


def save_atomic(data, path):
    fd, temp = tempfile.mkstemp(prefix='.partial-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            torch.save(data, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def snapshot(params, opt):
    return {'weights': [p.detach().cpu().clone() for p in params],
            'optimizer': opt.export_full_state()}


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ('save', 'resume'):
        raise SystemExit('expected save|resume and private directory')
    directory = Path(sys.argv[2])
    if directory.parent != Path('/tmp') or directory.is_symlink() or not directory.is_dir():
        raise ValueError('private local directory required')
    params, groups, options = make('cuda')
    opt = SplitAdamWReference(groups, bucket_bytes=52, options=options)
    if sys.argv[1] == 'save':
        for iteration in range(3):
            gradients(params, iteration)
            opt.step()
        save_atomic(snapshot(params, opt), directory / 'checkpoint.pt')
        gradients(params, 3)
        opt.step()
        save_atomic(snapshot(params, opt), directory / 'expected.pt')
        print('SYNTHETIC_CHECKPOINT_AND_REFERENCE_WRITTEN')
        return
    data = torch.load(directory / 'checkpoint.pt', weights_only=True)
    expected = torch.load(directory / 'expected.pt', weights_only=True)
    for p, weight in zip(params, data['weights'], strict=True):
        p.data.copy_(weight.to('cuda'))
    opt.load_full_state(data['optimizer'])
    gradients(params, 3)
    opt.step()
    actual = snapshot(params, opt)
    if not all(torch.equal(x, y) for x, y in zip(actual['weights'], expected['weights'], strict=True)):
        raise AssertionError('restored BF16 weight mismatch')
    for ga, gb in zip(actual['optimizer'], expected['optimizer'], strict=True):
        for a, b in zip(ga, gb, strict=True):
            if set(a) != set(b) or not all(torch.equal(a[k], b[k]) for k in a):
                raise AssertionError('restored FP32 optimizer state mismatch')
    print('SYNTHETIC_FRESH_PROCESS_RESUME_EXACT')


if __name__ == '__main__':
    main()
