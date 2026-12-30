"""Offline reference for lossless split-master AdamW; not wired to training.

Persistent master bits are the rounded BF16 parameter, uint16 low bits and a
packed tie bit.  FP32 master tensors exist only during one bucket update.  This
research implementation deliberately uses CPU numpy temporaries; it is neither
a bounded-memory implementation nor suitable for a 180B training launch.
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch

from tools import flash_next_split_master_bits as _split

def _bits(weight):
    if weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        raise ValueError('expected contiguous BF16 model shard')
    return weight.detach().reshape(-1).to('cpu').view(torch.int16).numpy().view(np.uint16).copy()


def _bind(bf, low, tie):
    digest = hashlib.sha256()
    for array in (bf, low, tie):
        digest.update(memoryview(array).cast('B'))
    return digest.digest()


class SplitAdamWReference:
    """Research-only sequential bucket runner with an explicit poison state."""

    def __init__(self, groups, *, bucket_bytes, options):
        if type(bucket_bytes) is not int or bucket_bytes < 4 or bucket_bytes % 4:
            raise ValueError('invalid bucket size')
        self.groups = groups
        self.bucket_bytes = bucket_bytes
        self.options = dict(options)
        self.poisoned = False
        self.state = {}
        seen = set()
        for group in groups:
            for param in group['params']:
                if id(param) in seen or param.numel() * 4 > bucket_bytes:
                    raise ValueError('duplicate or oversized shard')
                seen.add(id(param))
                bf = _bits(param)
                zeros = np.zeros(bf.size, dtype=np.uint16)
                tie = np.zeros((bf.size + 7) // 8, dtype=np.uint8)
                master = _split.decode(bf, zeros, tie, bf.size)
                _split.encode(master)  # finite value / actual RNE contract
                self.state[param] = {'low': zeros, 'tie': tie, 'binding': _bind(bf, zeros, tie),
                                     'step': torch.zeros((), dtype=torch.float32),
                                     'exp_avg': torch.zeros(param.shape, dtype=torch.float32),
                                     'exp_avg_sq': torch.zeros(param.shape, dtype=torch.float32)}

    def _master(self, param):
        state = self.state[param]
        bf = _bits(param)
        if _bind(bf, state['low'], state['tie']) != state['binding']:
            raise ValueError('split master version mismatch')
        master = _split.decode(bf, state['low'], state['tie'], bf.size)
        return torch.from_numpy(master.copy()).reshape(param.shape)

    def _buckets(self, group):
        bucket, size = [], 0
        for param in group['params']:
            if param.grad is None:
                continue
            grad = param.grad
            if grad.dtype != torch.float32 or grad.shape != param.shape or not grad.is_contiguous():
                raise ValueError('invalid FP32 gradient')
            if not bool(torch.isfinite(grad).all()):
                raise ValueError('nonfinite FP32 gradient')
            if bucket and size + param.numel() * 4 > self.bucket_bytes:
                yield bucket
                bucket, size = [], 0
            bucket.append(param)
            size += param.numel() * 4
        if bucket:
            yield bucket

    @torch.no_grad()
    def step(self):
        if self.poisoned:
            raise RuntimeError('partial update requires checkpoint reload')
        # Check every shard before touching any state, including skipped shards.
        for group in self.groups:
            for param in group['params']:
                self._master(param)
            list(self._buckets(group))
        self.poisoned = True
        try:
            for group in self.groups:
                group_options = {**self.options, **{k: v for k, v in group.items() if k != 'params'}}
                for bucket in self._buckets(group):
                    masters = [self._master(param) for param in bucket]
                    opt = torch.optim.AdamW(masters, fused=True, **group_options)
                    for param, master in zip(bucket, masters, strict=True):
                        state = self.state[param]
                        master.grad = param.grad.detach().to('cpu').clone()
                        opt.state[master] = {k: state[k] for k in ('step', 'exp_avg', 'exp_avg_sq')}
                    opt.step()
                    for param, master in zip(bucket, masters, strict=True):
                        fp = master.contiguous().reshape(-1).numpy()
                        bf, low, tie, _ = _split.encode(fp)
                        dest = torch.from_numpy(bf.view(np.int16).copy()).view(torch.bfloat16).reshape(param.shape)
                        param.copy_(dest.to(param.device))
                        actual = _bits(param)
                        if not np.array_equal(actual, bf):
                            raise ValueError('BF16 writeback mismatch')
                        state = self.state[param]
                        state['low'], state['tie'], state['binding'] = low, tie, _bind(actual, low, tie)
            self.poisoned = False
        finally:
            # A failed in-place bucket update is non-transactional; callers must
            # reload a complete prior checkpoint and never continue this object.
            pass

    def export_full_state(self):
        """Return FP32-master state compatible in content with the baseline."""
        if self.poisoned:
            raise RuntimeError('cannot checkpoint a partial update')
        result = []
        for group in self.groups:
            entries = []
            for param in group['params']:
                state = self.state[param]
                if (not bool(torch.isfinite(state['step']).all()) or float(state['step']) < 0
                        or not bool(torch.isfinite(state['exp_avg']).all())
                        or not bool(torch.isfinite(state['exp_avg_sq']).all())):
                    raise ValueError('invalid optimizer state')
                entries.append({'master_param': self._master(param).clone(),
                                **{k: state[k].clone() for k in ('step', 'exp_avg', 'exp_avg_sq')}})
            result.append(entries)
        return result

    @torch.no_grad()
    def load_full_state(self, saved):
        if self.poisoned:
            raise RuntimeError('partial update requires a fresh object')
        self.poisoned = True
        try:
            if len(saved) != len(self.groups):
                raise ValueError('group mismatch')
            for group, items in zip(self.groups, saved, strict=True):
                if len(items) != len(group['params']):
                    raise ValueError('parameter count mismatch')
                for param, item in zip(group['params'], items, strict=True):
                    master = item['master_param']
                    if master.dtype != torch.float32 or master.shape != param.shape or not master.is_contiguous():
                        raise ValueError('master layout mismatch')
                    bf, low, tie, _ = _split.encode(master.reshape(-1).numpy())
                    if not np.array_equal(_bits(param), bf):
                        raise ValueError('model and master checkpoint disagree')
                    state = self.state[param]
                    for key in ('exp_avg', 'exp_avg_sq'):
                        if (item[key].shape != param.shape or item[key].dtype != torch.float32
                                or not bool(torch.isfinite(item[key]).all())):
                            raise ValueError('moment layout mismatch')
                        state[key] = item[key].clone()
                    if (item['step'].shape != torch.Size([]) or item['step'].dtype != torch.float32
                            or not bool(torch.isfinite(item['step']).all()) or float(item['step']) < 0):
                        raise ValueError('step layout mismatch')
                    state['step'] = item['step'].clone()
                    state['low'], state['tie'], state['binding'] = low, tie, _bind(bf, low, tie)
            self.poisoned = False
        finally:
            pass
