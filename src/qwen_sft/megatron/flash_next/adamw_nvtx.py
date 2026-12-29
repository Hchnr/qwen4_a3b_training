"""Opt-in host NVTX scopes for diagnosing one rank's bucketed CPU AdamW.

Scopes mark Python enqueue/wait/update calls, not completed GPU durations.
They do not add CUDA synchronization or alter optimizer/math behavior.
"""
from contextlib import nullcontext
import os
import re


class AdamWAnnotations:
    def __init__(self, *, environ=None, factory=None):
        env = os.environ if environ is None else environ
        mode = env.get('QWEN_FLASH_ADAMW_NVTX', '0')
        if mode not in ('0', '1'):
            raise ValueError('QWEN_FLASH_ADAMW_NVTX must be 0 or 1')
        self.enabled = False
        self.factory = factory
        if mode == '1':
            target, rank = env.get('QWEN_FLASH_ADAMW_NVTX_RANK'), env.get('RANK')
            if not isinstance(target, str) or not re.fullmatch(r'0|[1-9][0-9]*', target):
                raise ValueError('QWEN_FLASH_ADAMW_NVTX_RANK must be a nonnegative integer')
            if not isinstance(rank, str) or not re.fullmatch(r'0|[1-9][0-9]*', rank):
                raise ValueError('torchrun RANK required for AdamW NVTX')
            self.enabled = int(rank) == int(target)
            if self.enabled and self.factory is None:
                from torch.cuda.nvtx import range as nvtx_range
                self.factory = nvtx_range

    def span(self, phase, *, group=None, bucket=None):
        if not self.enabled:
            return nullcontext()
        label = 'flash.adamw.' + phase
        if group is not None:
            label += f' group={group}'
        if bucket is not None:
            label += f' bucket={bucket}'
        return self.factory(label)
