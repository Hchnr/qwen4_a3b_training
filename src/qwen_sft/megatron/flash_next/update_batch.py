"""Prepare an optimizer update and its global loss denominators.

The queue only stages data in the existing transactional loader. The training
callback remains responsible for committing after a successful optimizer step.
"""

from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class LossCounts:
    ce: int
    mtp: int
    qsa: tuple[int, ...]


def batch_loss_counts(batch, *, trunk_qsa_layers=12, block_size=4):
    """Count supervised tokens and QSA queries from actual document boundaries."""
    if type(trunk_qsa_layers) is not int or trunk_qsa_layers < 1:
        raise ValueError('trunk_qsa_layers must be a positive integer')
    if type(block_size) is not int or block_size < 1:
        raise ValueError('block_size must be a positive integer')
    ids, mask = batch.input_ids, batch.loss_mask
    if ids.ndim != 2 or ids.shape[0] != 1 or mask.shape != ids.shape:
        raise ValueError('expected one physical sequence and matching loss mask')
    if ids.device.type != 'cpu' or mask.device.type != 'cpu':
        raise ValueError('update batches must be staged on CPU')
    physical = batch.lengths.physical
    if type(physical) is not int or not 0 <= physical <= ids.shape[1]:
        raise ValueError('invalid real sequence length')
    segments = tuple(batch.segment_lengths)
    if not segments:
        segments = tuple(n for n in (physical, ids.shape[1] - physical) if n)
    if any(type(n) is not int or n <= 0 for n in segments) or sum(segments) != ids.shape[1]:
        raise ValueError('segments must cover the physical sequence')
    if not bool(((mask == 0) | (mask == 1)).all()):
        raise ValueError('loss mask must be binary')
    if bool(mask[0, physical:].any()):
        raise ValueError('padding cannot contain supervised tokens')
    real_segments, offset = [], 0
    for length in segments:
        end = offset + length
        if offset < physical < end:
            raise ValueError('real sequence ends inside a segment')
        if end <= physical:
            real_segments.append((offset, length))
        offset = end
    if physical and (not real_segments or sum(n for _, n in real_segments) != physical):
        raise ValueError('segments do not cover real sequence')
    ce = int(mask.sum().item())
    mtp = sum(int(mask[0, start + 1:start + length].sum().item()) for start, length in real_segments)
    trunk = sum(max(0, length - block_size + 1) for _, length in real_segments)
    mtp_kl = sum(max(0, length - block_size) for _, length in real_segments)
    return LossCounts(ce, mtp, (trunk,) * trunk_qsa_layers + (mtp_kl,))


class UpdateBatchBuffer:
    """Stage exactly GA batches and expose one at a time to Megatron.

    All ranks reduce counts and error flags on the ordinary DP group. A failed
    staging operation aborts the loader and raises on every participating rank.
    The owner must call ``finish_update`` only after its normal commit callback.
    """

    def __init__(self, loader, *, accumulation, dp_group, reduction_device, trunk_qsa_layers=12, block_size=4,
                 require_dense_qsa_shortcut=False):
        if type(accumulation) is not int or accumulation < 1:
            raise ValueError('accumulation must be positive')
        if loader.grad_accumulation != accumulation:
            raise ValueError('loader accumulation differs from configured accumulation')
        if type(require_dense_qsa_shortcut) is not bool:
            raise ValueError('QSA shortcut preflight must be boolean')
        if require_dense_qsa_shortcut and block_size != 4:
            raise ValueError('QSA shortcut diagnostic requires the pinned block size')
        if (require_dense_qsa_shortcut and dist.is_initialized()
                and (dp_group is None or dist.get_world_size(dp_group) != dist.get_world_size())):
            raise ValueError('QSA shortcut preflight must include all WORLD ranks')
        self.loader, self.accumulation, self.dp_group = loader, accumulation, dp_group
        self.device = torch.device(reduction_device)
        self.trunk_qsa_layers, self.block_size = trunk_qsa_layers, block_size
        self.require_dense_qsa_shortcut = require_dense_qsa_shortcut
        self.batches = ()
        self.cursor = 0
        self.global_counts = None
        self.start_iteration = None

    def begin_update(self):
        if self.global_counts is not None or self.batches:
            raise RuntimeError('previous update has not finished')
        error = None
        batches, counts = [], []
        try:
            if self.loader.pending:
                raise RuntimeError('loader already has pending batches')
            for _ in range(self.accumulation):
                batch = next(self.loader)
                if (batch.pixel_values.numel() == 0 or batch.image_grid_thw.numel() == 0
                        or batch.image_grid_thw.ndim != 2 or batch.image_grid_thw.shape[1] != 3
                        or not bool((batch.image_grid_thw > 0).all())):
                    raise ValueError('each training microbatch must contain image inputs')
                batches.append(batch)
                counts.append(batch_loss_counts(batch, trunk_qsa_layers=self.trunk_qsa_layers,
                                                block_size=self.block_size))
                if self.require_dense_qsa_shortcut:
                    physical = batch.lengths.physical
                    total = batch.input_ids.shape[1]
                    segments = tuple(batch.segment_lengths) or tuple(n for n in (physical, total - physical) if n)
                    # The existing count/error all-reduce below propagates any
                    # failing rank to the entire WORLD group before forward.
                    if not segments or any(n // 4 > 512 for n in segments):
                        raise ValueError('physical segment exceeds strict packed QSA budget')
        except Exception as exc:
            error = exc
        vector = torch.zeros(3 + self.trunk_qsa_layers + 1, dtype=torch.int64, device=self.device)
        vector[0] = int(error is not None)
        if error is None:
            for count in counts:
                vector[1:] += torch.tensor((count.ce, count.mtp, *count.qsa), dtype=torch.int64, device=self.device)
        if dist.is_initialized():
            dist.all_reduce(vector, op=dist.ReduceOp.SUM, group=self.dp_group)
        values = vector.cpu().tolist()
        if values[0] or values[1] == 0:
            self.loader.abort()
            raise RuntimeError('update staging failed or has no global supervised tokens') from error
        self.batches = tuple(batches)
        self.cursor = 0
        self.global_counts = LossCounts(values[1], values[2], tuple(values[3:]))
        self.start_iteration = self.loader.iteration
        return self.global_counts

    def __iter__(self):
        return self

    def __next__(self):
        if self.global_counts is None:
            raise RuntimeError('begin_update must run before consuming a batch')
        if self.cursor == len(self.batches):
            raise RuntimeError('all staged batches have already been consumed')
        batch = self.batches[self.cursor]
        self.cursor += 1
        return batch

    def finish_update(self):
        if self.global_counts is None or self.cursor != self.accumulation:
            raise RuntimeError('all staged batches must be consumed before finishing')
        if self.loader.pending or self.loader.iteration != self.start_iteration + 1:
            raise RuntimeError('loader update must be committed before finishing')
        self.batches, self.cursor, self.global_counts = (), 0, None
        self.start_iteration = None

    def save_state(self):
        """Expose the committed loader state to Megatron checkpointing."""
        if self.global_counts is not None or self.batches:
            raise RuntimeError('cannot save state during a staged update')
        return self.loader.save_state()

    def restore_state(self, state):
        """Restore the loader before the next update is staged."""
        if self.global_counts is not None or self.batches:
            raise RuntimeError('cannot restore state during a staged update')
        return self.loader.restore_state(state)
