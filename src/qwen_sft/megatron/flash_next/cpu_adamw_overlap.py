"""Experimental double-buffered CPU AdamW bucket executor.

Not wired into the training optimizer. The caller must establish global gradient
validity/clipping, synchronize all gradient-producing streams with the current
stream, and poison the whole optimizer on any error. Each parameter is updated
at most once; this module does not implement distributed commit or checkpointing.
"""

from dataclasses import dataclass
from contextlib import nullcontext
import torch
from qwen_sft.megatron.fsdp_optimizer import _transfer
from .adamw_nvtx import AdamWAnnotations


@dataclass(frozen=True)
class Shard:
    weight: torch.Tensor
    grad: torch.Tensor
    master: torch.Tensor


@dataclass(frozen=True)
class Bucket:
    group: int
    shards: tuple[Shard, ...]

    @property
    def elements(self):
        return sum(shard.grad.numel() for shard in self.shards)


def _nonoverlapping(tensors, description):
    regions = []
    for tensor in tensors:
        if not tensor.numel():
            continue
        start = tensor.untyped_storage().data_ptr() + tensor.storage_offset() * tensor.element_size()
        regions.append((str(tensor.device), start, start + tensor.numel() * tensor.element_size()))
    regions.sort()
    for left, right in zip(regions, regions[1:]):
        if left[0] == right[0] and left[2] > right[1]:
            raise ValueError(f'overlapping {description} storage')


def _validate(optimizer, buckets, staging):
    if len(staging) != 2:
        raise ValueError('exactly two staging buffers are required')
    if not buckets:
        return None
    if type(optimizer) is not torch.optim.AdamW or any(
        group.get('differentiable', False) or group.get('capturable', False)
        for group in optimizer.param_groups
    ):
        raise ValueError('overlap requires ordinary PyTorch CPU AdamW')
    if not all(t.device.type == 'cpu' and t.dtype == torch.float32 and t.is_contiguous()
               and t.is_pinned() and t.ndim == 1 for t in staging):
        raise ValueError('staging buffers must be contiguous pinned CPU FP32 vectors')
    _nonoverlapping(staging, 'staging')
    owners = {}
    for group_index, group in enumerate(optimizer.param_groups):
        for master in group['params']:
            if id(master) in owners:
                raise ValueError('master appears in multiple optimizer groups')
            owners[id(master)] = group_index
    seen = set()
    weights, masters, gradients = [], [], []
    device = None
    for index, bucket in enumerate(buckets):
        if not 0 <= bucket.group < len(optimizer.param_groups) or not bucket.shards:
            raise ValueError('invalid or empty bucket')
        if bucket.elements > staging[index % 2].numel():
            raise ValueError('bucket exceeds its staging buffer')
        for shard in bucket.shards:
            weight, grad, master = shard.weight, shard.grad, shard.master
            if (weight.device.type != 'cuda' or grad.device != weight.device
                    or weight.dtype != torch.bfloat16 or grad.dtype != torch.float32
                    or master.device.type != 'cpu' or master.dtype != torch.float32
                    or not master.is_pinned() or master.grad is not None
                    or weight.shape != grad.shape or weight.shape != master.shape
                    or not all(x.is_contiguous() for x in (weight, grad, master))):
                raise ValueError('expected matching contiguous BF16 CUDA weights, FP32 CUDA gradients and pinned CPU masters')
            if device is None:
                device = weight.device
            if device != weight.device:
                raise ValueError('one CUDA device per optimizer process is required')
            if id(master) in seen or owners.get(id(master)) != bucket.group:
                raise ValueError('master is duplicated or in the wrong optimizer group')
            seen.add(id(master))
            weights.append(weight)
            masters.append(master)
            gradients.append(grad)
    _nonoverlapping(weights + gradients, 'CUDA weight/gradient')
    _nonoverlapping(masters + list(staging), 'CPU master/staging')
    return device


class _CudaRuntime:
    def __init__(self, device):
        self.device = device
        self.d2h = torch.cuda.Stream(device=device)
        self.h2d = torch.cuda.Stream(device=device)
        producer = torch.cuda.current_stream(device)
        self.d2h.wait_stream(producer)
        self.h2d.wait_stream(producer)

    def copy_to_cpu(self, bucket, staging):
        with torch.cuda.stream(self.d2h):
            offset = 0
            for shard in bucket.shards:
                count = shard.grad.numel()
                _transfer(staging[offset:offset + count].view(shard.grad.shape), shard.grad)
                offset += count
            event = torch.cuda.Event()
            event.record(self.d2h)
            return event

    def wait_copy_to_cpu(self, event):
        event.synchronize()

    def copy_to_device(self, bucket):
        with torch.cuda.stream(self.h2d):
            for shard in bucket.shards:
                _transfer(shard.weight, shard.master)

    def finish(self):
        # Host synchronization gives every subsequent FSDP/consumer stream
        # visibility and keeps pinned buffers and masters alive until DMA ends.
        error = None
        for name, stream in (('d2h_stream_drain', self.d2h), ('h2d_stream_drain', self.h2d)):
            try:
                annotations = getattr(self, 'annotations', None)
                with annotations.span(name) if annotations is not None else nullcontext():
                    stream.synchronize()
            except Exception as exc:
                if error is None:
                    error = exc
        if error is not None:
            raise error


def _execute(optimizer, buckets, staging, runtime, progress=None, annotations=None):
    """Schedule one in-flight D2H plus CPU AdamW and ordered async H2D."""
    if not buckets:
        return
    annotations = annotations if annotations is not None else AdamWAnnotations(environ={})
    groups = optimizer.param_groups
    original_params = [group['params'] for group in groups]
    for group in groups:
        group['params'] = []
    try:
        with annotations.span('d2h_enqueue', group=buckets[0].group, bucket=0):
            event = runtime.copy_to_cpu(buckets[0], staging[0])
        for index, bucket in enumerate(buckets):
            with annotations.span('d2h_wait', group=bucket.group, bucket=index):
                runtime.wait_copy_to_cpu(event)
            if index + 1 < len(buckets):
                with annotations.span('d2h_enqueue', group=buckets[index + 1].group, bucket=index + 1):
                    event = runtime.copy_to_cpu(buckets[index + 1], staging[(index + 1) % 2])
            offset = 0
            for shard in bucket.shards:
                count = shard.grad.numel()
                shard.master.grad = staging[index % 2][offset:offset + count].view(shard.grad.shape)
                offset += count
            groups[bucket.group]['params'] = [shard.master for shard in bucket.shards]
            try:
                with annotations.span('cpu_adam', group=bucket.group, bucket=index):
                    optimizer.step()
            finally:
                groups[bucket.group]['params'] = []
                for shard in bucket.shards:
                    shard.master.grad = None
            with annotations.span('h2d_enqueue', group=bucket.group, bucket=index):
                runtime.copy_to_device(bucket)
            if progress is not None:
                progress(bucket)
    finally:
        # Even on CPU failure an outstanding DMA can still access inputs.
        # A failed synchronization is propagated; the caller must poison state.
        try:
            with annotations.span('transfer_streams_final_drain'):
                runtime.finish()
        finally:
            for group, params in zip(groups, original_params, strict=True):
                group['params'] = params
            for bucket in buckets:
                for shard in bucket.shards:
                    shard.master.grad = None


@torch.no_grad()
def overlap_bucket_updates(optimizer, buckets, staging):
    """Run an already-validated, globally clipped update; experimental only.

    Callers own allocation and distributed preflight. The two pinned staging
    buffers, pinned FP32 masters and all CUDA shards must remain valid until
    this function returns. The current stream must depend on every stream that
    produced or reduced the gradients. This call is not rollback-capable.
    """
    device = _validate(optimizer, buckets, staging)
    if device is not None:
        _execute(optimizer, buckets, staging, _CudaRuntime(device))
