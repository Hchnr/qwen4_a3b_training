"""Limit NCCL CTAs only for the pinned BF16 FSDP2 decoder ReduceScatter."""

from contextlib import ExitStack, contextmanager
import json
import os

import torch
from torch import distributed as dist
from torch.distributed.fsdp._fully_shard._fsdp_collectives import DefaultReduceScatter


_failed_groups = []


class _DecoderReduceOrder:
    def __init__(self, sizes):
        self.sizes = tuple(sizes)
        self.ordinal = 0
        self.launches = [0] * len(sizes)

    def check(self, owner):
        expected = len(self.sizes) - 1 - self.ordinal % len(self.sizes)
        if owner != expected:
            raise RuntimeError(f"Decoder ReduceScatter order changed at call {self.ordinal}, owner {owner}")

    def record(self, owner):
        self.launches[owner] += 1
        self.ordinal += 1

    def check_drained(self):
        if not self.ordinal or self.ordinal % len(self.sizes):
            raise RuntimeError("Decoder ReduceScatter stopped outside a complete backward pass")


class _DecoderReduceScatter(DefaultReduceScatter):
    def __init__(self, owner, order, shard_group, reduce_group):
        self.owner = owner
        self.order = order
        self.shard_group = shard_group
        self.reduce_group = reduce_group
        self.world_size = shard_group.size()

    def __call__(self, output_tensor, input_tensor, group, op, async_op=False):
        self.order.check(self.owner)
        if op not in (dist.ReduceOp.AVG, dist.ReduceOp.SUM):
            raise RuntimeError("Decoder BF16 ReduceScatter requires native AVG or SUM")
        if (group is not self.shard_group or async_op
                or output_tensor.ndim != 1 or input_tensor.ndim != 1
                or output_tensor.dtype != torch.bfloat16 or input_tensor.dtype != output_tensor.dtype
                or output_tensor.device != input_tensor.device
                or not output_tensor.is_contiguous() or not input_tensor.is_contiguous()
                or input_tensor.numel() != self.order.sizes[self.owner]
                or input_tensor.numel() != self.world_size * output_tensor.numel()):
            raise RuntimeError("Unexpected native BF16 decoder ReduceScatter group or payload")
        # Preserve FSDP's stream, reduction op (AVG or SUM), and
        # post-reduction scaling. The default synchronous call waits the work
        # on the caller stream, allowing FSDP to record its usual completion event.
        result = super().__call__(output_tensor, input_tensor, self.reduce_group, op, async_op)
        self.order.record(self.owner)
        return result


@contextmanager
def _install_decoder_reduce_scatter(layers, groups, order, shard_group, reduce_group):
    with ExitStack() as stack:
        for owner, (layer, group) in enumerate(zip(layers, groups, strict=True)):
            original = group._reduce_scatter_comm
            if (type(original) is not DefaultReduceScatter
                    or group._reduce_scatter_process_group is not shard_group
                    or group.unshard_async_op):
                raise RuntimeError("Expected native ReduceScatter on the ordinary decoder shard group")
            layer.set_custom_reduce_scatter(_DecoderReduceScatter(owner, order, shard_group, reduce_group))
            stack.callback(layer.set_custom_reduce_scatter, original)
        yield


def _new_capped_reduce_group(shard_group, device, max_ctas):
    ranks = dist.get_process_group_ranks(shard_group)
    original = shard_group._get_backend(device).options
    options = dist.ProcessGroupNCCL.Options(is_high_priority_stream=original.is_high_priority_stream)
    options.config.max_ctas = max_ctas
    return dist.new_group(
        ranks=ranks, backend="nccl", timeout=original._timeout, pg_options=options,
        group_desc="qwen35_decoder_reduce_scatter",
    )


@contextmanager
def decoder_reduce_scatter(layers, groups, sizes, shard_group, device, max_ctas):
    # This context is nested inside the registered CE AllGather lifetime.
    # All eight ranks create/warm the RS group after the AG group and retire
    # it before the AG slabs are deregistered.
    if (os.environ.get("NCCL_LAUNCH_ORDER_IMPLICIT") != "1"
            or any(os.environ.get(name) for name in (
                "NCCL_MIN_CTAS", "NCCL_MAX_CTAS", "NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS",
            ))
            or type(max_ctas) is not int or max_ctas not in (12, 16)
            or len(layers) != 64 or len(groups) != len(layers) or len(sizes) != len(layers)
            or shard_group.size() != 8 or dist.get_backend(shard_group) != "nccl"):
        raise RuntimeError("Decoder ReduceScatter requires pinned CE ordering and a communicator-local CTA cap")

    ranks = dist.get_process_group_ranks(shard_group)
    reduce_group = _new_capped_reduce_group(shard_group, device, max_ctas)
    order = _DecoderReduceOrder(sizes)
    try:
        if (reduce_group is shard_group or reduce_group.rank() != shard_group.rank()
                or dist.get_process_group_ranks(reduce_group) != ranks):
            raise RuntimeError("Decoder ReduceScatter group changed shard rank order")
        # Eagerly synchronize communicator creation before entering the
        # training stream schedule, where RS and CE AG launches interleave.
        dist.barrier(group=reduce_group, device_ids=[device.index])
        with _install_decoder_reduce_scatter(layers, groups, order, shard_group, reduce_group):
            yield
        order.check_drained()
        torch.cuda.synchronize(device)
        dist.barrier(group=reduce_group, device_ids=[device.index])
        dist.destroy_process_group(reduce_group)
    except BaseException:
        # Rank-asymmetric errors must reach the launcher, without issuing
        # a collective or tearing down an in-flight communicator here.
        _failed_groups.append(reduce_group)
        raise
    print("decoder_reduce_scatter " + json.dumps({
        "rank": dist.get_rank(), "max_ctas": max_ctas, "owner_launches": order.launches,
    }), flush=True)
