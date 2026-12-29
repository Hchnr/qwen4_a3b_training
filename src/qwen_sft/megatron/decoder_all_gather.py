"""Select an NCCL communicator for decoder AllGather without changing its shard mesh."""

import os

import torch
from torch import distributed as dist
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_collectives import DefaultAllGather


class _DecoderAllGather(DefaultAllGather):
    def __init__(self, shard_group, all_gather_group):
        self.shard_group = shard_group
        self.all_gather_group = all_gather_group

    def __call__(self, output_tensor, input_tensor, group, async_op=False):
        if group is not self.shard_group:
            raise RuntimeError("Unexpected decoder AllGather shard group")
        return super().__call__(output_tensor, input_tensor, self.all_gather_group, async_op)


def install_decoder_all_gather(layers, shard_group, max_ctas):
    """Install an AllGather-only group, using NCCL's default tuning when max_ctas is zero."""
    if os.environ.get("NCCL_LAUNCH_ORDER_IMPLICIT") != "1":
        raise RuntimeError("Set NCCL_LAUNCH_ORDER_IMPLICIT=1 before initializing NCCL communicators")
    if (os.environ.get("LOCAL_WORLD_SIZE") != "8" or dist.get_world_size() != 8
            or shard_group.size() != 8 or dist.get_backend(shard_group) != "nccl"):
        raise ValueError("Decoder AllGather CTA control requires one node with DP8 NCCL")
    for layer in layers:
        if not isinstance(layer, FSDPModule) or not callable(getattr(layer, "set_custom_all_gather", None)):
            raise RuntimeError("Decoder AllGather CTA control requires separate native FSDP2 layer owners")
        groups = layer._get_fsdp_state()._fsdp_param_groups
        if (len(groups) != 1 or groups[0].mesh_info.shard_process_group is not shard_group
                or type(groups[0]._all_gather_comm) is not DefaultAllGather):
            raise RuntimeError("Expected one native decoder AllGather on the original FSDP2 shard group")

    device = torch.device("cuda", torch.cuda.current_device())
    original = shard_group._get_backend(device).options
    options = dist.ProcessGroupNCCL.Options(is_high_priority_stream=original.is_high_priority_stream)
    options._timeout = original._timeout
    if not hasattr(options, "config") or not hasattr(options.config, "max_ctas"):
        raise RuntimeError("Decoder AllGather CTA control requires NCCL max_ctas communicator options")
    if max_ctas:
        options.config.max_ctas = max_ctas
    ranks = dist.get_process_group_ranks(shard_group)
    all_gather_group = dist.new_group(
        ranks=ranks, backend="nccl", timeout=original._timeout, pg_options=options,
        group_desc="qwen35_decoder_all_gather",
    )
    if (all_gather_group is shard_group or all_gather_group.rank() != shard_group.rank()
            or dist.get_process_group_ranks(all_gather_group) != ranks):
        raise RuntimeError("Decoder AllGather group must preserve the original FSDP2 rank order")
    comm = _DecoderAllGather(shard_group, all_gather_group)
    for layer in layers:
        layer.set_custom_all_gather(comm)
