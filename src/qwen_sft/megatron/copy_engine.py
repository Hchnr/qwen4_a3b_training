"""Opt in a single DP8 FSDP mesh to in-place NCCL symmetric-memory all-gathers."""

import os

import torch
import torch.distributed as dist
from torch.distributed import _symmetric_memory as symm_mem
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_api import AllGather


def configure_copy_engine_process() -> None:
    """Set the CTA policy in the torchrun child, before the first communicator."""
    if os.environ.get("LOCAL_WORLD_SIZE") != "8" or os.environ.get("WORLD_SIZE") != "8":
        raise ValueError("Copy-engine all-gather requires one torchrun node with eight local ranks")
    if dist.is_initialized():
        raise RuntimeError("Copy-engine policy must be selected before initializing distributed training")
    if not all(callable(func) for func in (
        getattr(FSDPModule, "set_custom_all_gather", None), getattr(symm_mem, "set_backend", None),
        getattr(symm_mem, "get_mem_pool", None), getattr(symm_mem, "rendezvous", None),
        getattr(torch.cuda, "use_mem_pool", None),
    )):
        raise RuntimeError("Copy-engine all-gather requires FSDP2 custom collectives and NCCL symmetric MemPool support")
    if os.environ.setdefault("NCCL_CTA_POLICY", "2") not in {"2", "ZERO"}:
        raise ValueError("Copy-engine all-gather requires NCCL_CTA_POLICY=2 (ZERO)")


class CopyEngineAllGather(AllGather):
    """Follow FSDP copy-in on its native streams and register only the full output."""

    def __init__(self, group, device):
        if os.environ.get("NCCL_CTA_POLICY") not in {"2", "ZERO"}:
            raise RuntimeError("Set NCCL_CTA_POLICY=2 before creating the NCCL process group")
        if (os.environ.get("LOCAL_WORLD_SIZE") != "8" or dist.get_world_size() != 8 or group.size() != 8
                or not isinstance(group._get_backend(device), dist.ProcessGroupNCCL)):
            raise ValueError("Copy-engine all-gather requires one local DP8 NCCL process group")
        self.group = group
        self.rank = group.rank()
        self.device = device
        # The NCCL symmetric allocator needs this group's CUDA communicator installed before rendezvous.
        symm_mem.set_backend("NCCL")
        dist.barrier(group=group, device_ids=[device.index])
        self.pool = symm_mem.get_mem_pool(device)

    def allocate(self, size, *, dtype, device):
        if device != self.device:
            raise RuntimeError(f"Unexpected copy-engine allocation device {device} for {self.device}")
        with torch.cuda.use_mem_pool(self.pool, device=device):
            return torch.empty(size, dtype=dtype, device=device)

    def __call__(self, output_tensor, input_tensor, group, async_op=False):
        # Pinned FSDP copies the input shards directly into this rank's section of the flat output.
        # An out-of-place input would require its own symmetric allocation and registration.
        count = input_tensor.numel()
        if (group is not self.group or input_tensor.dtype != output_tensor.dtype
                or input_tensor.device != output_tensor.device or output_tensor.device != self.device
                or input_tensor.ndim != 1 or output_tensor.ndim != 1
                or not input_tensor.is_contiguous() or not output_tensor.is_contiguous()
                or output_tensor.numel() != count * group.size()
                or input_tensor.data_ptr() != output_tensor.data_ptr() + self.rank * count * input_tensor.element_size()):
            raise RuntimeError("Copy-engine all-gather requires the contiguous, in-place input slice for its DP rank")
        symm_mem.rendezvous(output_tensor, group=self.group.group_name)
        return dist.all_gather_into_tensor(output_tensor, input_tensor, group=group, async_op=async_op)


def install_copy_engine_all_gather(model, group) -> None:
    """Share the symmetric pool only between the direct language decoder FSDP owners."""
    units = tuple(model.language_model.decoder.layers)
    if not units:
        raise RuntimeError("Copy-engine all-gather requires language decoder layers")
    for unit in units:
        if not isinstance(unit, FSDPModule):
            raise RuntimeError("Copy-engine all-gather requires separately sharded language decoder layers")
        param_groups = unit._get_fsdp_state()._fsdp_param_groups
        if len(param_groups) != 1 or param_groups[0].mesh_info.shard_process_group is not group:
            raise RuntimeError("Copy-engine all-gather requires a common FSDP shard process group")
    comm = CopyEngineAllGather(group, torch.device("cuda", torch.cuda.current_device()))
    for unit in units:
        unit.set_custom_all_gather(comm)
