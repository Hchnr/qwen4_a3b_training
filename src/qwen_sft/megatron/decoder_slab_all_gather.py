"""Use two registered NCCL receive slabs for the pinned Qwen3.5 decoder FSDP2 owners."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import json
import os
import socket
from unittest.mock import patch

import torch
from torch import distributed as dist
from torch.distributed import _symmetric_memory as symm_mem
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_api import AllGather
from torch.distributed.fsdp._fully_shard._fsdp_collectives import DefaultAllGather
from torch.distributed.fsdp._fully_shard._fsdp_param import ShardedState


_TORCH_VERSION = "2.12.0a0+0291f960b6.nv26.04.48445190"
_NCCL_VERSION = (2, 29, 7)
_failed_registrations = []
# Actual DP8 receive payloads, including normalization and GDN state parameters.
_EXPECTED_BUCKETS = (150_999_040, 67_408_064, 58_724_864)


def configure_decoder_slab_process():
    """Set multi-communicator launch order before Megatron initializes NCCL."""
    if os.environ.get("LOCAL_WORLD_SIZE") != "8" or os.environ.get("WORLD_SIZE") != "8":
        raise ValueError("Decoder slab all-gather requires one torchrun node with eight local ranks")
    if dist.is_initialized():
        raise RuntimeError("Select decoder slab all-gather before initializing distributed training")
    if torch.__version__ != _TORCH_VERSION or tuple(torch.cuda.nccl.version()) != _NCCL_VERSION:
        raise RuntimeError("Decoder slabs require the pinned Torch FSDP2 and NCCL 2.29.7 runtime")
    if os.environ.get("NCCL_CTA_POLICY"):
        raise ValueError("Decoder slabs set zero CTA only on the dedicated all-gather communicator")
    if os.environ.get("NCCL_WIN_ENABLE") == "0":
        raise ValueError("Decoder slabs require NCCL window registration")
    if os.environ.setdefault("NCCL_LAUNCH_ORDER_IMPLICIT", "1") != "1":
        raise ValueError("Decoder slab all-gather requires NCCL_LAUNCH_ORDER_IMPLICIT=1")


@dataclass
class _Lease:
    owner: int
    output: torch.Tensor
    launched: bool = False


@dataclass
class _Slot:
    slab: torch.Tensor
    lease: _Lease | None = None
    reusable_after: torch.Event | None = None


def _slot_capacities(owner_sizes, mixed_slots):
    if mixed_slots:
        if len(owner_sizes) < 2:
            raise RuntimeError("Mixed decoder slots require both mixer and FFN owners")
        # Decoder order is mixer, FFN in each block and reverses in backward.
        return max(owner_sizes[::2]), max(owner_sizes[1::2])
    return (max(owner_sizes),) * 2


class _SlabPool:
    def __init__(self, slabs, owner_sizes, stream, *, mixed_slots=False):
        capacities = _slot_capacities(owner_sizes, mixed_slots)
        if (len(slabs) != 2 or slabs[0].data_ptr() == slabs[1].data_ptr()
                or any(s.ndim != 1 or s.dtype != torch.bfloat16 or s.storage_offset() != 0
                       or not s.is_contiguous() or s.numel() < capacity
                       for s, capacity in zip(slabs, capacities))):
            raise RuntimeError("Expected two independent, contiguous BF16 receive slabs")
        self.slots = [_Slot(slab) for slab in slabs]
        self.owner_sizes = tuple(owner_sizes)
        self.launches = [0] * len(owner_sizes)
        owners = tuple(range(len(owner_sizes)))
        self.order = owners + owners[::-1]
        self.stream = stream
        self.ordinal = 0
        self.pending = None
        self.mixed_slots = mixed_slots

    def allocate(self, owner, size, dtype, device):
        if owner != self.order[self.ordinal % len(self.order)]:
            raise RuntimeError(f"Decoder slab order changed at all-gather {self.ordinal}, owner {owner}")
        slot_index = owner if self.mixed_slots else self.ordinal
        slot = self.slots[slot_index % 2]
        if slot.lease is not None or self.pending is not None:
            raise RuntimeError(f"Decoder slab lease overflow at all-gather {self.ordinal}")
        if tuple(size) != (self.owner_sizes[owner],) or dtype != slot.slab.dtype or device != slot.slab.device:
            raise RuntimeError(f"Decoder slab payload changed for owner {owner}")
        if slot.reusable_after is not None:
            self.stream().wait_event(slot.reusable_after)
            slot.reusable_after = None
        view = slot.slab.narrow(0, 0, size[0])
        slot.lease = _Lease(owner, view)
        self.pending = slot.lease
        self.ordinal += 1
        return view

    def launch(self, owner, output):
        lease = self.pending
        if (lease is None or lease.owner != owner or lease.output.data_ptr() != output.data_ptr()
                or lease.output.shape != output.shape or lease.launched):
            raise RuntimeError("Unexpected decoder all-gather output or stale lease")
        # The native copy-in op may return a new Python wrapper over the same storage.
        # The object passed to __call__ is the one retained in native AllGatherResult.
        lease.output = output
        lease.launched = True
        self.pending = None
        self.launches[owner] += 1

    def consume(self, owner, output):
        for slot in self.slots:
            lease = slot.lease
            if lease is not None and lease.owner == owner and lease.output is output and lease.launched:
                slot.reusable_after = self.stream().record_event()
                slot.lease = None
                return
        raise RuntimeError(f"Unknown or already released decoder slab result for owner {owner}")

    def check_drained(self):
        if self.pending is not None or any(slot.lease is not None for slot in self.slots):
            raise RuntimeError("Decoder slab leases still outstanding at FSDP2 teardown")
        if self.ordinal % len(self.order):
            raise RuntimeError("Decoder slab teardown outside a complete forward/backward cycle")


class _DecoderSlabAllGather(AllGather):
    def __init__(self, pool, owner, shard_group, ag_group):
        self.pool = pool
        self.owner = owner
        self.shard_group = shard_group
        self.ag_group = ag_group
        self.rank = shard_group.rank()
        self.world_size = shard_group.size()

    def allocate(self, size, *, dtype, device):
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Decoder slab leases cannot be acquired during CUDA graph capture")
        return self.pool.allocate(self.owner, size, dtype, device)

    def __call__(self, output_tensor, input_tensor, group, async_op=False):
        if (group is not self.shard_group or output_tensor.ndim != 1 or input_tensor.ndim != 1
                or output_tensor.dtype != torch.bfloat16 or input_tensor.dtype != output_tensor.dtype
                or input_tensor.device != output_tensor.device or not output_tensor.is_contiguous()
                or not input_tensor.is_contiguous() or output_tensor.storage_offset() != 0
                or output_tensor.numel() != self.world_size * input_tensor.numel()
                or input_tensor.data_ptr() != output_tensor.data_ptr()
                + self.rank * input_tensor.numel() * input_tensor.element_size()):
            raise RuntimeError("Decoder slabs require native in-place all-gather copy-in")
        self.pool.launch(self.owner, output_tensor)
        return dist.all_gather_into_tensor(output_tensor, input_tensor, group=self.ag_group, async_op=async_op)


def _after_native_consumer(native, fsdp_group, pool, owner):
    def finish(*args, **kwargs):
        result = fsdp_group._all_gather_result
        value = native(*args, **kwargs)
        if result is not None:
            if fsdp_group._all_gather_result is not None:
                raise RuntimeError("Native FSDP consumer kept a decoder slab result")
            pool.consume(owner, result.all_gather_output)
        return value

    return finish


def _attach_owner(stack, layer, fsdp_group, comm):
    for name in ("wait_for_unshard", "finalize_backward"):
        consumer = _after_native_consumer(getattr(fsdp_group, name), fsdp_group, comm.pool, comm.owner)
        stack.enter_context(patch.object(fsdp_group, name, consumer))
    previous = fsdp_group._all_gather_comm
    layer.set_custom_all_gather(comm)
    stack.callback(layer.set_custom_all_gather, previous)


def _owner_layout(layer, shard_group):
    if not isinstance(layer, FSDPModule):
        raise RuntimeError("Decoder slab all-gather needs separately sharded decoder units")
    groups = layer._get_fsdp_state()._fsdp_param_groups
    if len(groups) != 1:
        raise RuntimeError("Decoder slab all-gather needs one FSDP group per decoder unit")
    group = groups[0]
    if (group.mesh_info.shard_process_group is not shard_group or type(group._all_gather_comm) is not DefaultAllGather
            or group._use_post_forward_mesh or not group._reshard_after_forward
            or group._all_gather_result is not None or not group.fsdp_params
            or any(isinstance(child, FSDPModule) for child in layer.modules() if child is not layer)):
        raise RuntimeError("Decoder slabs require ordinary native, resharding FSDP2 owners without nested units")
    layout = []
    for param in group.fsdp_params:
        shard = param._sharded_param_data
        if (param.sharded_state != ShardedState.SHARDED or param.fsdp_placement.dim != 0 or param.offload_to_cpu
                or hasattr(param._sharded_local_tensor, "fsdp_pre_all_gather")
                or hasattr(param._sharded_local_tensor, "fsdp_post_all_gather")
                or (group.mp_policy.param_dtype or shard.dtype) != torch.bfloat16
                or not shard.is_cuda or not shard.is_contiguous()):
            raise RuntimeError("Decoder slabs require native contiguous dim-0 BF16 gather inputs")
        layout.append((tuple(param._orig_size), shard.numel()))
    return group, tuple(layout)



def _close_decoder_slabs(pool, groups, slabs, windows, ag_group, device):
    pool.check_drained()
    if any(group._all_gather_result is not None for group in groups):
        raise RuntimeError("Native FSDP still owns a decoder slab result at teardown")
    torch.cuda.synchronize(device)
    dist.barrier(group=ag_group, device_ids=[device.index])

    slab_ptrs = {slab.data_ptr() for slab in slabs}
    for group in groups:
        # Native forward prefetch may still retain an already-consumed result
        # in its shared comm context solely to delay freeing the allocation.
        state = group.comm_ctx.all_gather_state
        if state is not None and state.all_gather_result.all_gather_output.data_ptr() in slab_ptrs:
            group.comm_ctx.all_gather_state = None

    # Dropping both the tensors and handles deregisters the NCCL windows.
    # The communicator must still be valid and all ranks must have stopped
    # reading and writing these windows.
    pool.slots.clear()
    windows.clear()
    slabs.clear()
    dist.barrier(group=ag_group, device_ids=[device.index])
    dist.destroy_process_group(ag_group)


@contextmanager
def decoder_slab_all_gather(layers, shard_group, *, mixed_slots=False, reduce_scatter_max_ctas=None):
    """Keep registration and copy-out leases alive across the native training call."""
    if (os.environ.get("NCCL_LAUNCH_ORDER_IMPLICIT") != "1"
            or dist.get_world_size() != 8 or shard_group.size() != 8
            or dist.get_backend(shard_group) != "nccl" or len(layers) != 64):
        raise RuntimeError("Decoder slabs require the pinned 64-owner Qwen3.5 DP8 recipe")
    groups, layout = zip(*(_owner_layout(layer, shard_group) for layer in layers))
    sizes = tuple(8 * sum(count for _, count in owner) for owner in layout)
    gdn, attention = _EXPECTED_BUCKETS[1:]
    expected = tuple(size for block in range(32)
                     for size in ((attention if block % 4 == 3 else gdn), _EXPECTED_BUCKETS[0]))
    if sizes != expected:
        raise RuntimeError("Decoder slab payloads do not match the pinned Qwen3.5 owner layout")
    capacities = _slot_capacities(sizes, mixed_slots)

    device = torch.device("cuda", torch.cuda.current_device())
    if "H100" not in torch.cuda.get_device_name(device):
        raise RuntimeError("Decoder slab all-gather is scoped to the validated H100 topology")
    original = shard_group._get_backend(device).options
    options = dist.ProcessGroupNCCL.Options(is_high_priority_stream=original.is_high_priority_stream)
    options.config.cta_policy = dist.ProcessGroupNCCL.NCCL_CTA_POLICY_ZERO
    ranks = dist.get_process_group_ranks(shard_group)
    ag_group = dist.new_group(
        ranks=ranks, backend="nccl", timeout=original._timeout, pg_options=options,
        group_desc="qwen35_decoder_two_slab_ag",
    )
    if (ag_group is shard_group or ag_group.rank() != shard_group.rank()
            or dist.get_process_group_ranks(ag_group) != ranks):
        raise RuntimeError("Decoder slab communicator changed shard rank order")
    manifest = (socket.gethostname(), layout, mixed_slots, capacities, reduce_scatter_max_ctas)
    manifests = [None] * len(ranks)
    dist.all_gather_object(manifests, manifest, group=ag_group)
    if any(item != manifest for item in manifests):
        raise RuntimeError("Decoder slab layout, tuning or host differs across ranks")

    slabs, windows = [], []
    early_stop = None
    try:
        symm_mem.set_backend("NCCL")
        # Use the unpooled branch of pinned symm_mem.empty: dropping a cached
        # tensor does not retire the registration while its pool owns the block.
        for capacity in capacities:
            slabs.append(symm_mem._SymmetricMemory.empty_strided_p2p(
                (capacity,), (1,), torch.bfloat16, device,
            ))
            windows.append(symm_mem.rendezvous(slabs[-1], group=ag_group))
        slab_bytes = [slab.numel() * slab.element_size() for slab in slabs]
        pool = _SlabPool(slabs, sizes, lambda: torch.cuda.current_stream(device), mixed_slots=mixed_slots)
        with ExitStack() as stack:
            for owner, (layer, group) in enumerate(zip(layers, groups)):
                _attach_owner(stack, layer, group, _DecoderSlabAllGather(pool, owner, shard_group, ag_group))
            if reduce_scatter_max_ctas is not None:
                from .decoder_reduce_scatter import decoder_reduce_scatter

                stack.enter_context(decoder_reduce_scatter(
                    layers, groups, sizes, shard_group, device, reduce_scatter_max_ctas,
                ))
            try:
                yield
            except SystemExit as exc:
                # Megatron stops at a committed update via sys.exit(0).
                if exc.code not in (0, None):
                    raise
                early_stop = exc
        _close_decoder_slabs(pool, groups, slabs, windows, ag_group, device)
        report = {
            "rank": dist.get_rank(),
            "owner_launches": pool.launches,
            "slab_slot_bytes": slab_bytes,
        }
        if not mixed_slots:
            report["slab_bytes_each"] = slab_bytes[0]
        print("decoder_slab_all_gather " + json.dumps(report), flush=True)
    except BaseException:
        # Do not free registered storage under in-flight peer writes or enter
        # another collective after an error. The launcher terminates this attempt.
        _failed_registrations.append((ag_group, slabs, windows))
        raise
    if early_stop is not None:
        raise early_stop
