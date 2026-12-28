"""Allow a pinned FSDP2 single-weight group to receive directly into its unshard storage."""

from contextlib import contextmanager
from unittest.mock import patch

import torch
from torch import distributed as dist


class _OutputAllGather:
    def __init__(self, native, output):
        self.native = native
        self.output = output

    def allocate(self, size, *, dtype, device):
        if tuple(size) != self.output.shape or dtype != self.output.dtype or device != self.output.device:
            raise RuntimeError("FSDP2 single-weight collective allocation changed")
        return self.output

    def __call__(self, output_tensor, input_tensor, group, async_op=False):
        return self.native(output_tensor, input_tensor, group, async_op=async_op)


@contextmanager
def single_parameter_all_gather(modules):
    """Keep the stock copy-in, collective, and FSDP state transitions for selected modules."""
    from torch.distributed.fsdp import FSDPModule
    from torch.distributed.fsdp._fully_shard import _fsdp_collectives as collectives
    from torch.distributed.fsdp._fully_shard import _fsdp_param_group as groups
    from torch.distributed.fsdp._fully_shard._fsdp_param import ShardedState

    if not torch.__version__.startswith("2.12.0a0+0291f960b6"):
        raise RuntimeError("Single-weight all-gather requires the pinned eager FSDP2 runtime")
    selected = set()
    for module in modules:
        if not isinstance(module, FSDPModule):
            raise ValueError("Single-weight all-gather requires an FSDP2 module")
        param_groups = module._get_fsdp_state()._fsdp_param_groups
        if len(param_groups) != 1 or len(param_groups[0].fsdp_params) != 1:
            raise ValueError("Single-weight all-gather requires exactly one managed parameter")
        selected.add(param_groups[0].fsdp_params[0])
    native_gather, native_copy_out = groups.foreach_all_gather, groups.foreach_all_gather_copy_out
    direct_copies = 0

    def is_selected(params):
        return len(params) == 1 and params[0] in selected

    @torch.no_grad()
    def gather(params, group, async_op, copy_stream, gather_stream, device, comm):
        if (not is_selected(params) or async_op or torch.is_inference_mode_enabled()
                or torch.compiler.is_compiling() or type(comm) is not collectives.DefaultAllGather
                or params[0].sharded_state != ShardedState.SHARDED
                or params[0].fsdp_placement.dim != 0 or params[0].offload_to_cpu
                or params[0].param_dtype is not None
                or type(params[0]._sharded_local_tensor) is not torch.Tensor
                or params[0]._sharded_param_data.dtype != torch.bfloat16):
            return native_gather(params, group, async_op, copy_stream, gather_stream, device, comm)
        param = params[0]
        shard = param._sharded_param_data
        device_handle = collectives._get_device_handle(device.type)
        with device_handle.stream(copy_stream):
            param.init_all_gather_outputs([shard.numel()], [shard.dtype], group.size(), device)
            param.alloc_all_gather_outputs()
            output, = param.all_gather_outputs
            if device.type == "cuda":
                output.record_stream(gather_stream)
        # The stable storage is shared with the Parameter saved by autograd.
        # The collective fills in the same BF16 values as native copy-out.
        with torch.autograd._unsafe_preserve_version_counter(output):
            return native_gather(
                params, group, async_op, copy_stream, gather_stream, device, _OutputAllGather(comm, output),
            )

    @torch.no_grad()
    def copy_out(result, params, group):
        nonlocal direct_copies
        if not (is_selected(params) and params[0].all_gather_outputs
                and result.all_gather_output is params[0].all_gather_outputs[0]):
            return native_copy_out(result, params, group)
        direct_copies += 1
        output = result.all_gather_output
        device_handle = collectives._get_device_handle(output.device.type)
        current = device_handle.current_stream()
        if result.all_gather_event is not None:
            current.wait_event(result.all_gather_event)
        if isinstance(result.all_gather_work, dist.Work):
            result.all_gather_work.wait()
        if output.is_cuda:
            # The allocation may still be used on the consumer stream when FSDP
            # resizes storage to zero. Keep it unavailable to the allocator.
            output.record_stream(current)

    with patch.object(groups, "foreach_all_gather", gather), patch.object(
        groups, "foreach_all_gather_copy_out", copy_out,
    ):
        yield
    if dist.is_initialized() and dist.get_rank() == 0:
        print(f"[fsdp-single-gather] direct_copy_outs={direct_copies}", flush=True)
