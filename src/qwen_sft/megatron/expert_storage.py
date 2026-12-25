"""Share retained BF16 expert storage with its FSDP2 optimizer shard.

Run after FSDP wrapping and before optimizer construction. Keeping the gathered
storage lets the next all-gather read the updated local view before copy-out.
The existing Qwen4 FSDP2 checkpoint prohibition also covers this layout.
"""

import torch


def validate_expert_storage_aliases(records):
    for fp in records:
        local = fp.sharded_param.to_local()
        if (not fp.keep_unsharded_storage
                or local.untyped_storage().data_ptr()
                != fp._unsharded_param.untyped_storage().data_ptr()
                or fp._sharded_param_data.data_ptr() != local.data_ptr()):
            raise RuntimeError("Retained expert storage alias was invalidated")


@torch.no_grad()
def share_expert_storage(units):
    """Initialize ordered expert units; return FSDP records and bytes removed.

    This intentionally supports only the validated 32-expert, EDP2 layout.
    The caller must preserve layer order because unshard is collective.
    """
    records = []
    removed = 0
    for unit in units:
        if not hasattr(unit, "set_keep_unsharded_storage"):
            raise RuntimeError("Expert storage sharing requires FSDP2 keep-unsharded-storage support")
        unit.set_keep_unsharded_storage(True, recurse=False)
        unit.unshard()
        for group in unit._get_fsdp_state()._fsdp_param_groups:
            for fp in group.fsdp_params:
                p = fp.sharded_param
                local = p.to_local()
                full = fp._unsharded_param.detach()
                if (p.device_mesh.ndim != 1 or p.device_mesh.size() != 2
                        or fp.fsdp_placement.dim != 0
                        or fp._module_info.param_name != "packed_weight"
                        or not fp.keep_unsharded_storage
                        or full.ndim != 3 or full.shape[0] != 32
                        or local.shape != (16, *full.shape[1:])
                        or full.dtype != torch.bfloat16 or local.dtype != full.dtype
                        or not full.is_cuda or local.device != full.device
                        or not full.is_contiguous() or not local.is_contiguous()
                        or p.grad is not None
                        or getattr(fp, "_qwen_expert_storage_shared", False)):
                    raise ValueError("Expert storage sharing requires fresh packed BF16 EDP2 shards")
                view = full.narrow(0, p.device_mesh.get_local_rank() * 16, 16)
                torch._assert_async((view == local).all(), "Expert storage sharing changed weights")
                removed += local.numel() * local.element_size()
                # Update both the optimizer-facing DTensor and FSDP's copy-in view.
                # No optimizer may have cached the old local tensor at this point.
                p._local_tensor = view
                fp._sharded_param_data = view.view(-1)
                fp._qwen_expert_storage_shared = True
                records.append(fp)
        unit.reshard()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    validate_expert_storage_aliases(records)
    return tuple(records), removed
