"""Fresh first-update provider preparation for guarded 3K research.

Called only after WORLD and two node-local Gloo groups exist, in identical
order on all ranks. Two node leaders each capture eight sources and solve once;
other ranks wait. Must be wrapped by the caller's bounded external supervisor,
private caches and no-save policy. Preparation is outside throughput timing.
This function does not launch or authorize training.
"""
import torch.distributed as dist
from tools.flash_next_stage4_certificate_match import capture_node_for_match
from tools.flash_next_stage4_fresh_plan import validate_project_action58_binding
from tools.flash_next_stage4_three_k_fresh_solver import make_fresh_binding
from tools.flash_next_stage4_three_k_node_transport import _distribute,_host_topology,_world_vote
from tools.flash_next_stage4_safe_diagnostics import emit


def _prepare(base_loader,runtime,source_settings,*,node_group,world_size,local_width,on_progress):
    if not dist.is_initialized() or dist.get_world_size()!=world_size:
        raise RuntimeError('research WORLD unavailable')
    rank=dist.get_rank();node=rank//local_width;failed=False
    try:
        if (world_size!=2*local_width or node not in (0,1) or base_loader.dp_rank!=rank
                or base_loader.dp_size!=16 or base_loader._started or base_loader._closed or base_loader.pending
                or dist.get_backend(node_group)!='gloo'
                or dist.get_process_group_ranks(node_group)!=list(range(node*local_width,(node+1)*local_width))
                or not callable(on_progress)):
            raise ValueError('research provider rejected')
        validate_project_action58_binding(base_loader,runtime,source_settings)
    except Exception:failed=True
    try:
        if not _host_topology(world_size,local_width):failed=True
        if not _world_vote(failed) or failed:raise RuntimeError('provider preparation rejected')
        binding=None
        if rank==node*local_width:
            try:
                captures,_=capture_node_for_match(base_loader,runtime=runtime,settings=source_settings,
                    on_progress=on_progress,max_prepare_seconds=1200,max_capture_seconds=180,
                    max_rss_bytes=8<<30,rank_offset=node*8,rss_mode='incremental')
                binding=make_fresh_binding(captures,node=node,timeout=30)
            except Exception as exc:
                emit('entry_binding',exc)
                binding=None
        return _distribute(binding,node_group=node_group,node=node,local_width=local_width,world_size=world_size)
    except Exception:
        try:base_loader.abort()
        except Exception:pass
        raise RuntimeError('private research provider rejected on WORLD') from None


def prepare_three_k_binding(base_loader,runtime,source_settings,*,node_group,on_progress):
    return _prepare(base_loader,runtime,source_settings,node_group=node_group,world_size=16,
                    local_width=8,on_progress=on_progress)
