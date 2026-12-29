"""Fail-closed checks for the planned Flash-Next WORLD16/EP8 import layout."""

import torch.distributed as dist


def validate_flash_next_import_topology(pg_collection):
    """Validate the calling rank's explicit WORLD16, EP8 and EDP2 groups.

    This verifies membership and overlap, not node locality, fabric quality or
    GPU uniqueness. The caller must synchronize failures across WORLD before
    entering model construction or further collectives.
    """
    if not dist.is_initialized() or dist.get_world_size() != 16:
        raise ValueError('Flash-Next import requires an initialized WORLD of 16 ranks')
    rank = dist.get_rank()
    groups = {}
    for name, expected_size in (('tp', 1), ('pp', 1), ('cp', 1), ('expt_tp', 1),
                                ('ep', 8), ('expt_dp', 2), ('dp', 16)):
        group = getattr(pg_collection, name, None)
        if group is None:
            raise ValueError(f'Flash-Next import requires the {name} process group')
        members = tuple(dist.get_process_group_ranks(group))
        if len(members) != expected_size or len(set(members)) != expected_size or rank not in members:
            raise ValueError(f'Flash-Next import {name} group has an unexpected membership')
        groups[name] = members
    if set(groups['dp']) != set(range(16)):
        raise ValueError('Flash-Next ordinary DP must span WORLD')
    if set(groups['ep']) & set(groups['expt_dp']) != {rank}:
        raise ValueError('Flash-Next EP and EDP must intersect only at this rank')
    return groups
