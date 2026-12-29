"""Strict streamed HF import into a preconstructed Flash-Next model.

This component does not create or publish a checkpoint. The caller must verify
the pinned assets before construction and discard the model on any failure.
"""

import torch.distributed as dist

from .streamed_bridge import StreamedPLEQwen4Bridge


def import_hf_weights_checked(bridge, hf_pretrained, models, *, expected_world_size,
                              expected_source_keys, expected_mtp_keys):
    """Check WORLD ownership and complete source-key coverage, then import.

    Every WORLD rank must call this function with the same source inventory.
    The reader writes directly to the CPU owner parameter; no second owner
    tensor is allocated by this helper. Native Bridge task discovery contains
    its own collectives, so process death or a rank-local exception inside that
    upstream discovery still requires job-level abort/timeout handling.
    """
    error, source_names = None, None
    try:
        if not isinstance(bridge, StreamedPLEQwen4Bridge) or bridge.mtp_root != 'mtp':
            raise ValueError('Flash-Next import requires its streamed PLE and MTP bridge')
        if bridge._ple_import_used:
            raise RuntimeError('Flash-Next import bridge instances are single-use')
        if not dist.is_initialized() or type(expected_world_size) is not int or expected_world_size < 1:
            raise ValueError('Flash-Next import requires an initialized WORLD and a positive expected size')
        if dist.get_world_size() != expected_world_size or bridge.expected_group_size != expected_world_size:
            raise ValueError('Flash-Next import WORLD size does not match the requested owner count')
        if len(models) != 1:
            raise ValueError('Flash-Next import requires exactly one unwrapped model')
        bridge._require_materialized_model(models)
        embedding = bridge.embedding
        if (embedding.ep_group is not dist.group.WORLD or embedding.sharding_group is not dist.group.WORLD
                or dist.get_process_group_ranks(embedding.expt_dp_group) != [dist.get_rank()]
                or embedding.weight.device.type != 'cpu' or bridge.destination is not embedding.weight):
            raise ValueError('Flash-Next import requires WORLD rows directly in the CPU owner parameter')
        if (embedding.ep_size != expected_world_size or embedding.ep_rank != dist.get_rank()
                or embedding.global_num_embeddings != bridge.reader.total_rows
                or embedding.embedding_dim != bridge.reader.width):
            raise ValueError('Flash-Next import owner geometry differs from the verified source')
        source = getattr(getattr(hf_pretrained, 'state', None), 'source', None)
        if source is None or not callable(getattr(source, 'get_all_keys', None)):
            raise ValueError('Flash-Next import requires a lazy HF source inventory')
        source_names = list(source.get_all_keys())
        expected = set(expected_source_keys)
        if (len(source_names) != len(set(source_names)) or set(source_names) != expected
                or type(expected_mtp_keys) is not int or expected_mtp_keys < 1
                or len([name for name in source_names if name.startswith('mtp.')]) != expected_mtp_keys):
            raise ValueError('HF source inventory differs from the verified Flash-Next keys')
    except Exception as exc:
        error = exc
    StreamedPLEQwen4Bridge._synchronize_preflight(error)

    # This is the real pinned registry and discovery path. It rejects any
    # target without an HF mapping before the conversion loop mutates weights.
    tasks = bridge.build_conversion_tasks(hf_pretrained, models)
    local_names = {key for task in tasks for key in task.required_hf_param_names}
    reports = [None] * expected_world_size
    dist.all_gather_object(reports, (set(source_names), local_names))
    source_set = set(source_names)
    mapped = set().union(*(report[1] for report in reports))
    mismatch = (any(report[0] != source_set for report in reports) or mapped != source_set)
    if mismatch:
        missing = sorted(source_set - mapped)
        extra = sorted(mapped - source_set)
        raise ValueError(f'Flash-Next source keys are not exactly covered: missing={missing[:8]}, extra={extra[:8]}')
    bridge.load_weights_hf_to_megatron(hf_pretrained, models)
    return {'source_keys': len(source_set), 'mtp_keys': expected_mtp_keys, 'local_tasks': len(tasks)}
