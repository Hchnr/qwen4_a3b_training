"""Forward-step adapter for the eventual Flash-Next model implementation.

This is not enabled by the current recipe. Its model contract requires the
keyword ``flash_metadata`` and a FlashNextLossOutput return value.
"""
from functools import partial

import torch

from .loss_step import FlashNextLossOutput, flash_next_loss


def flash_next_forward_step(data_iterator, model, *, update_buffer=None, runtime=None, mtp_weight=0.1, qsa_weight=0.01,
                            loss_reports=None, auxiliary_reports=None, packed_gdn_metadata=False,
                            supervised_head_slots=0):
    if (update_buffer is None) == (runtime is None):
        raise ValueError('provide exactly one of update_buffer or runtime')
    if runtime is not None:
        update_buffer = getattr(runtime, 'update_buffer', None)
    if update_buffer is None:
        raise RuntimeError('Flash-Next update buffer has not been initialized')
    if update_buffer.global_counts is None:
        raise RuntimeError('update denominators must be staged before model forward')
    batch = next(data_iterator)
    device = next(model.parameters()).device
    ids, labels = batch.input_ids.to(device), batch.labels.to(device)
    physical = batch.lengths.physical
    # collate_one (and single-sample collation) can leave segment_lengths
    # empty. The model nevertheless always needs THD offsets. Keep the real
    # sample and trailing padding in separate segments, matching loss counts.
    lengths = tuple(batch.segment_lengths) or tuple(n for n in (physical, ids.shape[1] - physical) if n)
    offset, valid = 0, []
    for length in lengths:
        valid.append(max(0, min(length, physical - offset)))
        offset += length
    kwargs = {'flash_metadata': {'segment_lengths': lengths, 'valid_lengths': tuple(valid)}}
    if type(supervised_head_slots) is not int or supervised_head_slots < 0:
        raise ValueError('supervised_head_slots must be a nonnegative integer')
    head_execution = None
    if supervised_head_slots:
        from .supervised_heads import describe_selections, prepare_selections
        selections = prepare_selections(batch, supervised_head_slots, device=device)
        head_execution = describe_selections(batch, supervised_head_slots, selections)
        kwargs['flash_metadata']['supervised_heads'] = selections
    if batch.position_ids is not None:
        kwargs['position_ids'] = batch.position_ids.to(device, non_blocking=True)
    from qwen_sft.megatron.packing import action58_packed_seq_params
    kwargs['packed_seq_params'] = action58_packed_seq_params(
        ids, lengths, retain_host_offsets=packed_gdn_metadata)
    from .mfu_runtime import capture_forward
    audit = getattr(runtime, 'flash_mfu_audit', None) if runtime is not None else None
    with capture_forward(audit):
        output = model(
            input_ids=ids, labels=labels,
            pixel_values=batch.pixel_values.to(device=device, dtype=torch.bfloat16) if batch.pixel_values.numel() else None,
            image_grid_thw=batch.image_grid_thw.to(device) if batch.image_grid_thw.numel() else None,
            **kwargs,
        )
    # Megatron Float16Module's recursive output conversion turns every tuple
    # subclass into a plain tuple. FSDP has already installed its backward
    # hooks at this point, so reconstruct the named view without copying or
    # detaching the returned tensors.
    if type(output) is tuple and len(output) == len(FlashNextLossOutput._fields):
        output = FlashNextLossOutput(*output)
    if not isinstance(output, FlashNextLossOutput):
        raise TypeError(f'Flash-Next model must return FlashNextLossOutput, got {type(output).__name__}')
    if (not all(isinstance(value, torch.Tensor) for value in output[:15])
            or type(output.qsa_queries) is not tuple or len(output.qsa_queries) != 13
            or any(type(count) is not int or count < 0 for count in output.qsa_queries)):
        raise TypeError('Flash-Next model returned malformed loss tensors or QSA counts')
    if runtime is not None:
        audit = getattr(runtime, 'flash_mfu_audit', None)
        if audit is not None:
            if head_execution is None:
                audit.observe(batch, output)
            else:
                audit.observe(batch, output, head_execution=head_execution)
    return output, partial(flash_next_loss, batch=batch, global_counts=update_buffer.global_counts,
                           mtp_weight=mtp_weight, qsa_weight=qsa_weight, loss_reports=loss_reports,
                           auxiliary_reports=auxiliary_reports, head_execution=head_execution)
