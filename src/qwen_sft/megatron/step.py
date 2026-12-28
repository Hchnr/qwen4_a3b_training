"""Pass the shifted multimodal batch directly to the native Qwen LM head."""

from functools import partial

import torch


def action_vl_forward_step(
    data_iterator, model, *, loss_reports=None, batch_check=None, supervised_output_tp=None,
    packed_gdn_metadata=False, host_vision_grid=False, fixed_batch_transfer=None,
):
    from megatron.training.forward_steps.llm_step import masked_next_token_loss

    batch = next(data_iterator)
    if batch_check is not None:
        batch_check()
    device = next(model.parameters()).device
    prepared = fixed_batch_transfer.prepare(batch, device) if fixed_batch_transfer is not None else None
    if prepared is not None:
        batch = prepared
    input_ids = batch.input_ids.to(device)
    labels = batch.labels.to(device)
    loss_mask = batch.loss_mask.to(device)
    model_kwargs = {}
    if batch.position_ids is not None:
        model_kwargs["position_ids"] = batch.position_ids.to(device, non_blocking=True)
    if batch.segment_lengths:
        from .packing import action58_packed_seq_params

        model_kwargs["packed_seq_params"] = action58_packed_seq_params(
            input_ids, batch.segment_lengths, retain_host_offsets=packed_gdn_metadata,
        )
    if supervised_output_tp is not None:
        from .supervised_output import prepare_supervised_output

        if not batch.segment_lengths:
            raise ValueError("Supervised output requires a packed Action58 batch")
        model_kwargs["packed_seq_params"].supervised_output = prepare_supervised_output(
            batch.loss_mask, tp_size=supervised_output_tp, device=device,
        )
    image_grid = None
    if batch.image_grid_thw.numel():
        if host_vision_grid and prepared is None:
            from .vision_grid import copy_vision_grid

            image_grid = copy_vision_grid(batch.image_grid_thw, device)
        else:
            image_grid = batch.image_grid_thw.to(device)
    output = model(
        input_ids=input_ids,
        labels=labels,
        pixel_values=batch.pixel_values.to(device=device, dtype=torch.bfloat16) if batch.pixel_values.numel() else None,
        image_grid_thw=image_grid,
        **model_kwargs,
    )
    if output.shape != labels.shape:
        raise RuntimeError("Expected one native cross-entropy value per shifted token")

    loss = partial(masked_next_token_loss, loss_mask)
    if loss_reports is None:
        return output, loss

    def record_loss(values):
        result = loss(values)
        loss_reports.append(result[2]["lm loss"])
        return result

    return output, record_loss
