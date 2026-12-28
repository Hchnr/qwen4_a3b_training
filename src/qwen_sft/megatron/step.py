"""Pass the shifted multimodal batch directly to the native Qwen LM head."""

from functools import partial

import torch

from .loss_validation import capture_masked_loss_validation


def _paired_native_losses(values, loss_mask, native_loss, *, defer_validation=False):
    if values.ndim != 2 or values.shape != loss_mask.shape or values.shape[1] % 2:
        raise RuntimeError("Paired packs require two equal-width per-token loss slices")
    width = values.shape[1] // 2
    results = []
    for offset in (0, width):
        mask = loss_mask[:, offset:offset + width]
        pack_losses = values[:, offset:offset + width]
        if defer_validation:
            with capture_masked_loss_validation():
                results.append(native_loss(mask, pack_losses))
        else:
            results.append(native_loss(mask, pack_losses))
    reports = [item[2]["lm loss"] for item in results]
    combined = (results[0][0] + results[1][0], results[0][1] + results[1][1],
                {"lm loss": reports[0] + reports[1]})
    return combined, reports


def action_vl_forward_step(
    data_iterator, model, *, loss_reports=None, batch_check=None, supervised_output_tp=None,
    packed_gdn_metadata=False, host_vision_grid=False, fixed_batch_transfer=None, masked_head=False,
    context_parallel_size=1, pair_fixed_packs=False, pack_capture=None,
):
    from megatron.training.forward_steps.llm_step import masked_next_token_loss

    batch = next(data_iterator)
    if pack_capture is not None:
        batch = pack_capture.perturb_batch(batch)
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
    if context_parallel_size > 1:
        if masked_head or supervised_output_tp is not None:
            raise ValueError("Action58 context parallelism requires the native per-token output head")
        # Bridge uses its own packed CP indices to partition labels and mask together.
        model_kwargs["loss_mask"] = loss_mask
    if batch.position_ids is not None:
        model_kwargs["position_ids"] = batch.position_ids.to(device, non_blocking=True)
    if batch.segment_lengths:
        from .packing import action58_packed_seq_params

        offsets = {}
        if logical_lengths := getattr(batch, "logical_segment_lengths", ()):
            offsets["logical_segment_lengths"] = logical_lengths
        model_kwargs["packed_seq_params"] = action58_packed_seq_params(
            input_ids, batch.segment_lengths, retain_host_offsets=packed_gdn_metadata, **offsets,
        )
    if masked_head:
        if not batch.segment_lengths:
            raise ValueError("Masked head requires a packed Action58 batch")
        model_kwargs["packed_seq_params"].action58_head_loss_mask = loss_mask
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
    handle = None
    if pack_capture is not None:
        from megatron.core.utils import unwrap_model

        handle = unwrap_model(model).vision_model.register_forward_hook(pack_capture.vision_hook)
    try:
        output = model(
            input_ids=input_ids,
            labels=labels,
            pixel_values=batch.pixel_values.to(device=device, dtype=torch.bfloat16) if batch.pixel_values.numel() else None,
            image_grid_thw=image_grid,
            **model_kwargs,
        )
    finally:
        if handle is not None:
            handle.remove()
    if pack_capture is not None:
        pack_capture.write(batch, output)
    if masked_head:
        rows, scalar = output
        if rows.shape != labels.shape or rows.requires_grad or scalar.ndim != 0:
            raise RuntimeError("Expected detached row losses and a masked scalar from the Action58 head")

        def scalar_loss(value):
            # Keep native NaN/spike handling, token counts and reported sums.
            # Megatron applies its original global normalization after backward.
            if pair_fixed_packs:
                (_, count, metrics), reports = _paired_native_losses(
                    rows, loss_mask, masked_next_token_loss, defer_validation=True)
                if loss_reports is not None:
                    loss_reports.extend(reports)
            else:
                with capture_masked_loss_validation():
                    _, count, metrics = masked_next_token_loss(loss_mask, rows)
                if loss_reports is not None:
                    loss_reports.append(metrics["lm loss"])
            return value, count, metrics

        return scalar, scalar_loss
    if context_parallel_size > 1:
        if not isinstance(output, tuple) or len(output) != 2:
            raise RuntimeError("Expected Bridge to return local cross-entropy and its matching context-parallel mask")
        output, loss_mask = output
        if (output.shape != loss_mask.shape or output.shape[:-1] != labels.shape[:-1]
                or output.shape[-1] * context_parallel_size != labels.shape[-1]):
            raise RuntimeError("Expected one loss per local physical position in the context-parallel partition")
    elif output.shape != labels.shape:
        raise RuntimeError("Expected one native cross-entropy value per shifted token")

    loss = partial(masked_next_token_loss, loss_mask)
    if loss_reports is None:
        if pair_fixed_packs:
            return output, lambda values: _paired_native_losses(values, loss_mask, masked_next_token_loss)[0]
        return output, loss

    def record_loss(values):
        if pair_fixed_packs:
            result, reports = _paired_native_losses(values, loss_mask, masked_next_token_loss)
            loss_reports.extend(reports)
        else:
            result = loss(values)
            loss_reports.append(result[2]["lm loss"])
        return result

    return output, record_loss
