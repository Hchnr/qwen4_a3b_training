"""Pass the shifted multimodal batch directly to the native Qwen4 LM head."""

from functools import partial

import torch


def action_vl_forward_step(data_iterator, model, *, loss_reports=None):
    from megatron.training.forward_steps.llm_step import masked_next_token_loss

    batch = next(data_iterator)
    device = next(model.parameters()).device
    input_ids = batch.input_ids.to(device)
    labels = batch.labels.to(device)
    loss_mask = batch.loss_mask.to(device)
    output = model(
        input_ids=input_ids,
        labels=labels,
        pixel_values=batch.pixel_values.to(device=device, dtype=torch.bfloat16),
        image_grid_thw=batch.image_grid_thw.to(device),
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
