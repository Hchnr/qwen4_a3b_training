"""Pass the shifted multimodal batch directly to the native Qwen4 LM head."""

from functools import partial

import torch


def action_vl_forward_step(data_iterator, model):
    from megatron.training.forward_steps.llm_step import masked_next_token_loss

    batch = next(data_iterator)
    device = torch.device("cuda", torch.cuda.current_device())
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
    return output, partial(masked_next_token_loss, loss_mask)
