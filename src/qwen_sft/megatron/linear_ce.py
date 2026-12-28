"""Full-vocabulary BF16 projection and loss for the dense Qwen3.5/Qwen3.8 and Qwen4 output heads."""

from functools import partial

import torch


@torch.compiler.disable
def _linear_ce(head, hidden_states, labels):
    from cut_cross_entropy import linear_cross_entropy

    # Megatron presents activations as [S,B,H] and its shifted labels as [B,S].
    # Compute every row. The caller applies Action58's mask to the returned losses.
    return linear_cross_entropy(
        hidden_states.transpose(0, 1).contiguous(), head.weight, labels,
        shift=0, reduction="none", impl="cce_exact",
    )


def _head_forward(head, native, kernel, hidden_states, *args, ce_labels=None, ce_mask=None, **kwargs):
    if ce_labels is None:
        return native(hidden_states, *args, **kwargs)
    if ce_mask is not None:
        return kernel(head, hidden_states, ce_labels, mask=ce_mask)
    return kernel(head, hidden_states, ce_labels)


def _project_and_compute_loss(*, output_layer, hidden_states, labels, **_):
    # Enter the sharded module normally so FSDP2 gathers weight before forward
    # and installs its reduction hooks on backward.
    return output_layer(hidden_states, ce_labels=labels)


def _project_masked_sum(*, output_layer, hidden_states, labels, context, **_):
    return output_layer(hidden_states, ce_labels=labels, ce_mask=context)


def _language_forward(native, *args, masked_processor=None, **kwargs):
    if (kwargs.get("labels") is not None and kwargs.get("inference_context") is None
            and kwargs.get("inference_params") is None):
        if kwargs.get("output_processor") is not None:
            raise ValueError("Linear cross entropy cannot replace another output processor")
        if masked_processor is not None:
            mask = getattr(kwargs.get("packed_seq_params"), "action58_head_loss_mask", None)
            if mask is None or kwargs.get("output_processor_context") is not None:
                raise ValueError("Masked head requires the Action58 batch loss mask")
            kwargs["output_processor"] = masked_processor
            kwargs["output_processor_context"] = mask
        else:
            kwargs["output_processor"] = _project_and_compute_loss
    return native(*args, **kwargs)


def _enable_linear_ce(models, kernel, *, masked_processor=None):
    """Set up the hybrid decoder's labeled output path before FSDP2 wrapping."""
    model, = models
    language = model.language_model
    head = language.output_layer
    if (getattr(language.config, "use_mup", False) or getattr(language.config, "mtp_num_layers", 0)
            or getattr(language, "share_embeddings_and_output_weights", False)
            or getattr(head, "bias", None) is not None or getattr(head, "weight", None) is None):
        raise ValueError("Linear cross entropy requires an untied, unscaled, bias-free head without MTP")
    if kernel is not None:
        head.forward = partial(_head_forward, head, head.forward, kernel)
        if masked_processor is not None:
            head.forward._action58_masked_head = True
    language.forward = partial(_language_forward, language.forward, masked_processor=masked_processor)
    return models


def enable_cut_cross_entropy(models):
    return _enable_linear_ce(models, _linear_ce)


def enable_chunked_head(models, *, chunk_rows):
    from .chunked_head import project_chunked

    return _enable_linear_ce(models, partial(project_chunked, chunk_rows=chunk_rows))


def enable_masked_head(models, *, chunk_rows):
    from .masked_head import project_masked

    return _enable_linear_ce(models, partial(project_masked, chunk_rows=chunk_rows),
                             masked_processor=_project_masked_sum)


def enable_dp_vocabulary_head(models, *, chunk_rows, expected_rows):
    from .dp_vocab_head import project_dp_vocabulary

    return _enable_linear_ce(models, None, masked_processor=partial(
        project_dp_vocabulary, chunk_rows=chunk_rows, expected_rows=expected_rows,
    ))
