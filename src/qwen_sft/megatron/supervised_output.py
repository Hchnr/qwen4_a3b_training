"""Project only the token rows that Action58 supervises."""

from dataclasses import dataclass
from functools import partial

import torch


@dataclass(frozen=True)
class SupervisedOutput:
    local_positions: torch.Tensor
    label_positions: torch.Tensor
    compact_positions: torch.Tensor
    supervised_positions: torch.Tensor


def prepare_supervised_output(loss_mask, *, tp_size: int, device) -> SupervisedOutput:
    """Build a rank-major row map for the native sequence-parallel gather."""
    if loss_mask.ndim != 2 or loss_mask.shape[0] != 1 or loss_mask.shape[1] % tp_size:
        raise ValueError("Supervised output requires one sequence divisible by tensor parallel size")
    shard_mask = loss_mask.to(device="cpu", dtype=torch.bool).reshape(tp_size, -1)
    positions = [shard.nonzero(as_tuple=True)[0] for shard in shard_mask]
    slots = max(positions_per_rank.numel() for positions_per_rank in positions)
    if slots == 0:
        raise ValueError("Supervised output requires at least one supervised token")
    # All TP peers must contribute the same number of rows to the native
    # gather. Dummy rows use a valid local index and are removed before loss.
    local_positions = torch.zeros((tp_size, slots), dtype=torch.long)
    compact_positions = []
    for rank, rank_positions in enumerate(positions):
        count = rank_positions.numel()
        local_positions[rank, :count] = rank_positions
        compact_positions.append(rank * slots + torch.arange(count))
    compact_positions = torch.cat(compact_positions)
    label_positions = (local_positions + torch.arange(tp_size)[:, None] * shard_mask.shape[1]).flatten()
    return SupervisedOutput(
        local_positions=local_positions.to(device),
        label_positions=label_positions.to(device),
        compact_positions=compact_positions.to(device),
        supervised_positions=label_positions.index_select(0, compact_positions).to(device),
    )


def _project_supervised_rows(
    *, hidden_states, output_layer, output_weight, labels, compute_language_model_loss,
    scale_logits, runtime_gather_output, context, **_unused,
):
    selection, tp_rank = context
    local_positions = selection.local_positions[tp_rank]
    expected_local_length = labels.shape[1] // selection.local_positions.shape[0]
    if hidden_states.shape[:2] != (expected_local_length, 1):
        raise ValueError("Supervised output row map does not match the local decoder output")

    compact_hidden = hidden_states.index_select(0, local_positions)
    logits, _ = output_layer(
        compact_hidden, weight=output_weight, runtime_gather_output=runtime_gather_output,
    )
    compact_labels = labels.index_select(1, selection.label_positions)
    compact_loss = compute_language_model_loss(compact_labels, scale_logits(logits))
    supervised_loss = compact_loss.index_select(1, selection.compact_positions)
    return compact_loss.new_zeros(labels.shape).index_copy(1, selection.supervised_positions, supervised_loss)


def _forward_with_supervised_output(native, tp_rank, *args, packed_seq_params=None, **kwargs):
    selection = getattr(packed_seq_params, "supervised_output", None)
    if (
        selection is not None
        and kwargs.get("labels") is not None
        and kwargs.get("inference_context") is None
        and kwargs.get("inference_params") is None
    ):
        if kwargs.get("output_processor") is not None:
            raise ValueError("Supervised output cannot replace an existing model output processor")
        kwargs["output_processor"] = _project_supervised_rows
        kwargs["output_processor_context"] = (selection, tp_rank)
    return native(*args, packed_seq_params=packed_seq_params, **kwargs)


def enable_supervised_output(models):
    """Use the native Qwen4 HybridModel output processor for compact packed rows."""
    from megatron.core.utils import get_pg_rank

    model, = models
    language = model.language_model
    if language.config.mtp_num_layers or language.config.context_parallel_size != 1:
        raise ValueError("Supervised output requires CP=1 and no multi-token prediction")
    language.forward = partial(
        _forward_with_supervised_output, language.forward, get_pg_rank(language.pg_collection.tp),
    )
    return models
