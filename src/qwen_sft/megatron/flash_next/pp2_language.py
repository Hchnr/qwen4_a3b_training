"""Experimental real Flash-Next language-stage forwards and final loss.

Unregistered research code: callers must supply already-constructed PP2 Core
stages, stage-zero PLE owners, synchronized data/metadata, MTP and the PP2
schedule adapter.  No PP1 training path calls this module.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .pp2_boundary import PP2Stage0Output, qsa_numerator_coefficients


class PP2Stage1Output(NamedTuple):
    ce: torch.Tensor
    mtp: torch.Tensor
    qsa_6: torch.Tensor
    qsa_7: torch.Tensor
    qsa_8: torch.Tensor
    qsa_9: torch.Tensor
    qsa_10: torch.Tensor
    qsa_11: torch.Tensor
    qsa_12: torch.Tensor
    qsa_queries: tuple[int, ...]

    @property
    def qsa_sums(self):
        return tuple(self[2:9])


def pp2_language_forward(language, input_ids, position_ids, attention_mask, *, decoder_input,
                         labels, packed_seq_params, flash_metadata, mtp=None, boundary_hidden=None):
    """Run the actual local decoder layers and stage-specific model heads.

    Stage 0 returns two graph-bearing tensors and its six QSA scalars in a
    flat FSDP-visible output.  Stage 1 receives both tensors, runs its six QSA
    layers, and owns the output head and MTP.  Each stage requires identical
    packed metadata for its PP lane; verifying that across ranks is the
    responsibility of the not-yet-integrated training entry point.
    """
    from megatron.core.models.hybrid.hybrid_model import _project_logits, _rotary_embedding
    from megatron.core.packed_seq_params import resolve_cp_group

    from .chunked_ce import chunked_native_ce, configured_chunk_rows
    from .head_recompute import head_recompute_enabled
    from .mtp import shift_mtp_inputs
    from .qsa_stack import run_layers_with_qsa
    from .vl_model import _checkpoint_head_ce, _packed_lengths

    cfg = language.config
    layout = getattr(language, 'flash_pp2_layout', None)
    if (layout is None or cfg.pipeline_model_parallel_size != 2
            or cfg.tensor_model_parallel_size != 1 or cfg.context_parallel_size != 1
            or cfg.sequence_parallel or cfg.mhc_num_residual_streams != 4
            or cfg.mtp_num_layers is not None or cfg.enable_mhc_connections
            or getattr(language, 'share_embeddings_and_output_weights', True)):
        raise ValueError('unsupported PP2 Flash-Next language configuration')
    if (input_ids.ndim != 2 or input_ids.shape[0] != 1 or labels.shape != input_ids.shape
            or decoder_input.ndim != 3 or decoder_input.shape[:2] != (input_ids.shape[1], 1)
            or position_ids.ndim != 3 or tuple(position_ids.shape[:2]) != (3, 1)
            or position_ids.shape[-1] != input_ids.shape[1]):
        raise ValueError('PP2 requires batch-one packed inputs and mRoPE positions')
    lengths, valid = _packed_lengths(flash_metadata, packed_seq_params, input_ids.shape[1])
    if layout.stage == 0:
        if boundary_hidden is not None or mtp is not None:
            raise ValueError('PP2 stage 0 must own the original embedding and no MTP')
        initial = decoder_input.repeat(1, 1, 4)
    else:
        if (boundary_hidden is None or boundary_hidden.ndim != 3
                or boundary_hidden.shape[:2] != decoder_input.shape[:2]
                or boundary_hidden.shape[-1] != 4 * decoder_input.shape[-1]
                or boundary_hidden.dtype != decoder_input.dtype
                or boundary_hidden.device != decoder_input.device
                or mtp is None or not getattr(mtp.decoder, 'qsa_auxiliary', False)):
            raise ValueError('PP2 stage 1 requires both boundary tensors and MTP')
        initial = boundary_hidden

    cp_group = resolve_cp_group(language.pg_collection.cp, packed_seq_params)
    for layer in language.decoder.layers:
        embedding = getattr(layer, 'per_layer_embedding', None)
        if embedding is not None:
            if layout.stage != 0:
                raise ValueError('PP2 PLE cannot execute outside stage 0')
            embedding.prepare(input_ids, packed_seq_params.cu_seqlens_q, cp_group)

    rotary = language.rotary_pos_emb
    rotary.position_ids, rotary.packed_seq_params = position_ids, packed_seq_params
    try:
        positions = _rotary_embedding(language, decoder_input, packed_seq_params, None)
        if positions is None:
            raise ValueError('PP2 requires multimodal RoPE')
        trunk, local_qsa = run_layers_with_qsa(
            language.decoder.layers, initial, qsa_layer_indices=layout.qsa_local_indices,
            attention_mask=attention_mask, rotary_pos_emb=positions,
            packed_seq_params=packed_seq_params, segment_lengths=lengths, valid_lengths=valid,
            checkpoint_indices=getattr(language, 'flash_checkpoint_indices', ()),
            checkpoint_fn=getattr(language, 'flash_checkpoint_fn', None),
            non_recomputable_indices=(1,) if layout.stage == 0 else (),
            query_chunk=getattr(language, 'flash_qsa_query_chunk', 64))
        if len(local_qsa) != 6:
            raise RuntimeError('PP2 must produce six local trunk QSA losses')
        if layout.stage == 0:
            return PP2Stage0Output(trunk, decoder_input, *local_qsa)

        main_hidden = language.decoder.final_norm(trunk)
        shifted = shift_mtp_inputs(decoder_input[:, 0], labels[0], torch.ones_like(labels[0]),
                                   lengths, valid_lengths=valid)
        mtp_hidden, mtp_kl = mtp(trunk, shifted.embeddings.unsqueeze(1),
                                  attention_mask=attention_mask, rotary_pos_emb=positions,
                                  packed_seq_params=packed_seq_params, segment_lengths=lengths,
                                  valid_lengths=valid,
                                  query_chunk=getattr(language, 'flash_qsa_query_chunk', 64))
        chunk_rows = configured_chunk_rows()
        if head_recompute_enabled():
            if chunk_rows != 64:
                raise ValueError('head recompute requires CE64')
            ce = _checkpoint_head_ce(language, main_hidden, labels, chunk_rows, 'main')
            mtp_ce = _checkpoint_head_ce(language, mtp_hidden, shifted.labels.unsqueeze(0),
                                          chunk_rows, 'mtp')
        else:
            main_logits = _project_logits(language, main_hidden, None, None)
            mtp_logits = _project_logits(language, mtp_hidden, None, None)
            from .mfu_runtime import record_heads
            record_heads(main_hidden, mtp_hidden, main_logits, mtp_logits)
            if chunk_rows is None:
                ce = language.compute_language_model_loss(labels, main_logits)
                mtp_ce = language.compute_language_model_loss(shifted.labels.unsqueeze(0), mtp_logits)
            else:
                ce = chunked_native_ce(language, labels, main_logits, chunk_rows)
                mtp_ce = chunked_native_ce(language, shifted.labels.unsqueeze(0), mtp_logits, chunk_rows)
        trunk_count = sum(max(0, n - 3) for n in valid)
        mtp_count = sum(max(0, n - 4) for n in valid)
        return PP2Stage1Output(ce, mtp_ce, *local_qsa, mtp_kl,
                               (trunk_count,) * 6 + (mtp_count,))
    finally:
        rotary.position_ids = None
        rotary.packed_seq_params = None


def pp2_last_stage_loss(output, *, batch, global_counts, mtp_weight=0.1, qsa_weight=0.01):
    """Return the final stage's part of the existing global-token numerator.

    Stage-zero QSA terms are separately backpropagated through PP2Boundary;
    dividing the QSA weight by the number of local QSA layers would be wrong.
    The loss report contains CE only, matching the native callback convention.
    """
    from .loss_step import mtp_supervision_mask
    from .update_batch import batch_loss_counts

    if not isinstance(output, PP2Stage1Output):
        raise TypeError('expected PP2 final-stage output')
    local = batch_loss_counts(batch)
    if (len(global_counts.qsa) != 13 or output.qsa_queries != tuple(local.qsa[6:])
            or global_counts.ce < local.ce or global_counts.mtp < local.mtp
            or any(global_counts.qsa[i] < local.qsa[i] for i in range(13))):
        raise ValueError('PP2 local/global loss counts do not match')
    if (output.ce.shape != batch.loss_mask.shape or output.mtp.shape != batch.loss_mask.shape
            or output.ce.device != output.mtp.device
            or any(x.ndim != 0 or x.device != output.ce.device for x in output.qsa_sums)):
        raise ValueError('PP2 final loss outputs have invalid shape or device')
    ce_mask = batch.loss_mask.to(device=output.ce.device, dtype=torch.bool)
    mtp_mask = mtp_supervision_mask(batch).to(device=output.ce.device, dtype=torch.bool)
    ce = output.ce.float().masked_fill(~ce_mask, 0).sum()
    mtp_sum = output.mtp.float().masked_fill(~mtp_mask, 0).sum()
    if not isinstance(mtp_weight, (int, float)) or not 0 <= mtp_weight < float('inf'):
        raise ValueError('invalid MTP loss weight')
    coeffs = qsa_numerator_coefficients(ce_tokens=global_counts.ce, qsa_tokens=global_counts.qsa,
                                        indices=range(6, 13), qsa_weight=qsa_weight)
    loss = ce + (mtp_weight * global_counts.ce / global_counts.mtp if global_counts.mtp else 0.0) * mtp_sum
    for value, coeff in zip(output.qsa_sums, coeffs, strict=True):
        loss = loss + coeff * value.float()
    local_tokens = torch.tensor(local.ce, device=output.ce.device, dtype=torch.int32)
    return loss, local_tokens, {'lm loss': torch.stack((ce.detach(), local_tokens.to(dtype=ce.dtype)))}
