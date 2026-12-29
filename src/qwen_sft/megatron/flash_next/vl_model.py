"""Project-side Flash-Next VL forward with explicit MTP and QSA losses.

These classes are experimental and are not installed in the production
builder. Integration must validate FSDP output traversal, distributed groups,
checkpoint RNG, loading and saving before removing the existing recipe guard.
"""

import torch
from megatron.bridge.models.qwen.qwen3.modeling.rope import get_rope_index
from megatron.bridge.models.qwen.qwen3.modeling.utils import reorganize_inputs
from megatron.bridge.models.qwen.qwen4_exp.modeling.model import Qwen4ExpHybridModel
from megatron.bridge.models.qwen.qwen4_exp.modeling.vl_model import Qwen4ExpVLModel
from megatron.core.models.hybrid.hybrid_model import _project_logits, _rotary_embedding
from megatron.core.packed_seq_params import resolve_cp_group

from .loss_step import FlashNextLossOutput
from .mfu_runtime import capture_module_calls
from .mtp import shift_mtp_inputs
from .qsa_stack import run_layers_with_qsa


def _packed_lengths(metadata, packed_seq_params, total):
    if not isinstance(metadata, dict) or set(metadata) != {'segment_lengths', 'valid_lengths'}:
        raise ValueError('Flash-Next requires explicit physical and valid segment lengths')
    lengths, valid = tuple(metadata['segment_lengths']), tuple(metadata['valid_lengths'])
    if (not lengths or len(lengths) != len(valid)
            or any(type(n) is not int or n < 0 for n in lengths + valid)
            or any(v > p for v, p in zip(valid, lengths)) or sum(lengths) != total):
        raise ValueError('invalid packed Flash-Next metadata')
    if packed_seq_params is None or packed_seq_params.qkv_format != 'thd':
        raise ValueError('Flash-Next requires packed THD metadata')
    if (packed_seq_params.cu_seqlens_q_padded is not None
            or packed_seq_params.cu_seqlens_kv_padded is not None
            or getattr(packed_seq_params, 'local_cp_size', None) not in (None, 1)):
        raise ValueError('Flash-Next requires unpadded CP1 packed offsets')
    expected = [0]
    for n in lengths:
        expected.append(expected[-1] + n)
    for offsets in (packed_seq_params.cu_seqlens_q, packed_seq_params.cu_seqlens_kv):
        if offsets is None or offsets.detach().cpu().tolist() != expected:
            raise ValueError('packed offsets differ from Flash-Next segment lengths')
    return lengths, valid


def flash_language_forward(language, input_ids, position_ids, attention_mask, *, decoder_input,
                           labels, packed_seq_params, flash_metadata, mtp, mtp_next_valid=None):
    """Apply the shared decoder, its mixer, MTP block and the shared output head."""
    config = language.config
    if (getattr(config, 'tensor_model_parallel_size', 1) != 1
            or getattr(config, 'pipeline_model_parallel_size', 1) != 1
            or getattr(config, 'context_parallel_size', 1) != 1
            or getattr(config, 'sequence_parallel', False)
            or getattr(config, 'enable_mhc_connections', False)
            or getattr(config, 'mhc_num_residual_streams', None) != 4
            or getattr(config, 'mtp_num_layers', None) is not None
            or getattr(config, 'fine_grained_activation_offloading', False)
            or getattr(config, 'moe_paged_stash', False)
            or getattr(language, 'share_embeddings_and_output_weights', True)):
        raise ValueError('unsupported Flash-Next language model configuration')
    if (input_ids.ndim != 2 or input_ids.shape[0] != 1 or labels.shape != input_ids.shape
            or decoder_input.ndim != 3 or decoder_input.shape[:2] != (input_ids.shape[1], 1)
            or position_ids.ndim != 3 or tuple(position_ids.shape[:2]) != (3, 1)
            or position_ids.shape[-1] != input_ids.shape[1]):
        raise ValueError('Flash-Next requires batch-one inputs, shifted labels and mRoPE positions')
    lengths, valid = _packed_lengths(flash_metadata, packed_seq_params, input_ids.shape[1])
    if mtp is None or not getattr(mtp.decoder, 'qsa_auxiliary', False):
        raise ValueError('Flash-Next requires a trainable auxiliary MTP decoder')
    qsa_indices = getattr(language, 'flash_qsa_layer_indices', None)
    if qsa_indices is None:
        raise ValueError('Flash-Next QSA layers have not been configured')
    cp_group = resolve_cp_group(language.pg_collection.cp, packed_seq_params)
    for layer in language.decoder.layers:
        embedding = getattr(layer, 'per_layer_embedding', None)
        if embedding is not None:
            embedding.prepare(input_ids, packed_seq_params.cu_seqlens_q, cp_group)
    rotary = language.rotary_pos_emb
    rotary.position_ids = position_ids
    rotary.packed_seq_params = packed_seq_params
    try:
        positions = _rotary_embedding(language, decoder_input, packed_seq_params, None)
        if positions is None:
            raise ValueError('Flash-Next requires multimodal RoPE')
        initial = decoder_input.repeat(1, 1, config.mhc_num_residual_streams)
        trunk, qsa_sums = run_layers_with_qsa(
            language.decoder.layers, initial, qsa_layer_indices=qsa_indices,
            attention_mask=attention_mask, rotary_pos_emb=positions,
            packed_seq_params=packed_seq_params, segment_lengths=lengths, valid_lengths=valid,
            checkpoint_indices=getattr(language, 'flash_checkpoint_indices', ()),
            checkpoint_fn=getattr(language, 'flash_checkpoint_fn', None),
            non_recomputable_indices=getattr(language, 'flash_non_recomputable_indices', (1,)),
            query_chunk=getattr(language, 'flash_qsa_query_chunk', 64))
        main_hidden = language.decoder.final_norm(trunk)
        if mtp_next_valid is None:
            shifted = shift_mtp_inputs(decoder_input[:, 0], labels[0], torch.ones_like(labels[0]),
                                       lengths, valid_lengths=valid)
        else:
            from .mtp_shift_vectorized import shift_mtp_inputs_masked

            shifted = shift_mtp_inputs_masked(decoder_input[:, 0], labels[0], torch.ones_like(labels[0]),
                                               mtp_next_valid)
        mtp_hidden, mtp_kl = mtp(trunk, shifted.embeddings.unsqueeze(1), attention_mask=attention_mask,
                                  rotary_pos_emb=positions, packed_seq_params=packed_seq_params,
                                  segment_lengths=lengths, valid_lengths=valid,
                                  query_chunk=getattr(language, 'flash_qsa_query_chunk', 64))
        with capture_module_calls(language, (('output_layer', 'lm_head'),)):
            main_logits = _project_logits(language, main_hidden, None, None)
        with capture_module_calls(language, (('output_layer', 'mtp_head'),)):
            mtp_logits = _project_logits(language, mtp_hidden, None, None)
        ce = language.compute_language_model_loss(labels, main_logits)
        mtp_ce = language.compute_language_model_loss(shifted.labels.unsqueeze(0), mtp_logits)
        trunk_count = sum(max(0, n - 3) for n in valid)
        mtp_count = sum(max(0, n - 4) for n in valid)
        return FlashNextLossOutput.create(
            ce, mtp_ce, (*qsa_sums, mtp_kl),
            (trunk_count,) * len(qsa_sums) + (mtp_count,))
    finally:
        rotary.position_ids = None
        rotary.packed_seq_params = None


def flash_vl_forward(model, input_ids, *, labels, pixel_values, image_grid_thw,
                     packed_seq_params, flash_metadata, position_ids=None, attention_mask=None,
                     mtp_shift=None):
    """Merge actual visual embeddings, then run the explicit language path."""
    if pixel_values is None or image_grid_thw is None or not pixel_values.numel() or not image_grid_thw.numel():
        raise ValueError('Flash-Next full-parameter training requires image inputs on every rank')
    mtp_next_valid = None
    if mtp_shift is not None:
        from .mtp_shift_vectorized import validate_prepared_mtp_shift

        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError('Flash-Next requires batch-one inputs for MTP shift')
        mtp_next_valid = validate_prepared_mtp_shift(mtp_shift, flash_metadata, device=input_ids.device,
                                                   total=input_ids.shape[1])
    config = model.model_config
    if getattr(config, 'sequence_parallel', False):
        raise ValueError('Flash-Next VL requires TP1 without sequence parallelism')
    merge_size = config.vision_config['spatial_merge_size']
    vision_data, grid_thw, vision_mask = reorganize_inputs(
        input_ids=input_ids, pixel_values=pixel_values, pixel_values_videos=None,
        image_grid_thw=image_grid_thw, video_grid_thw=None, image_input_mask=None,
        video_input_mask=None, image_token_id=config.image_token_id,
        video_token_id=config.video_token_id, square_merge_size=merge_size**2)
    embeddings = model.language_model.embedding(input_ids=input_ids, position_ids=None)
    if vision_data is None or not vision_data.numel():
        raise ValueError('no visual features reached the vision model')
    with capture_module_calls(model.vision_model, (('patch_embed', 'vision_patch'), ('merger', 'vision_merger'))):
        visual, _ = model.vision_model(hidden_states=vision_data, grid_thw=grid_thw)
    if int(vision_mask.sum().item()) != visual.shape[0] or visual.shape[0] == 0:
        raise ValueError('visual token count differs from the vision encoder output')
    embeddings = embeddings.transpose(0, 1).clone()
    embeddings[vision_mask] = visual.to(embeddings.dtype)
    embeddings = embeddings.transpose(0, 1).contiguous()
    if position_ids is None or position_ids.ndim != 3:
        position_ids, _ = get_rope_index(merge_size, config.image_token_id, config.video_token_id,
                                          config.vision_start_token_id, input_ids,
                                          image_grid_thw=image_grid_thw, packed_seq_params=packed_seq_params)
    kwargs = dict(decoder_input=embeddings, labels=labels, packed_seq_params=packed_seq_params,
                  flash_metadata=flash_metadata, mtp=model.mtp)
    if mtp_next_valid is not None:
        kwargs['mtp_next_valid'] = mtp_next_valid
    return model.language_model(input_ids, position_ids, attention_mask, **kwargs)


class FlashNextLanguageModel(Qwen4ExpHybridModel):
    """Native language-model construction with the explicit project forward."""

    def forward(self, input_ids, position_ids, attention_mask, *, decoder_input, labels,
                packed_seq_params, flash_metadata, mtp, mtp_next_valid=None):
        return flash_language_forward(self, input_ids, position_ids, attention_mask,
                                      decoder_input=decoder_input, labels=labels,
                                      packed_seq_params=packed_seq_params,
                                      flash_metadata=flash_metadata, mtp=mtp,
                                      mtp_next_valid=mtp_next_valid)


class FlashNextVLModel(Qwen4ExpVLModel):
    """Native VL construction with an explicitly supplied trainable MTP module."""

    def __init__(self, config, language_model, pg_collection, *, mtp):
        super().__init__(config, language_model, pg_collection)
        self.mtp = mtp

    def forward(self, input_ids, position_ids=None, attention_mask=None, *, pixel_values=None,
                image_grid_thw=None, labels=None, packed_seq_params=None, flash_metadata=None, mtp_shift=None):
        return flash_vl_forward(self, input_ids, labels=labels, pixel_values=pixel_values,
                                image_grid_thw=image_grid_thw, packed_seq_params=packed_seq_params,
                                flash_metadata=flash_metadata, position_ids=position_ids,
                                attention_mask=attention_mask, mtp_shift=mtp_shift)
