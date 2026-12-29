"""Experimental project-side Flash-Next VL builder.

This factory is not registered with the production recipe. It builds the
project attention and MTP paths before wrapping. Conversion, FSDP and restart
still require their own validation before the training guard can be removed.
"""

import contextlib

import torch
from megatron.bridge.models.common.logit_dtype import logit_dtype_kwarg
from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_builder import Qwen4ExpVLModelBuilder
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.training.vocab_utils import calculate_padded_vocab_size

from .hybrid_spec import flash_next_hybrid_stack_spec
from .mtp_decoder import build_mtp_adapter
from .qsa_layer import FlashNextQSALayer
from .vl_model import FlashNextLanguageModel, FlashNextVLModel


def build_flash_next_vl_model(config, pg_collection, *, pre_process=None, post_process=None,
                              vp_stage=None, query_chunk=64):
    """Construct the project VL model from a finalized-compatible Bridge config.

    The caller must install all recipe settings before construction. In
    particular EP tables use the pinned frozen constructor temporarily, then
    the existing WORLD owner path must make them trainable before FSDP wrapping.
    """
    if vp_stage is not None or pre_process is False or post_process is False:
        raise ValueError('Flash-Next requires a complete PP=1 stage')
    if pg_collection is None or config.vocab_size is None:
        raise ValueError('Flash-Next requires process groups and vocabulary size')
    if config.hybrid_stack_spec is not None:
        raise ValueError('Flash-Next supplies its own hybrid stack spec')
    if type(query_chunk) is not int or query_chunk < 1:
        raise ValueError('QSA query chunk must be a positive integer')
    packed_shortcut = getattr(config, 'qsa_packed_shortcut', False)
    if type(packed_shortcut) is not bool:
        raise ValueError('QSA packed shortcut must be a boolean')
    config.finalize()
    t = config.transformer
    if packed_shortcut and (getattr(t, 'qsa_indexer_compress_ratio', None) != 4
                            or getattr(t, 'qsa_indexer_budget', None) != 2048
                            or getattr(t, 'qsa_force_sparse', None) is not False):
        raise ValueError('strict packed QSA diagnostic requires ratio=4, budget=2048 and dense fallback')
    if (config.params_dtype != torch.bfloat16 or not config.bf16
            or t.tensor_model_parallel_size != 1 or t.pipeline_model_parallel_size != 1
            or t.context_parallel_size != 1 or t.expert_tensor_parallel_size != 1
            or t.sequence_parallel or t.mtp_num_layers is not None):
        raise ValueError('Flash-Next requires BF16 and TP=PP=CP=ETP=1 with project MTP')
    if (getattr(t, 'fp8', None) is not None or getattr(t, 'fp4', None) is not None
            or t.moe_router_load_balancing_type != 'none' or t.moe_aux_loss_coeff != 0):
        raise ValueError('Flash-Next requires BF16 without quantization or router auxiliary loss')
    vocab = config.vocab_size
    if config.should_pad_vocab:
        vocab = calculate_padded_vocab_size(vocab, config.make_vocab_size_divisible_by,
                                             config.tensor_model_parallel_size)
    init_context = torch.device('meta') if config.init_model_with_meta_device else contextlib.nullcontext()
    with init_context:
        language = FlashNextLanguageModel(
            config=t, hybrid_stack_spec=flash_next_hybrid_stack_spec(t),
            hybrid_layer_pattern=config.hybrid_layer_pattern, vocab_size=vocab,
            max_sequence_length=config.seq_length, fp16_lm_cross_entropy=config.fp16_lm_cross_entropy,
            **logit_dtype_kwarg(HybridModel, config.logit_dtype),
            parallel_output=config.parallel_output,
            share_embeddings_and_output_weights=config.share_embeddings_and_output_weights,
            position_embedding_type=config.position_embedding_type, rotary_percent=config.rotary_percent,
            rotary_base=config.rotary_base, seq_len_interpolation_factor=config.seq_len_interpolation_factor,
            pre_process=True, post_process=True,
            scatter_embedding_sequence_parallel=config.scatter_embedding_sequence_parallel,
            pg_collection=pg_collection, mrope_section=config.mrope_section)
        qsa_indices = tuple(i for i, layer in enumerate(language.decoder.layers)
                            if isinstance(layer, FlashNextQSALayer))
        frequency = t.linear_attention_freq
        if isinstance(frequency, int):
            expected = tuple(i for i in range(t.num_layers) if (i + 1) % frequency == 0)
        else:
            expected = tuple(i for i, value in enumerate(frequency) if not value)
        if not qsa_indices or qsa_indices != expected:
            raise ValueError('constructed QSA layers differ from the attention schedule')
        for index in qsa_indices:
            attention = language.decoder.layers[index].self_attention
            attention.indexer.requires_grad_(True)
            attention._flash_qsa_packed_shortcut = packed_shortcut
        language.flash_qsa_layer_indices = qsa_indices
        language.flash_qsa_query_chunk = query_chunk
        language.flash_qsa_packed_shortcut = packed_shortcut
        language.flash_checkpoint_indices = ()
        language.flash_checkpoint_fn = None
        device = torch.device('meta') if config.init_model_with_meta_device else next(language.parameters()).device
        mtp = build_mtp_adapter(t, pg_collection=pg_collection, device=device, qsa_auxiliary=True)
        mtp.decoder.layers[0].self_attention._flash_qsa_packed_shortcut = packed_shortcut
        model = FlashNextVLModel(config, language, pg_collection, mtp=mtp)
    model.vision_model.to(dtype=config.params_dtype)
    return model


class FlashNextVLModelBuilder(Qwen4ExpVLModelBuilder):
    """Bridge-compatible interface without registration in the native recipe."""

    def build_model(self, pg_collection, pre_process=None, post_process=None, vp_stage=None):
        from .model_config import FlashNextVLModelConfig

        config = self._model_config
        if not isinstance(config, FlashNextVLModelConfig):
            raise TypeError('Flash-Next builder requires its explicit serializable config')
        config.validate_query_chunk()
        return build_flash_next_vl_model(config, pg_collection, pre_process=pre_process,
                                         post_process=post_process, vp_stage=vp_stage,
                                         query_chunk=config.qsa_query_chunk)
