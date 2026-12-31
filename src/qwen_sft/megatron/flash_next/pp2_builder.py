"""Unregistered PP2 language-stage construction for Flash-Next research.

This deliberately does not modify the PP1 builder, recipe, or Bridge target
allowlist.  It constructs only the actual Core Hybrid language stage; vision,
MTP, PLE owner groups, optimizer coordination, loss callbacks, checkpoint
mapping and the training entry point require separate PP2 integration.
"""

from copy import copy, deepcopy

from .pp2_layout import check_pp2_local_layers, make_pp2_layout


def global_pp2_hybrid_spec(transformer):
    """Build the real family's *global* 48-layer spec with no mutation.

    The pinned Qwen spec factory rejects PP2 even though it builds all global
    layer specifications.  A shallow PP1 view is used only for spec creation;
    the real Core stage constructor below receives the PP2 config and PP group.
    Global layer numbers are then checked against the constructed objects.
    """
    from .hybrid_spec import flash_next_hybrid_stack_spec
    from .pp2_layers import PP2HybridLayer, PP2QSALayer

    if transformer.pipeline_model_parallel_size != 2:
        raise ValueError('PP2 global spec requires the actual PP2 transformer')
    view = copy(transformer)
    view.pipeline_model_parallel_size = 1
    view.virtual_pipeline_model_parallel_size = None
    spec = flash_next_hybrid_stack_spec(view)
    # The pinned Qwen4ExpHybridLayer drops Core's add_layer_offset=False
    # argument.  On stage 1 this would add 24 a second time (layers 49–72).
    # Replace both attention and GDN constructors with a PP-aware variant.
    spec.submodules.attention_layer.module = PP2QSALayer
    spec.submodules.gdn_layer.module = PP2HybridLayer
    return spec


def build_pp2_language_stage(config, pg_collection, *, stage, query_chunk=64):
    """Construct an actual 24-layer Core Hybrid stage from a PP1 config.

    The supplied PP1 config is copied and validated by the pinned family
    ``finalize`` implementation first.  Only the private validated copy's
    transformer is changed to PP2.  No HF weights are loaded, and the result
    is not a complete VL training model.  Caller must later bind distinct
    stage-zero PLE owners and final-stage MTP/head handling before use.
    """
    import contextlib
    import torch
    from megatron.bridge.models.common.logit_dtype import logit_dtype_kwarg
    from megatron.core.models.hybrid.hybrid_model import HybridModel
    from megatron.training.vocab_utils import calculate_padded_vocab_size

    from .pp2_layers import PP2QSALayer
    from .pp2_vl_model import PP2LanguageModel

    if pg_collection is None or getattr(pg_collection, 'pp', None) is None:
        raise ValueError('PP2 language stage requires an explicit PP group')
    if type(stage) is not int or stage not in (0, 1):
        raise ValueError('invalid PP2 stage')
    if pg_collection.pp.size() != 2 or pg_collection.pp.rank() != stage:
        raise ValueError('PP group rank/size disagrees with requested PP2 stage')
    if type(query_chunk) is not int or query_chunk < 1:
        raise ValueError('invalid QSA query chunk')

    cfg = deepcopy(config)
    cfg.finalize()
    t = cfg.transformer
    if (cfg.vocab_size is None or cfg.hybrid_stack_spec is not None
            or cfg.params_dtype != torch.bfloat16 or not cfg.bf16
            or t.pipeline_model_parallel_size != 1 or t.tensor_model_parallel_size != 1
            or t.context_parallel_size != 1 or t.expert_tensor_parallel_size != 1
            or t.sequence_parallel or t.mtp_num_layers is not None
            or getattr(t, 'fp8', None) is not None or getattr(t, 'fp4', None) is not None
            or t.moe_router_load_balancing_type != 'none' or t.moe_aux_loss_coeff != 0):
        raise ValueError('PP2 research requires the validated BF16 TP1/CP1/ETP1 base')
    layout = make_pp2_layout(stage=stage, num_layers=t.num_layers,
                             linear_attention_freq=t.linear_attention_freq,
                             ple_layer_ids=t.ple_layer_ids)
    t.pipeline_model_parallel_size = 2
    spec = global_pp2_hybrid_spec(t)
    vocab = cfg.vocab_size
    if cfg.should_pad_vocab:
        vocab = calculate_padded_vocab_size(vocab, cfg.make_vocab_size_divisible_by,
                                             cfg.tensor_model_parallel_size)
    context = torch.device('meta') if cfg.init_model_with_meta_device else contextlib.nullcontext()
    with context:
        model = PP2LanguageModel(
            config=t, hybrid_stack_spec=spec,
            hybrid_layer_pattern=cfg.hybrid_layer_pattern, vocab_size=vocab,
            max_sequence_length=cfg.seq_length, fp16_lm_cross_entropy=cfg.fp16_lm_cross_entropy,
            **logit_dtype_kwarg(HybridModel, cfg.logit_dtype),
            parallel_output=cfg.parallel_output,
            share_embeddings_and_output_weights=cfg.share_embeddings_and_output_weights,
            position_embedding_type=cfg.position_embedding_type, rotary_percent=cfg.rotary_percent,
            rotary_base=cfg.rotary_base, seq_len_interpolation_factor=cfg.seq_len_interpolation_factor,
            pre_process=layout.owns_vision_embedding, post_process=layout.owns_mtp_head,
            scatter_embedding_sequence_parallel=cfg.scatter_embedding_sequence_parallel,
            pg_collection=pg_collection, mrope_section=cfg.mrope_section)
    indices = check_pp2_local_layers(model.decoder.layers, layout=layout,
                                    qsa_layer_type=PP2QSALayer)
    for index in indices:
        model.decoder.layers[index].self_attention.indexer.requires_grad_(True)
    model.flash_qsa_layer_indices = indices
    model.flash_qsa_query_chunk = query_chunk
    model.flash_checkpoint_indices = ()
    model.flash_checkpoint_fn = None
    model.flash_pp2_layout = layout
    return model, cfg


def build_pp2_vl_stage(config, pg_collection, *, stage, query_chunk=64,
                       allow_unbound_ple_research=False):
    """Build a real but unregistered PP2 vision or MTP/output stage.

    Stage 0's PLE initially has the native placeholder owner, which is not
    safe for an actual PP2 forward.  The caller must explicitly acknowledge
    this and install the validated stage-0-only owner before execution.
    No HF loading, FSDP wrapping, schedule, or recovery is performed here.
    """
    import contextlib
    import torch
    from .pp2_mtp import build_pp2_mtp_adapter
    from .pp2_vl_model import PP2OutputStage, PP2VisionStage

    if stage == 0 and allow_unbound_ple_research is not True:
        raise ValueError('PP2 stage 0 requires an explicit stage-local PLE owner before training')
    language, cfg = build_pp2_language_stage(config, pg_collection, stage=stage,
                                             query_chunk=query_chunk)
    device = torch.device('meta') if cfg.init_model_with_meta_device else next(language.parameters()).device
    context = torch.device('meta') if cfg.init_model_with_meta_device else contextlib.nullcontext()
    with context:
        if stage == 0:
            model = PP2VisionStage(cfg, language, pg_collection)
            model.vision_model.to(dtype=cfg.params_dtype)
            model.flash_pp2_ple_owner_unbound = True
        else:
            mtp = build_pp2_mtp_adapter(language.config, pg_collection=pg_collection, device=device)
            model = PP2OutputStage(language, mtp, pg_collection)
    return model, cfg
