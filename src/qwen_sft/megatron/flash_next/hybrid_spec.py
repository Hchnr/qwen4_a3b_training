"""Build a project-side hybrid layer spec without changing the pinned Bridge.

This only changes construction specs. The native HybridStack still discards
per-layer KL outputs, so this factory does not install itself in a model or
remove the training guard.
"""

from copy import deepcopy


def flash_next_hybrid_stack_spec(config):
    """Copy the pinned spec and select explicit-KL classes only for QSA layers.

    The original pinned spec aliases the attention and GDN template objects.
    Copy the attention template separately before replacing its per-layer QSA
    classes, otherwise GDN construction and the PLE layer can be changed too.
    """
    from megatron.bridge.models.qwen.qwen4_exp.modeling.layer_specs import get_qwen4_exp_hybrid_stack_spec
    from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import QwenSparseSelfAttention
    from megatron.core.transformer.identity_op import IdentityOp
    from .qsa_attention import FlashNextQSAAttention
    from .qsa_layer import FlashNextQSALayer

    if (config.pipeline_model_parallel_size != 1 or config.context_parallel_size != 1
            or config.tensor_model_parallel_size != 1 or config.expert_tensor_parallel_size != 1
            or not config.qsa_indexer_n_heads or config.mtp_num_layers is not None):
        raise ValueError('Flash-Next hybrid spec requires TP=PP=CP=ETP=1, QSA and no native MTP')
    native = get_qwen4_exp_hybrid_stack_spec(config)
    result = deepcopy(native)
    attention = deepcopy(result.submodules.attention_layer)
    if not isinstance(attention.params, dict) or 'layer_specs' not in attention.params:
        raise ValueError('Pinned hybrid attention template lacks its layer specs')
    specs = attention.params['layer_specs']
    if len(specs) != config.num_layers:
        raise ValueError('Pinned hybrid layer-spec count differs from the decoder configuration')
    replaced = []
    for index, layer in enumerate(specs):
        sub = layer.submodules
        attn = getattr(sub, 'self_attention', None)
        if getattr(attn, 'module', None) is QwenSparseSelfAttention:
            if sub.per_layer_embedding is not IdentityOp:
                raise ValueError('QSA and PLE may not share a layer in this adapter')
            attn.module = FlashNextQSAAttention
            replaced.append(index)
    if not replaced:
        raise ValueError('Pinned hybrid spec has no QSA layers')
    attention.module = FlashNextQSALayer
    result.submodules.attention_layer = attention
    return result
