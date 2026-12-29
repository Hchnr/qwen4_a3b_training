"""Bridge mappings for the single Flash-Next MTP layer.

The upstream Bridge drops MTP.  These mappings are deliberately independent of
bridge registration, model construction, and checkpoint loading.  They can be
added to the base registry after a model with the matching module paths is
built; they do not enable the unfinished training path.
"""


def mtp_mappings(*, root="mtp"):
    """Map all 31 HF MTP tensors to a project MTP module.

    The expected project layout is ``<root>.fusion`` for MTPInputFusion,
    ``<root>.decoder.layers.0`` for a Qwen4-Exp QSA/MoE layer, and
    ``<root>.decoder.final_norm`` for the MTP output mixer. Both grouped and
    sequential per-expert Megatron layouts are supported. The HF source is the
    packed-expert Qwen3.8-Flash-Next checkpoint at ``mtp.layers.0``.
    """
    if not isinstance(root, str) or not root or any(not part or not part.isidentifier() for part in root.split('.')):
        raise ValueError("root must be a nonempty concrete module path")
    from megatron.bridge.conversion.param_mapping import (
        AutoMapping, FusedExpertMapping, FusedGatedExpertMapping,
        GatedMLPMapping, QKVMapping, ReplicatedMapping,
    )

    # SharedExpertMLP is column-parallel for FC1, with the FC2 child detected
    # by its own row-parallel type. This matches the pinned Qwen4-Exp bridge.
    AutoMapping.register_module_type("SharedExpertMLP", "column")
    layer = f"{root}.decoder.layers.0"
    hf = "mtp.layers.0"
    result = []
    for name in ("pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight",
                 "fc_embedding.weight", "fc_hidden.weight"):
        result.append(ReplicatedMapping(f"{root}.fusion.{name}", f"mtp.{name}"))
    for name in ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight"):
        result.append(ReplicatedMapping(f"{root}.decoder.final_norm.{name}", f"mtp.hyper_connection_mixer.{name}"))
    for source, target in (("self_attention_hyper_connection", "attn_hyper_connection"),
                           ("mlp_hyper_connection", "mlp_hyper_connection")):
        for name in ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight",
                     "block_inject_weight.weight"):
            result.append(ReplicatedMapping(f"{layer}.{source}.{name}", f"{hf}.{target}.{name}"))
    for name, source in (("q_layernorm.weight", "q_norm.weight"),
                         ("k_layernorm.weight", "k_norm.weight"),
                         ("linear_proj.weight", "o_proj.weight")):
        result.append(AutoMapping(f"{layer}.self_attention.{name}", f"{hf}.self_attn.{source}"))
    result.append(QKVMapping(f"{layer}.self_attention.linear_qkv.weight",
                             q=f"{hf}.self_attn.q_proj.weight", k=f"{hf}.self_attn.k_proj.weight",
                             v=f"{hf}.self_attn.v_proj.weight"))
    for name in ("index_qk_proj.weight", "q_layernorm.weight", "k_layernorm.weight"):
        result.append(ReplicatedMapping(f"{layer}.self_attention.indexer.{name}",
                                        f"{hf}.self_attn.indexer.{name}"))
    result.extend([
        AutoMapping(f"{layer}.mlp.router.weight", f"{hf}.mlp.gate.weight"),
        GatedMLPMapping(f"{layer}.mlp.shared_experts.linear_fc1.weight",
                        gate=f"{hf}.mlp.shared_expert.gate_proj.weight",
                        up=f"{hf}.mlp.shared_expert.up_proj.weight"),
        AutoMapping(f"{layer}.mlp.shared_experts.linear_fc2.weight", f"{hf}.mlp.shared_expert.down_proj.weight"),
        ReplicatedMapping(f"{layer}.mlp.shared_experts.gate_weight", f"{hf}.mlp.shared_expert_gate.weight"),
    ])
    for expert in ("experts.linear_fc1.weight*", "experts.local_experts.*.linear_fc1.weight"):
        result.append(FusedGatedExpertMapping(f"{layer}.mlp.{expert}", f"{hf}.mlp.experts.gate_up_proj"))
    for expert in ("experts.linear_fc2.weight*", "experts.local_experts.*.linear_fc2.weight"):
        result.append(FusedExpertMapping(f"{layer}.mlp.{expert}", f"{hf}.mlp.experts.down_proj"))
    return result


def extend_mtp_registry(base_registry, *, root="mtp"):
    """Create a registry containing the base mappings and the MTP mappings."""
    from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry

    extra = mtp_mappings(root=root)
    base = list(base_registry.mappings)
    duplicate = {x.megatron_param for x in base} & {x.megatron_param for x in extra}
    if duplicate:
        raise ValueError(f"MTP model paths already have mappings: {sorted(duplicate)}")
    # A registry with initialized groups must not silently lose its bindings.
    if getattr(base_registry, "_pg_collection", None) is not None:
        raise ValueError("extend MTP mappings before binding process groups")
    return MegatronMappingRegistry(*base, *extra)
