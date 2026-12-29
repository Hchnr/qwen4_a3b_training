"""Prepare compact Q/K heads for the pinned FLA grouped-value Gated DeltaNet."""

from functools import partial


def _prepare_grouped_inputs(module, normalize, qkv, gate, A_log_local_cp, dt_bias_local_cp,
                            batch, seq_len, *gate_feats, cp_size_headwise=1, strided_gate=False):
    if cp_size_headwise != 1:
        raise ValueError("Grouped GDN input preparation expects CP1")
    qk, value = qkv.split((2 * module.qk_dim_local_tp, module.v_dim_local_tp), dim=-1)
    qk = qk.reshape(batch, seq_len, 2 * module.num_key_heads, module.key_head_dim)
    query, key = normalize(qk.contiguous()).chunk(2, dim=2)
    value = value.reshape(batch, seq_len, module.num_value_heads, module.value_head_dim)
    decay, gates = module._compute_gates(A_log_local_cp, dt_bias_local_cp, batch, seq_len, *gate_feats)
    return {
        "q": query.contiguous(), "k": key.contiguous(), "v": value.contiguous(),
        "g": decay.contiguous(), "gate": gate if strided_gate else gate.contiguous(), **gates,
    }


def enable_fla_grouped_value_heads(models):
    """Keep 16 Q/K heads for FLA's 32-value-head kernel in each language GDN."""
    from megatron.core.jit import jit_fuser
    from megatron.core.ssm.gated_delta_net import GatedDeltaNet
    from megatron.core.ssm.gated_delta_net.common import l2norm

    model, = models
    modules = [m for m in model.language_model.modules() if type(m) is GatedDeltaNet]
    decoder_layers = getattr(getattr(model.language_model, "decoder", None), "layers", None)
    expected = len(decoder_layers) * 3 // 8 if decoder_layers is not None else 24
    if len(modules) != expected:
        raise ValueError(f"Expected the {expected} dense Qwen3.5/Qwen3.8 GatedDeltaNet layers, found {len(modules)}")
    prepare = jit_fuser(_prepare_grouped_inputs)
    for module in modules:
        if (module.gdn_backend != "fla" or module.gdn_pre_gated_delta_rule_fusion
                or not module.use_qk_l2norm or module.config.deterministic_mode
                or module.num_key_heads != 16 or module.num_value_heads <= module.num_key_heads
                or module.num_value_heads % module.num_key_heads
                or (module.tp_size, module.cp_size) != (1, 1)):
            raise ValueError("Grouped heads require the normalized, unfused dense Qwen3.5/Qwen3.8 FLA input path")
        module._prepare_input_for_gated_delta_rule = partial(prepare, module, l2norm)
    return models
