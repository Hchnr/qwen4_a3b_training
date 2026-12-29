"""Prepare compact Q/K heads for the pinned FLA grouped-value Gated DeltaNet."""

from functools import partial


def _prepare_grouped_inputs(module, normalize, qkv, gate, A_log_local_cp, dt_bias_local_cp,
                            batch, seq_len, *gate_feats, cp_size_headwise=1, strided_gate=False,
                            packed_qk_backward=False):
    if cp_size_headwise != 1:
        raise ValueError("Grouped GDN input preparation expects CP1")
    qk, value = qkv.split((2 * module.qk_dim_local_tp, module.v_dim_local_tp), dim=-1)
    qk = qk.reshape(batch, seq_len, 2 * module.num_key_heads, module.key_head_dim)
    if packed_qk_backward:
        # The selected FlashQLA adapter owns normalization so autograd can
        # return both input gradients in a single QK tensor.
        query, key = qk.contiguous(), None
    else:
        query, key = normalize(qk.contiguous()).chunk(2, dim=2)
        query, key = query.contiguous(), key.contiguous()
    value = value.reshape(batch, seq_len, module.num_value_heads, module.value_head_dim)
    decay, gates = module._compute_gates(A_log_local_cp, dt_bias_local_cp, batch, seq_len, *gate_feats)
    return {
        "q": query, "k": key, "v": value.contiguous(),
        "g": decay.contiguous(), "gate": gate if strided_gate else gate.contiguous(), **gates,
    }


def enable_fla_grouped_value_heads(models):
    """Keep 16 Q/K heads for FLA's 32-value-head kernel in each language GDN."""
    from megatron.core.jit import jit_fuser
    from megatron.core.ssm.gated_delta_net import GatedDeltaNet
    from megatron.core.ssm.gated_delta_net.common import l2norm

    model, = models
    modules = [m for m in model.language_model.modules() if type(m) is GatedDeltaNet]
    if len(modules) != 24:
        raise ValueError(f"Expected the 24 Qwen3.5-9B GatedDeltaNet layers, found {len(modules)}")
    prepare = jit_fuser(_prepare_grouped_inputs)
    for module in modules:
        if (module.gdn_backend != "fla" or module.gdn_pre_gated_delta_rule_fusion
                or not module.use_qk_l2norm or module.config.deterministic_mode
                or (module.num_key_heads, module.num_value_heads, module.tp_size, module.cp_size) != (16, 32, 1, 1)):
            raise ValueError("Grouped heads require the normalized, unfused Qwen3.5-9B FLA input path")
        module._prepare_input_for_gated_delta_rule = partial(prepare, module, l2norm)
    return models
