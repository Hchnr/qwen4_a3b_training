"""Dominant-operation FLOP estimate for Flash-Next full-parameter SFT.

This module does not read telemetry or claim benchmark success. Callers must
supply actual nonpadding operation counts, including routing and QSA geometry.
The returned FLOPs omit pointwise math, memory operations and recomputation and
include a documented GDN recurrence approximation. They are not a complete or
validated MFU acceptance metric.
"""

from collections import Counter
import math
from collections.abc import Mapping


def _integer(value, name, *, positive=False):
    if type(value) is not int or value < int(positive):
        raise ValueError(f"{name} must be a {'positive' if positive else 'nonnegative'} integer")
    return value


def _weight(shapes, name, ndim=None):
    try:
        shape = tuple(shapes[name])
    except KeyError as exc:
        raise ValueError(f"missing required weight {name}") from exc
    if not shape or (ndim is not None and len(shape) != ndim):
        raise ValueError(f"invalid shape for {name}: {shape}")
    for item in shape:
        _integer(item, f"{name} dimension", positive=True)
    return shape


def _elements(shapes, prefix, *names):
    return sum(math.prod(_weight(shapes, prefix + name)) for name in names)


def _count(obj, key):
    if not isinstance(obj, Mapping) or key not in obj:
        raise ValueError(f"missing workload count {key}")
    return _integer(obj[key], key)


def estimate(model, shapes, work, *, world_size, peak_bf16_tflops, seconds, engram_trainable):
    """Estimate dominant forward/backward model FLOPs and step MFU.

    ``model`` is the HF config with ``text_config`` and ``vision_config``.
    ``shapes`` maps HF checkpoint names to their full logical shapes. ``work``
    contains one entry per trunk layer in ``layers`` and a single ``mtp`` entry.
    Each entry gives real ``tokens`` and actual ``routed_assignments``. QSA
    entries additionally provide ``attention_pairs`` (visible selected token
    pairs), ``indexer_tokens`` (Q/K-projected tokens), ``candidate_block_pairs``
    (query/candidate-block scores), ``selected_block_pairs`` (student scores
    contributing to KL), and ``teacher_token_pairs`` (teacher Q/K products).
    ``lm_head_tokens`` and ``mtp_head_tokens`` count useful projected rows.
    ``vision`` specifies ``raw_patches``, ``attention_pairs`` (sum of squares
    per image frame) and ``merged_tokens``. Counts refer to the whole world and
    optimizer step, including all GA microbatches, with padding excluded.

    Routed and QSA counts must come from actual execution or verified geometry;
    do not infer them from physical sequence length. The caller supplies peak
    dense BF16 TFLOP/s per GPU and the synchronized slowest-rank step duration.
    ``engram_trainable`` must explicitly describe the actual n-gram table mode;
    when frozen, its key/value projections still train but their input-gradient
    matrix multiplies are omitted. Lookup and optimizer work are not counted.
    """
    if not isinstance(model, Mapping) or not isinstance(shapes, Mapping) or not isinstance(work, Mapping):
        raise ValueError("model, shapes, and work must be mappings")
    if type(engram_trainable) is not bool:
        raise ValueError('engram_trainable must be a boolean')
    try:
        t, v = model['text_config'], model['vision_config']
        layer_types = t['layer_types']
        num_layers = _integer(t['num_hidden_layers'], 'num_hidden_layers', positive=True)
        num_experts = _integer(t['num_experts'], 'num_experts', positive=True)
        topk = _integer(t['num_experts_per_tok'], 'num_experts_per_tok', positive=True)
        hidden = _integer(t['hidden_size'], 'hidden_size', positive=True)
        expert_width = _integer(t['moe_intermediate_size'], 'moe_intermediate_size', positive=True)
        vocab = _integer(t['vocab_size'], 'vocab_size', positive=True)
        hc = _integer(t['hc_count'], 'hc_count', positive=True)
        qwidth = _integer(t['num_attention_heads'], 'num_attention_heads', positive=True) * _integer(t['head_dim'], 'head_dim', positive=True)
        kvwidth = _integer(t['num_key_value_heads'], 'num_key_value_heads', positive=True) * t['head_dim']
        index_dim = _integer(t['indexer_head_dim'], 'indexer_head_dim', positive=True)
        index_heads = _integer(t['indexer_n_heads'], 'indexer_n_heads', positive=True)
        indexwidth = index_heads * index_dim
        index_rows = (index_heads + _integer(t['indexer_kv_heads'], 'indexer_kv_heads', positive=True)) * index_dim
        conv_elements = (2 * _integer(t['linear_key_head_dim'], 'linear_key_head_dim', positive=True)
                         * _integer(t['linear_num_key_heads'], 'linear_num_key_heads', positive=True)
                         + _integer(t['linear_value_head_dim'], 'linear_value_head_dim', positive=True)
                         * _integer(t['linear_num_value_heads'], 'linear_num_value_heads', positive=True)) * _integer(t['linear_conv_kernel_dim'], 'linear_conv_kernel_dim', positive=True)
        recurrence = 4 * _integer(t['linear_key_head_dim'], 'linear_key_head_dim', positive=True) * _integer(t['linear_value_head_dim'], 'linear_value_head_dim', positive=True) * _integer(t['linear_num_value_heads'], 'linear_num_value_heads', positive=True)
        vision_depth = _integer(v['depth'], 'vision depth', positive=True)
        vision_hidden = _integer(v['hidden_size'], 'vision hidden_size', positive=True)
        merge = _integer(v['spatial_merge_size'], 'spatial_merge_size', positive=True) ** 2
        ple_layers = tuple(t['ple_layer_ids'])
        mtp_layers = t['mtp_num_hidden_layers']
        layers_work, mtp_work, vision = work['layers'], work['mtp'], work['vision']
    except (KeyError, TypeError) as exc:
        raise ValueError(f"missing model configuration or workload field: {exc}") from exc
    if (not isinstance(layer_types, list) or len(layer_types) != num_layers
            or any(x not in ('linear_attention', 'full_attention') for x in layer_types)
            or not isinstance(layers_work, (list, tuple)) or len(layers_work) != num_layers
            or topk > num_experts or mtp_layers != 1
            or any(type(i) is not int or not 1 <= i <= num_layers for i in ple_layers)
            or len(set(ple_layers)) != len(ple_layers)):
        raise ValueError('invalid layer, expert, MTP or PLE configuration')
    _integer(world_size, 'world_size', positive=True)
    if (isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0
            or isinstance(peak_bf16_tflops, bool) or not isinstance(peak_bf16_tflops, (int, float))
            or not math.isfinite(peak_bf16_tflops) or peak_bf16_tflops <= 0):
        raise ValueError('seconds and peak BF16 TFLOP/s must be positive and finite')

    out = Counter()
    observed_tokens = None

    def layer(prefix, kind, stats, label):
        nonlocal observed_tokens
        tokens = _count(stats, 'tokens')
        assignments = _count(stats, 'routed_assignments')
        if assignments != tokens * topk:
            raise ValueError(f'{label} routed assignments do not match no-drop top-k')
        if label.startswith('trunk.'):
            if observed_tokens is None:
                observed_tokens = tokens
            elif observed_tokens != tokens:
                raise ValueError('trunk layers must count the same useful token positions')
        moe = prefix + 'mlp.'
        for name, expected in (('experts.gate_up_proj', (num_experts, 2 * expert_width, hidden)),
                               ('experts.down_proj', (num_experts, hidden, expert_width))):
            shape = _weight(shapes, moe + name, 3)
            if shape != expected:
                raise ValueError(f'{moe + name} expert shape mismatch')
            out['moe_routed'] += 6 * math.prod(shape[1:]) * assignments
        out['moe_shared_router'] += 6 * tokens * _elements(shapes, moe, 'gate.weight', 'shared_expert_gate.weight',
            'shared_expert.gate_proj.weight', 'shared_expert.up_proj.weight', 'shared_expert.down_proj.weight')
        for part in ('attn', 'mlp'):
            h = prefix + part + '_hyper_connection.'
            out['residual_mixers'] += 6 * tokens * _elements(shapes, h, 'input_mix_weight_down.weight',
                                                              'input_mix_weight_up.weight', 'block_inject_weight.weight')
        if kind == 'linear_attention':
            g = prefix + 'linear_attn.'
            if math.prod(_weight(shapes, g + 'conv1d.weight')) != conv_elements:
                raise ValueError(f'{label} GDN convolution shape mismatch')
            out['gdn_projection'] += 6 * tokens * _elements(shapes, g, 'in_proj_qkv.weight', 'in_proj_z.weight',
                                                              'in_proj_a.weight', 'in_proj_b.weight', 'out_proj.weight')
            out['gdn_convolution'] += 6 * tokens * _elements(shapes, g, 'conv1d.weight')
            out['gdn_recurrence_proxy'] += 6 * tokens * recurrence
        else:
            q = prefix + 'self_attn.'
            pairs = _count(stats, 'attention_pairs')
            index_tokens = _count(stats, 'indexer_tokens')
            candidate = _count(stats, 'candidate_block_pairs')
            selected = _count(stats, 'selected_block_pairs')
            teacher = _count(stats, 'teacher_token_pairs')
            if (index_tokens > tokens or selected > candidate or teacher > pairs
                    or (candidate and not index_tokens) or (tokens == 0 and (pairs or candidate or teacher))):
                raise ValueError(f'{label} has inconsistent QSA workload counts')
            for name, expected in (('q_proj.weight', (2*qwidth, hidden)), ('k_proj.weight', (kvwidth, hidden)),
                                   ('v_proj.weight', (kvwidth, hidden)), ('o_proj.weight', (hidden, qwidth)),
                                   ('indexer.index_qk_proj.weight', (index_rows, hidden))):
                if _weight(shapes, q + name, 2) != expected:
                    raise ValueError(f'{q + name} projection shape mismatch')
            out['qsa_projection'] += 6 * tokens * _elements(shapes, q, 'q_proj.weight', 'k_proj.weight', 'v_proj.weight', 'o_proj.weight')
            out['qsa_attention'] += 12 * qwidth * pairs
            # Indexer input is detached. Projection computes forward + weight
            # gradient. Candidate scores run forward; selected scores contribute
            # Q/K gradients. Teacher Q/K are detached, so only forward is counted.
            out['qsa_indexer_projection'] += 4 * index_tokens * _elements(shapes, q + 'indexer.', 'index_qk_proj.weight')
            out['qsa_indexer_scores'] += 2 * indexwidth * (candidate + 2 * selected)
            out['qsa_teacher_qk'] += 2 * qwidth * teacher

    for i, (kind, stats) in enumerate(zip(layer_types, layers_work, strict=True)):
        prefix = f'model.language_model.layers.{i}.'
        layer(prefix, kind, stats, f'trunk.{i}')
        if i + 1 in ple_layers:
            p = prefix + 'ple.'
            # Frozen lookup outputs do not require gradients: projection weight
            # gradients still run, but projection input gradients do not.
            ple_tokens = _count(stats, 'tokens')
            projection_factor = 6 if engram_trainable else 4
            out['ple'] += projection_factor * ple_tokens * _elements(shapes, p, 'key_proj.weight', 'value_proj.weight')
            out['ple'] += 6 * ple_tokens * (_elements(shapes, p, 'conv1d.weight') + hc * hidden)
    mtp_tokens = _count(mtp_work, 'tokens')
    if mtp_tokens > observed_tokens:
        raise ValueError('MTP useful positions exceed trunk useful positions')
    layer('mtp.layers.0.', 'full_attention', mtp_work, 'mtp.0')
    out['mtp_fusion'] += 6 * mtp_tokens * (_elements(shapes, 'mtp.', 'fc_embedding.weight') + hc * _elements(shapes, 'mtp.', 'fc_hidden.weight'))
    for prefix, tokens in [('model.language_model.hyper_connection_mixer.', observed_tokens), ('mtp.hyper_connection_mixer.', mtp_tokens)]:
        out['residual_mixers'] += 6 * tokens * _elements(shapes, prefix, 'input_mix_weight_down.weight', 'input_mix_weight_up.weight')
    if _weight(shapes, 'lm_head.weight', 2) != (vocab, hidden):
        raise ValueError('LM head shape mismatch')
    head = _elements(shapes, '', 'lm_head.weight')
    head_tokens, mtp_head_tokens = _count(work, 'lm_head_tokens'), _count(work, 'mtp_head_tokens')
    if head_tokens > observed_tokens or mtp_head_tokens > mtp_tokens:
        raise ValueError('head positions exceed useful input positions')
    out['lm_head'] += 6 * head * head_tokens
    out['mtp_lm_head'] += 6 * head * mtp_head_tokens

    raw, vpairs, merged = (_count(vision, k) for k in ('raw_patches', 'attention_pairs', 'merged_tokens'))
    if raw != merged * merge or (raw == 0) != (vpairs == 0) or vpairs < raw:
        raise ValueError('vision patch, merge and attention counts disagree')
    out['vision_patch_projection'] += 4 * raw * _elements(shapes, 'model.visual.patch_embed.', 'proj.weight')
    for i in range(vision_depth):
        p = f'model.visual.blocks.{i}.'
        out['vision_linear'] += 6 * raw * _elements(shapes, p, 'attn.qkv.weight', 'attn.proj.weight', 'mlp.linear_fc1.weight', 'mlp.linear_fc2.weight')
    out['vision_attention'] += 12 * vision_hidden * vision_depth * vpairs
    out['vision_merger'] += 6 * merged * _elements(shapes, 'model.visual.merger.', 'linear_fc1.weight', 'linear_fc2.weight')
    total = sum(out.values())
    if total <= 0:
        raise ValueError('workload must contain useful model computation')
    return {'dominant_flops': total, 'dominant_flops_by_component': dict(sorted(out.items())),
            'estimated_mfu_percent': 100 * total / (world_size * peak_bf16_tflops * 1e12 * seconds),
            'world_size': world_size, 'peak_bf16_tflops_per_gpu': peak_bf16_tflops, 'seconds': seconds,
            'engram_trainable': engram_trainable,
            'acceptance_ready': False,
            'limitations': ['dominant-operation estimate, not a validated complete model FLOP count',
                            'GDN recurrence uses the existing Megatron proxy',
                            'excludes pointwise, normalization, lookup, scatter, optimizer updates, KL reductions and recomputation',
                            'indexer backward counts selected block scores rather than hardware-dense gradient work']}
