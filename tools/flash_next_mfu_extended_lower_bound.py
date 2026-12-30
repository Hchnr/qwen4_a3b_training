#!/usr/bin/env python3
"""Conditional lower bound from observed expert and trunk-linear operations.

This extends, rather than replaces, ``flash_next_mfu_lower_bound.py``. Its
input bundle must include independently collected per-rank parameter reports,
expert routing and forward/weight-gradient row observations for every measured
step. A declaration in a JSON file is not proof of provenance or execution:
callers must independently bind observations to the immutable production code,
model, actual operator trace, unreplicated topology and coordinator timing.

Only forward plus weight-gradient matrix multiplies are counted, at four
FLOPs per matrix weight and useful row. Input gradients, recomputation, MTP,
head, vision, GDN recurrence, attention scores, indexer and all pointwise
operations are deliberately excluded. No result is a complete model MFU or an
acceptance verdict; absent or ambiguous required evidence is an error.
"""

import argparse
import json
import math
import re
from pathlib import Path

from flash_next_mfu_lower_bound import _nat, conditional_lower_bound


def _shape(shapes, name, expected):
    value = shapes.get(name)
    if not isinstance(value, (list, tuple)) or any(type(x) is not int or x < 1 for x in value):
        raise ValueError(f'missing or invalid HF shape: {name}')
    if tuple(value) != tuple(expected):
        raise ValueError(f'wrong HF shape: {name}')
    return math.prod(expected)


def _sha(value, field):
    if not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{64}', value) is None:
        raise ValueError(f'{field} must be a lowercase SHA256')
    return value


def _matrix_groups(model, shapes):
    """HF logical shapes mapped to distinct native whole-weight groups."""
    text = model['text_config']
    layers = _nat(text['num_hidden_layers'], 'num_hidden_layers', minimum=1)
    hidden = _nat(text['hidden_size'], 'hidden_size', minimum=1)
    shared = _nat(text['shared_expert_intermediate_size'], 'shared_expert_intermediate_size', minimum=1)
    kinds = text['layer_types']
    ple_layers = text['ple_layer_ids']
    if (not isinstance(kinds, list) or len(kinds) != layers
            or any(k not in ('linear_attention', 'full_attention') for k in kinds)
            or not isinstance(ple_layers, list) or any(type(i) is not int or not 1 <= i <= layers for i in ple_layers)
            or len(set(ple_layers)) != len(ple_layers)):
        raise ValueError('invalid model layer types or PLE layer IDs')
    qwidth = (_nat(text['num_attention_heads'], 'num_attention_heads', minimum=1)
              * _nat(text['head_dim'], 'head_dim', minimum=1))
    kvwidth = _nat(text['num_key_value_heads'], 'num_key_value_heads', minimum=1) * text['head_dim']
    gdn_key = (_nat(text['linear_num_key_heads'], 'linear_num_key_heads', minimum=1)
               * _nat(text['linear_key_head_dim'], 'linear_key_head_dim', minimum=1))
    gdn_value_heads = _nat(text['linear_num_value_heads'], 'linear_num_value_heads', minimum=1)
    gdn_value = gdn_value_heads * _nat(text['linear_value_head_dim'], 'linear_value_head_dim', minimum=1)
    hc = _nat(text['hc_count'], 'hc_count', minimum=1)
    embed = _nat(text['ple_embed_dim'], 'ple_embed_dim', minimum=1)
    groups = {}
    used_hf = set()

    def add(native, component, specs):
        if native in groups:
            raise ValueError(f'duplicate native parameter: {native}')
        size = 0
        for key, shape in specs:
            if key in used_hf:
                raise ValueError(f'duplicate logical parameter: {key}')
            used_hf.add(key)
            size += _shape(shapes, key, shape)
        groups[native] = {'component': component, 'elements': size}

    for layer, kind in enumerate(kinds):
        hf = f'model.language_model.layers.{layer}.'
        native = f'language_model.decoder.layers.{layer}.'
        shared_hf = hf + 'mlp.shared_expert.'
        shared_native = native + 'mlp.shared_experts.'
        add(shared_native + 'linear_fc1.weight', 'shared_expert', [
            (shared_hf + 'gate_proj.weight', (shared, hidden)),
            (shared_hf + 'up_proj.weight', (shared, hidden))])
        add(shared_native + 'linear_fc2.weight', 'shared_expert', [
            (shared_hf + 'down_proj.weight', (hidden, shared))])
        if kind == 'linear_attention':
            p = hf + 'linear_attn.'
            add(native + 'self_attention.in_proj.weight', 'gdn_projection', [
                (p + 'in_proj_qkv.weight', (2 * gdn_key + gdn_value, hidden)),
                (p + 'in_proj_z.weight', (gdn_value, hidden)),
                (p + 'in_proj_a.weight', (gdn_value_heads, hidden)),
                (p + 'in_proj_b.weight', (gdn_value_heads, hidden))])
            add(native + 'self_attention.out_proj.weight', 'gdn_projection', [
                (p + 'out_proj.weight', (hidden, gdn_value))])
        else:
            p = hf + 'self_attn.'
            add(native + 'self_attention.linear_qkv.weight', 'qsa_projection', [
                (p + 'q_proj.weight', (2 * qwidth, hidden)),
                (p + 'k_proj.weight', (kvwidth, hidden)),
                (p + 'v_proj.weight', (kvwidth, hidden))])
            add(native + 'self_attention.linear_proj.weight', 'qsa_projection', [
                (p + 'o_proj.weight', (hidden, qwidth))])
        if layer + 1 in ple_layers:
            p = hf + 'ple.'
            q = native + 'per_layer_embedding.'
            add(q + 'key_proj.weight', 'ple_projection', [(p + 'key_proj.weight', (hc * hidden, embed))])
            add(q + 'value_proj.weight', 'ple_projection', [(p + 'value_proj.weight', (hidden, embed))])
    return groups


def _validate_reports(bundle, groups):
    w, text = bundle['window'], bundle['model']['text_config']
    world = w['world_size']
    ep = _nat(w['ep'], 'ep', minimum=1)
    experts = _nat(text['num_experts'], 'num_experts', minimum=1)
    if world % ep or experts % ep:
        raise ValueError('unsupported expert-parallel topology')
    local = experts // ep
    ple_layers = text['ple_layer_ids']
    if len(ple_layers) != 1:
        raise ValueError('frozen Engram validation requires exactly one PLE layer')
    layer_index = ple_layers[0] - 1
    shard_count = _nat(text['split_ngram_parts'], 'split_ngram_parts', minimum=1)
    hf_ple = f'model.language_model.layers.{layer_index}.ple.ple_embedding.ngram_embedding.'
    expected_rows, embedding_width = 0, None
    for index in range(shard_count):
        shape = bundle['shapes'].get(hf_ple + f'shard_{index}.weight')
        if (not isinstance(shape, (list, tuple)) or len(shape) != 2
                or any(type(v) is not int or v < 1 for v in shape)):
            raise ValueError('missing or invalid frozen Engram source shard shape')
        if embedding_width is None:
            embedding_width = shape[1]
        if shape[1] != embedding_width:
            raise ValueError('Engram source shard widths disagree')
        expected_rows += shape[0]
    reports = bundle['parameter_reports']
    if not isinstance(reports, list) or len(reports) != world:
        raise ValueError('requires one parameter report per rank')
    ranks, ep_counts, table_ranges = set(), [0] * ep, []
    for report in reports:
        rank = _nat(report['rank'], 'parameter rank')
        ep_rank = _nat(report['expert_parallel_rank'], 'expert_parallel_rank')
        if rank >= world or rank in ranks or ep_rank >= ep:
            raise ValueError('invalid or duplicate parameter rank')
        ranks.add(rank)
        ep_counts[ep_rank] += 1
        expected_ids = list(range(ep_rank * local, (ep_rank + 1) * local))
        if report['expert_global_ids'] != expected_ids:
            raise ValueError('expert local-to-global ownership is missing or inconsistent')
        trainable, frozen = report['trainable'], report['frozen']
        if not isinstance(trainable, dict) or not isinstance(frozen, dict):
            raise ValueError('invalid trainability report')
        table_name = (f'language_model.decoder.layers.{layer_index}.per_layer_embedding.'
                      'ple_embedding.ngram_embedding.weight')
        table = report.get('frozen_engram')
        if not isinstance(table, dict) or table.get('name') != table_name:
            raise ValueError('missing frozen Engram report')
        rows = table.get('global_rows')
        if (not isinstance(rows, list) or len(rows) != 2
                or any(type(v) is not int or v < 0 for v in rows) or rows[1] <= rows[0]
                or rows[1] > expected_rows or table.get('shape') != [rows[1] - rows[0], embedding_width]
                or table.get('dtype') != 'torch.bfloat16' or table.get('device') != 'cpu'
                or table.get('optimizer_alias_found') is not False
                or table.get('host_optimizer_found') is not False
                or table_name in trainable or type(frozen.get(table_name)) is not int
                or frozen[table_name] != (rows[1] - rows[0]) * embedding_width):
            raise ValueError('invalid, trainable, duplicated or wrong-geometry frozen Engram shard')
        table_ranges.append(tuple(rows))
        for name, group in groups.items():
            if name in frozen or type(trainable.get(name)) is not int or trainable[name] != group['elements']:
                raise ValueError(f'missing, frozen or wrong trainable matrix: rank={rank} {name}')
        h, inner = text['hidden_size'], text['moe_intermediate_size']
        for layer in range(text['num_hidden_layers']):
            p = f'language_model.decoder.layers.{layer}.mlp.experts.'
            for i in range(local):
                for suffix, expected in ((f'linear_fc1.weight{i}', 2 * inner * h),
                                         (f'linear_fc2.weight{i}', inner * h)):
                    name = p + suffix
                    if name in frozen or type(trainable.get(name)) is not int or trainable[name] != expected:
                        raise ValueError(f'missing, frozen or wrong expert shard: rank={rank} {name}')
    if ranks != set(range(world)) or ep_counts != [world // ep] * ep:
        raise ValueError('incomplete or unbalanced expert rank ownership')
    table_ranges.sort()
    if (table_ranges[0][0] != 0 or table_ranges[-1][1] != expected_rows
            or any(left[1] != right[0] for left, right in zip(table_ranges, table_ranges[1:]))):
        raise ValueError('frozen Engram shards overlap or do not cover all source rows')


def _observe_dtype(item):
    for name in ('forward_activation_dtype', 'forward_weight_dtype',
                 'weight_grad_activation_dtype', 'weight_grad_output_grad_dtype'):
        if item.get(name) != 'bf16':
            raise ValueError(f'missing or non-BF16 matrix operand: {name}')


def conditional_extended_lower_bound(bundle):
    # Base validator owns topology, 50-step timing, trace and no-drop route checks.
    base = conditional_lower_bound(bundle)
    w, text = bundle['window'], bundle['model']['text_config']
    world, ga = w['world_size'], w['gradient_accumulation']
    source_sha = _sha(bundle['source_manifest_sha256'], 'source_manifest_sha256')
    _sha(bundle['model_inventory_sha256'], 'model_inventory_sha256')
    groups = _matrix_groups(bundle['model'], bundle['shapes'])
    _validate_reports(bundle, groups)
    totals = {'shared_expert': 0, 'gdn_projection': 0, 'qsa_projection': 0, 'ple_projection': 0}
    total_useful = 0

    for step in bundle['steps']:
        iteration = step['iteration']
        slots = range((iteration - 1) * ga, iteration * ga)
        traces = {(row['rank'], row['global_id']): row for row in step['traces']}
        by_rank = {}
        observations = step['matrix_observations']
        if not isinstance(observations, list) or len(observations) != world:
            raise ValueError('requires matrix observations from every rank and step')
        for row in observations:
            rank = _nat(row['rank'], 'observation rank')
            if rank >= world or rank in by_rank or row['iteration'] != iteration:
                raise ValueError('invalid, duplicate, or wrong-step observation rank')
            if row['source_manifest_sha256'] != source_sha:
                raise ValueError('observation source does not match run snapshot')
            _sha(row['operator_trace_sha256'], 'operator_trace_sha256')
            by_rank[rank] = row
        if set(by_rank) != set(range(world)):
            raise ValueError('missing observation rank')

        expert_totals = {layer: {'fc1': 0, 'fc2': 0} for layer in range(text['num_hidden_layers'])}
        for rank, row in by_rank.items():
            rank_traces = [traces[rank, slot] for slot in slots]
            # The original validator permits missing physical fields; this
            # stricter path needs explicit physical and padding observations.
            if any('physical_sequence_length' not in trace or 'padding_tokens' not in trace for trace in rank_traces):
                raise ValueError('physical row and padding evidence is required')
            useful = sum(trace['sequence_length'] for trace in rank_traces)
            physical = sum(trace['physical_sequence_length'] for trace in rank_traces)
            total_useful += useful
            matrices = row['matrices']
            if not isinstance(matrices, list):
                raise ValueError('matrix observations must be a list')
            seen = {}
            for item in matrices:
                name = item['name']
                if name not in groups or name in seen:
                    raise ValueError('duplicate or unexpected matrix observation')
                _observe_dtype(item)
                if (_nat(item['primary_forward_rows'], 'primary_forward_rows') != physical
                        or _nat(item['weight_grad_rows'], 'weight_grad_rows') != physical):
                    raise ValueError(f'matrix rows do not match physical input: {name}')
                seen[name] = item
            if set(seen) != set(groups):
                raise ValueError('missing matrix observation')
            for group in groups.values():
                totals[group['component']] += 4 * useful * group['elements']

            experts = row['experts']
            if not isinstance(experts, list) or len(experts) != text['num_hidden_layers']:
                raise ValueError('requires local expert observations for every trunk layer')
            seen_layers = set()
            for item in experts:
                layer = _nat(item['layer'], 'expert observation layer')
                if layer >= text['num_hidden_layers'] or layer in seen_layers:
                    raise ValueError('duplicate or invalid expert observation layer')
                seen_layers.add(layer)
                for key in ('fc1', 'fc2'):
                    op = item[key]
                    _observe_dtype(op)
                    forward = _nat(op['primary_forward_rows'], 'expert forward rows')
                    backward = _nat(op['weight_grad_rows'], 'expert weight-gradient rows')
                    if forward != backward:
                        raise ValueError('expert forward/weight-gradient rows disagree')
                    expert_totals[layer][key] += forward
        for layer, counts in expert_totals.items():
            # Do not assume router row order; validate stable names and find by name.
            actual = sum(next(item['actual_assignments'] for item in router['layers']
                              if item['layer'] == f'trunk.{layer}') for router in step['routers'])
            if counts['fc1'] != actual or counts['fc2'] != actual:
                raise ValueError(f'global routed rows and expert observations disagree: layer={layer}')

    expert_flops = base['lower_bound_flops']
    total = expert_flops + sum(totals.values())
    seconds = base['window_seconds']
    percent = 100 * total / (world * base['peak_bf16_tflops_per_gpu'] * 1e12 * seconds)
    return {'kind': 'CONDITIONAL_OBSERVED_EXPERT_AND_TRUNK_LINEAR_LOWER_BOUND',
            'acceptance_ready': False, 'lower_bound_flops': total,
            'lower_bound_percent': percent,
            'lower_bound_flops_by_component': {'routed_expert': expert_flops, **totals},
            'window_seconds': seconds, 'world_size': world,
            'peak_bf16_tflops_per_gpu': base['peak_bf16_tflops_per_gpu'],
            'total_useful_token_rows': total_useful, 'total_useful_assignments': base['total_useful_assignments'],
            'source_manifest_sha256': source_sha, 'model_inventory_sha256': bundle['model_inventory_sha256'],
            'excluded': ['all input gradients', 'recomputation', 'MTP', 'LM/MTP head', 'vision',
                         'QSA attention and indexer', 'GDN recurrence', 'normalization and pointwise work',
                         'router and residual mixer', 'optimizer'],
            'requires_external_verification': [
                'source and model hashes identify the actual immutable run and HF inventory',
                'per-rank reports genuinely establish trainable parameters and expert ownership',
                'operator trace hashes and row/dtype observations correspond to actual non-recomputed operations',
                'all rank traces, token masks, routing and coordinator timing come from the same successful window',
                'actual GPU non-structured-sparse BF16 peak and workload semantics',
                'training, checkpoint/recovery and data correctness gates']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    args = parser.parse_args()
    print(json.dumps(conditional_extended_lower_bound(json.loads(args.bundle.read_text())), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
