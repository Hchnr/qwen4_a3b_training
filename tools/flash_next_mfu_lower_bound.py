#!/usr/bin/env python3
"""Conditional routed-expert FLOP lower bound; never an acceptance verdict.

Input is an evidence bundle, not attestation. Callers must independently verify
that records are authentic, every expert forward and weight-gradient GEMM ran
in BF16, and a single coordinator's monotonic interval encloses *all* work on
all ranks. Recompute and all other model operations are deliberately omitted.
The interval must include data loading, communication, optimizer and waits.
"""

import argparse
import json
import math
from pathlib import Path


def _nat(value, name, *, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def conditional_lower_bound(bundle):
    """Compute an arithmetic lower bound conditional on independently checked evidence."""
    t = bundle['model']['text_config']
    n = _nat(t['num_hidden_layers'], 'layers', minimum=1)
    experts = _nat(t['num_experts'], 'experts', minimum=1)
    topk = _nat(t['num_experts_per_tok'], 'topk', minimum=1)
    hidden = _nat(t['hidden_size'], 'hidden', minimum=1)
    intermediate = _nat(t['moe_intermediate_size'], 'expert width', minimum=1)
    if topk > experts:
        raise ValueError('topk exceeds number of experts')
    shapes = bundle['shapes']
    # These HF logical shapes capture one full gate/up and down weight per
    # expert. The calculation counts only one expert's two GEMMs per assignment.
    for i in range(n):
        prefix = f'model.language_model.layers.{i}.mlp.experts.'
        if tuple(shapes[prefix + 'gate_up_proj']) != (experts, 2 * intermediate, hidden):
            raise ValueError(f'layer {i} gate/up shape mismatch')
        if tuple(shapes[prefix + 'down_proj']) != (experts, hidden, intermediate):
            raise ValueError(f'layer {i} down shape mismatch')
    w = bundle['window']
    world = _nat(w['world_size'], 'world_size', minimum=1)
    ga = _nat(w['gradient_accumulation'], 'gradient_accumulation', minimum=1)
    topology = {name: _nat(w[name], name, minimum=1) for name in ('tp', 'pp', 'cp', 'data_parallel_size')}
    if (world != 16 or w['dtype'] != 'bf16' or topology['tp'] != 1 or topology['pp'] != 1
            or topology['cp'] != 1 or topology['data_parallel_size'] != world):
        raise ValueError('requires BF16, 16 ranks and non-replicated TP=PP=CP=1 data parallel')
    if w['timing_scope'] != 'coordinator_monotonic_encloses_all_ranks_and_updates':
        raise ValueError('timing does not cover the whole window on all ranks')
    start = _nat(w['coordinator_start_ns'], 'coordinator_start_ns')
    end = _nat(w['coordinator_end_ns'], 'coordinator_end_ns')
    if end <= start:
        raise ValueError('coordinator timing must have positive duration')
    peak = w['dense_bf16_peak_tflops_per_gpu']
    if type(peak) not in (float, int) or not math.isfinite(peak) or peak <= 0:
        raise ValueError('invalid BF16 peak')
    first, last = (_nat(w[k], k, minimum=1) for k in ('first_iteration', 'last_iteration'))
    if last - first + 1 < 50:
        raise ValueError('at least 50 consecutive steady updates are required')
    steps = bundle['steps']
    if len(steps) != last - first + 1:
        raise ValueError('missing or duplicate window steps')
    if [step['iteration'] for step in steps] != list(range(first, last + 1)):
        raise ValueError('steps are not consecutive and ordered')
    total_assignments = 0
    step_assignments = []
    for step in steps:
        iteration = step['iteration']
        traces = {}
        for row in step['traces']:
            rank = _nat(row['rank'], 'trace rank')
            slot = _nat(row['global_id'], 'trace slot')
            if (rank >= world or row['iteration'] != iteration or row['optimizer_step'] != iteration
                    or (rank, slot) in traces):
                raise ValueError('invalid or duplicate committed trace')
            real = _nat(row['sequence_length'], 'sequence_length', minimum=1)
            physical = _nat(row.get('physical_sequence_length', real), 'physical_sequence_length', minimum=1)
            padding = _nat(row.get('padding_tokens', 0), 'padding_tokens')
            if physical != real + padding:
                raise ValueError('trace padding inconsistent')
            traces[rank, slot] = (real, physical)
        slot0 = (iteration - 1) * ga
        if set(traces) != {(r, s) for r in range(world) for s in range(slot0, slot0 + ga)}:
            raise ValueError('missing, duplicate or unexpected committed microbatch')
        ranks = {}
        for row in step['routers']:
            rank = _nat(row['rank'], 'router rank')
            if (rank >= world or rank in ranks or row['iteration'] != iteration
                    or row['first_global_slot'] != slot0 or row['microbatches'] != ga):
                raise ValueError('invalid or duplicate router rank')
            ranks[rank] = row
        if set(ranks) != set(range(world)):
            raise ValueError('missing router rank')
        count = 0
        for rank, router in ranks.items():
            real = sum(traces[rank, s][0] for s in range(slot0, slot0 + ga))
            physical = sum(traces[rank, s][1] for s in range(slot0, slot0 + ga))
            rows = router['layers']
            trunk = {}
            for item in rows:
                name = item['layer']
                if isinstance(name, str) and name.startswith('trunk.'):
                    if name in trunk:
                        raise ValueError('duplicate trunk router')
                    trunk[name] = item
            if set(trunk) != {f'trunk.{i}' for i in range(n)}:
                raise ValueError('missing or unexpected trunk router')
            for name, route in trunk.items():
                expert_counts = route['expert_counts']
                if (not isinstance(expert_counts, list) or len(expert_counts) != experts
                        or any(type(x) is not int or x < 0 for x in expert_counts)):
                    raise ValueError(f'{name}: invalid expert counts')
                for field in ('tokens', 'topk', 'useful_tokens', 'useful_assignments',
                              'expected_assignments', 'actual_assignments', 'omitted_assignments'):
                    _nat(route[field], f'{name}.{field}')
                if (route['tokens'] != physical or route['topk'] != topk
                        or route['useful_tokens'] != real or route['useful_assignments'] != real * topk
                        or route['expected_assignments'] != physical * topk
                        or route['actual_assignments'] != physical * topk
                        or sum(expert_counts) != physical * topk or route['omitted_assignments'] != 0):
                    raise ValueError(f'{name}: routing and committed trace disagree')
                count += route['useful_assignments']
        step_assignments.append(count)
        total_assignments += count
    # Fwd and weight-gradient: each dense matrix contributes two FLOPs per
    # input/output element per routed row. No input-gradient or recompute.
    per_expert_elements = 3 * hidden * intermediate
    flops = 4 * per_expert_elements * total_assignments
    seconds = (end - start) / 1e9
    percent = 100 * flops / (world * peak * 1e12 * seconds)
    return {'kind': 'CONDITIONAL_ROUTED_EXPERT_LOWER_BOUND', 'acceptance_ready': False,
            'lower_bound_flops': flops, 'lower_bound_percent': percent,
            'total_useful_assignments': total_assignments, 'step_useful_assignments': step_assignments,
            'included': 'trunk routed expert gate/up and down forward and weight-gradient only',
            'excluded': ['input gradients', 'shared experts', 'MTP', 'vision', 'QSA', 'recompute', 'all other operations'],
            'window_seconds': seconds, 'world_size': world, 'peak_bf16_tflops_per_gpu': peak,
            'requires_external_verification': ['record provenance and code identity', 'BF16 dense expert forward and weight-gradient executed',
                                               'every update successful and steady', 'coordinator bracket encloses all ranks',
                                               'actual non-sparse hardware peak', 'training correctness and recovery gates']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle', type=Path)
    args = p.parse_args()
    print(json.dumps(conditional_lower_bound(json.loads(args.bundle.read_text())), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
