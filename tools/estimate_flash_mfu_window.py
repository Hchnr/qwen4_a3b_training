#!/usr/bin/env python3
"""Estimate effective Flash-Next MFU from archived per-rank training traces.

This is a model-work estimate using measured step times and token counts. It is
not a GPU instruction counter, complete FLOP audit, or acceptance measurement.
Run with PYTHONPATH=src. The input model files must come from the exact model
used in the run; their hashes are printed but not authenticated by this tool.
"""

import argparse
from collections import Counter
import hashlib
import inspect
import json
from pathlib import Path
import re

from qwen_sft.megatron.flash_next.mfu import estimate
from qwen_sft.megatron.flash_next.mfu_trace import _sample_geometry


def qsa_proxy(lengths, ratio, budget, mtp=False):
    """Useful document geometry; no claim that it equals executed kernels."""
    if ratio <= 0 or budget <= 0 or budget % ratio:
        raise ValueError('invalid indexer budget or compression ratio')
    counts = Counter()
    limit = budget // ratio
    for length in lengths:
        n = max(0, length - int(mtp))
        q, rem = divmod(n, ratio)
        candidate = ratio * q * (q - 1) // 2 + q * (rem + 1)
        excess = (ratio * (q - limit - 1) * (q - limit) // 2
                  + (q - limit) * (rem + 1)) if q > limit else 0
        selected = candidate - excess
        tails = q * ratio * (ratio - 1) // 2 + rem * (rem + 1) // 2
        pairs = selected * ratio + tails
        before_first_block = min(n, ratio - 1)
        counts.update(indexer_tokens=n, candidate_block_pairs=candidate,
                      selected_block_pairs=selected, attention_pairs=pairs,
                      teacher_token_pairs=pairs - before_first_block * (before_first_block + 1) // 2)
    return counts


def head_work(row, geom, mtp, mode):
    """Return mode-specific useful rows, checking the recorded head choices."""
    supervised = (row['supervised_tokens'], row['mtp_loss_tokens'])
    if any(type(n) is not int or n < 0 for n in supervised):
        raise ValueError('invalid head supervision counts')
    if supervised[0] > geom['real'] or supervised[1] > mtp:
        raise ValueError('head supervision exceeds useful document rows')
    metadata = row.get('head_execution')
    if mode == 'dense':
        if metadata is not None:
            raise ValueError('head metadata present: select recorded head mode')
        return geom['real'], mtp
    if mode != 'recorded' or not isinstance(metadata, dict) or set(metadata) != {'main', 'mtp'}:
        raise ValueError('recorded head mode requires main and MTP head metadata')
    result = []
    for name, count, dense in zip(('main', 'mtp'), supervised, (geom['real'], mtp), strict=True):
        item = metadata[name]
        if (not isinstance(item, dict) or set(item) != {'mode', 'projected_rows', 'supervised_rows', 'useful_rows'}
                or item['mode'] not in ('fixed_slots', 'dense_fallback')
                or any(type(item[k]) is not int for k in ('projected_rows', 'supervised_rows', 'useful_rows'))
                or item['supervised_rows'] != count or not 1 <= item['projected_rows'] <= geom['physical']
                or count > item['projected_rows']):
            raise ValueError('invalid recorded head metadata')
        expected = count if item['mode'] == 'fixed_slots' else dense
        if (item['useful_rows'] != expected or expected > item['projected_rows']
                or (item['mode'] == 'dense_fallback' and item['projected_rows'] != geom['physical'])):
            raise ValueError('inconsistent recorded head useful rows')
        result.append(expected)
    return tuple(result)


def run(args):
    if (args.first < 1 or args.last < args.first or args.ga < 1 or args.world < 1
            or args.ranks_per_node < 1 or args.seqlen < 1):
        raise ValueError('invalid window, gradient accumulation, or world size')
    hashes = {}

    def read(path):
        path = Path(path)
        data = path.read_bytes()
        hashes[str(path)] = hashlib.sha256(data).hexdigest()
        return data

    model = json.loads(read(args.model_config))
    shapes = json.loads(read(args.weight_shapes))
    for source in (Path(__file__), Path(inspect.getsourcefile(estimate)), Path(inspect.getsourcefile(_sample_geometry))):
        read(source)
    text = model['text_config']
    kinds, topk, experts = text['layer_types'], text['num_experts_per_tok'], text['num_experts']
    ratio, budget = text['indexer_compress_ratio'], text['indexer_budget']
    merge = model['vision_config']['spatial_merge_size'] ** 2
    if len(kinds) != text['num_hidden_layers'] or text['mtp_num_hidden_layers'] != 1:
        raise ValueError('unsupported model topology')
    allnames = [f'trunk.{i}' for i in range(len(kinds))] + ['mtp.0']
    qnames = [f'trunk.{i}' for i, kind in enumerate(kinds) if kind == 'full_attention'] + ['mtp.0']
    totals = {name: Counter() for name in allnames}
    vision, observed, head_totals = Counter(), Counter(), Counter()
    head_mode = getattr(args, 'head_mode', 'dense')
    roots = [Path(s) for s in args.node_training]
    if len(roots) != args.world // args.ranks_per_node or args.world % args.ranks_per_node:
        raise ValueError('need one node training directory per ranks-per-node block')

    for rank in range(args.world):
        root = roots[rank // args.ranks_per_node]
        traces = [json.loads(line) for line in read(root / 'trace' / f'dp_rank_{rank:05d}.jsonl').splitlines() if line]
        routers = [json.loads(line) for line in read(root / 'router_metrics' / f'dp_rank_{rank:05d}.jsonl').splitlines() if line]
        selected = [row for row in traces if args.first <= row['iteration'] <= args.last]
        route_rows = [row for row in routers if args.first <= row['iteration'] <= args.last]
        trace_by_key = {(row['iteration'], row['global_id']): row for row in selected}
        route_by_step = {row['iteration']: row for row in route_rows}
        expected_keys = {(step, slot) for step in range(args.first, args.last + 1)
                         for slot in range((step - 1) * args.ga, step * args.ga)}
        expected_steps = set(range(args.first, args.last + 1))
        if len(selected) != len(expected_keys) or set(trace_by_key) != expected_keys:
            raise ValueError(f'missing, duplicate or unexpected trace slots for rank {rank}')
        if len(route_rows) != len(expected_steps) or set(route_by_step) != expected_steps:
            raise ValueError(f'missing or duplicate router steps for rank {rank}')
        for step in range(args.first, args.last + 1):
            rows = [trace_by_key[step, slot] for slot in range((step - 1) * args.ga, step * args.ga)]
            route = route_by_step[step]
            if (route['rank'] != rank or route['first_global_slot'] != (step - 1) * args.ga
                    or route['microbatches'] != args.ga):
                raise ValueError(f'router identity mismatch rank {rank} step {step}')
            real = physical = mtp_tokens = 0
            for row in rows:
                if (row['rank'] != rank or row['optimizer_step'] != step
                        or row['vision_forwards'] != args.ga):
                    raise ValueError(f'trace identity mismatch rank {rank} step {step}')
                geom = _sample_geometry(row, merge)
                if geom['physical'] != args.seqlen:
                    raise ValueError(f'physical sequence length mismatch rank {rank} step {step}')
                mtp = sum(max(0, length - 1) for length in geom['lengths'])
                head_main, head_mtp = head_work(row, geom, mtp, head_mode)
                head_totals.update(main=head_main, mtp=head_mtp)
                real += geom['real']
                physical += geom['physical']
                mtp_tokens += mtp
                trunk_qsa = qsa_proxy(geom['lengths'], ratio, budget)
                mtp_qsa = qsa_proxy(geom['lengths'], ratio, budget, mtp=True)
                for name in qnames:
                    totals[name].update(mtp_qsa if name == 'mtp.0' else trunk_qsa)
                vision.update(geom['vision'])
                observed.update(nonpadding=geom['real'], physical=geom['physical'],
                                supervised=row['supervised_tokens'], mtp_supervised=row['mtp_loss_tokens'],
                                samples=len(geom['lengths']), mtp_useful=mtp)
            by_name = {entry['layer']: entry for entry in route['layers']}
            if len(route['layers']) != len(allnames) or set(by_name) != set(allnames):
                raise ValueError(f'router layers incomplete rank {rank} step {step}')
            for name, item in by_name.items():
                useful = mtp_tokens if name == 'mtp.0' else real
                counts = item['expert_counts']
                if (item['tokens'] != physical or item['topk'] != topk
                        or item['useful_tokens'] != useful or item['useful_assignments'] != useful * topk
                        or item['actual_assignments'] != physical * topk
                        or item['expected_assignments'] != physical * topk or item['omitted_assignments'] != 0
                        or len(counts) != experts or any(type(c) is not int or c < 0 for c in counts)
                        or sum(counts) != physical * topk):
                    raise ValueError(f'router invariant failed rank {rank} step {step} layer {name}')
                totals[name].update(tokens=useful, routed_assignments=item['useful_assignments'])

    timings = {}
    pattern = re.compile(r'iteration\s+(\d+)/\s*\d+.*?elapsed time per iteration \(ms\):\s*([\d.]+).*?number of skipped iterations:\s*(\d+).*?number of nan iterations:\s*(\d+)')
    for line in read(args.log).decode().splitlines():
        match = pattern.search(line)
        if match and args.first <= int(match[1]) <= args.last:
            step, ms, skipped, nan = int(match[1]), float(match[2]), int(match[3]), int(match[4])
            if step in timings or skipped or nan or ms <= 0:
                raise ValueError('duplicate, skipped, NaN or invalid iteration timing')
            timings[step] = ms
    if set(timings) != set(range(args.first, args.last + 1)):
        raise ValueError('missing Megatron interval timings')
    log_seconds = sum(timings.values()) / 1000
    timing_scope = 'sum of printed rank-last Megatron interval times, not a coordinated monotonic window'
    seconds = log_seconds
    if args.window_json:
        candidate = json.loads(read(args.window_json))
        if (candidate.get('timing_scope') != 'coordinator_monotonic_encloses_all_ranks_and_updates'
                or candidate.get('first_iteration') != args.first or candidate.get('last_iteration') != args.last
                or candidate.get('world_size') != args.world
                or candidate.get('completed_updates_per_rank') != args.last - args.first + 1
                or candidate.get('status') not in ('REQUIRES_BINDING_TO_COMMITTED_RANK_TRACES',
                                                    'PROVISIONAL_REQUIRES_ZERO_LAUNCHER_EXIT_AND_16_RANK_TRACES')):
            raise ValueError('coordinator window is incompatible with requested rank and iteration window')
        start, end = candidate.get('coordinator_start_ns'), candidate.get('coordinator_end_ns')
        if type(start) is not int or type(end) is not int or start < 0 or end <= start:
            raise ValueError('invalid coordinator monotonic timing bounds')
        seconds = (end - start) / 1e9
        timing_scope = 'provisional coordinator monotonic window, including boundary barriers'
    work = {'layers': [dict(totals[f'trunk.{i}']) for i in range(len(kinds))], 'mtp': dict(totals['mtp.0']),
            'vision': dict(vision), 'lm_head_tokens': head_totals['main'], 'mtp_head_tokens': head_totals['mtp']}
    comparison_work = {**work, 'lm_head_tokens': observed['supervised'],
                       'mtp_head_tokens': observed['mtp_supervised']}
    comparison = estimate(model, shapes, comparison_work, world_size=args.world, peak_bf16_tflops=args.peak,
                          seconds=seconds, engram_trainable=args.engram_mode == 'trainable')
    result = estimate(model, shapes, work, world_size=args.world, peak_bf16_tflops=args.peak,
                      seconds=seconds, engram_trainable=args.engram_mode == 'trainable')
    result.update(kind='ASSUMPTION_BASED_ESTIMATE_NOT_AUDITED', window=[args.first, args.last],
                  ga=args.ga, seqlen=args.seqlen, timing_ms=timings, log_interval_seconds=log_seconds,
                  timing=timing_scope,
                  observed=dict(observed), useful_tokens_per_second=observed['nonpadding'] / seconds,
                  heads='mode-specific useful rows, based on trace metadata or explicitly assumed dense execution',
                  head_mode=head_mode, mode_specific_head_rows=dict(head_totals),
                  supervision_only_head_comparison={'head_rows': {'main': observed['supervised'],
                                                                  'mtp': observed['mtp_supervised']},
                      'estimate': comparison,
                      'meaning': 'comparable model-work estimate using supervised head rows in both recipes; not executed FLOPs'},
                  qsa_geometry='assumed useful document geometry; not observed selected pairs or GPU FLOPs',
                  vision_assumption='input grid implies patch/merger shapes and frame attention; dense backward proxy',
                  router='observed top-k no-drop and useful assignment trace; expert GEMM execution assumed',
                  result_warning='FLOPs and MFU are model estimates, not hardware FLOPs or acceptance measurements',
                  input_sha256=hashes)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--node-training', action='append', required=True,
                        help='ordered per-node archived training directory; may be repeated')
    parser.add_argument('--model-config', required=True)
    parser.add_argument('--weight-shapes', required=True)
    parser.add_argument('--log', required=True, help='Megatron training log with interval timing and skip/NaN')
    parser.add_argument('--window-json', help='optional provisional coordinator window candidate.json')
    parser.add_argument('--first', type=int, required=True)
    parser.add_argument('--last', type=int, required=True)
    parser.add_argument('--ga', type=int, required=True)
    parser.add_argument('--seqlen', type=int, required=True)
    parser.add_argument('--world', type=int, default=16)
    parser.add_argument('--ranks-per-node', type=int, default=8)
    parser.add_argument('--peak', type=float, default=989.0, help='dense BF16 TFLOP/s per GPU')
    parser.add_argument('--engram-mode', choices=('frozen', 'trainable'), required=True,
                        help='actual Engram table trainability for this run')
    parser.add_argument('--head-mode', choices=('dense', 'recorded'), default='dense',
                        help='dense requires no head metadata; recorded requires it on every trace row')
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
