"""Normalize a single Flash-Next step's traces into MFU workload evidence.

Trace rows and legacy router records use the project's existing JSON fields.
The required flash-audit v1 records are an explicit future interface and are
not produced by the current training loop. No FLOP estimate is returned when
one or more required records or observed counts are absent.
"""

from collections import Counter
from collections.abc import Mapping

from .mfu import _integer


def _count(obj, field):
    if not isinstance(obj, Mapping) or field not in obj:
        raise ValueError(f'missing {field}')
    return _integer(obj[field], field)


def _per_rank(rows, world_size, iteration, label):
    result = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError(f'{label} record must be an object')
        rank = _count(row, 'rank')
        if rank >= world_size or rank in result or _count(row, 'iteration') != iteration:
            raise ValueError(f'{label} has duplicate, out-of-range, or wrong-step rank {rank}')
        result[rank] = row
    return result


def _sample_geometry(row, merge_unit):
    real = _count(row, 'sequence_length')
    # Existing unpacked traces omit both fields and have no padding.
    physical = _integer(row.get('physical_sequence_length', real), 'physical_sequence_length')
    padding = _integer(row.get('padding_tokens', 0), 'padding_tokens')
    if not real or physical != real + padding:
        raise ValueError('invalid physical/nonpadding trace lengths')
    samples = row.get('samples')
    if samples is None:
        samples = [row]
    if not isinstance(samples, (tuple, list)) or not samples:
        raise ValueError('trace requires at least one sample')
    lengths = [_count(s, 'sequence_length') for s in samples]
    if any(not n for n in lengths) or sum(lengths) != real:
        raise ValueError('sample lengths disagree with nonpadding trace')
    segments = row.get('segment_lengths')
    if segments is not None:
        if (not isinstance(segments, (list, tuple)) or list(segments[:len(samples)]) != lengths
                or any(type(x) is not int or x <= 0 for x in segments)
                or sum(segments[len(samples):]) != padding):
            raise ValueError('trace segment boundaries disagree with samples and padding')
    elif len(samples) > 1:
        raise ValueError('packed trace missing segment boundaries')
    raw = pairs = merged = 0
    grids = []
    for sample in samples:
        grid = sample.get('grid')
        if not isinstance(grid, (list, tuple)) or not grid:
            raise ValueError('every sample must contain a recorded image grid')
        actual_vision_tokens = 0
        for shape in grid:
            if not isinstance(shape, (list, tuple)) or len(shape) != 3:
                raise ValueError('invalid image grid')
            t, h, w = (_integer(x, 'grid dimension', positive=True) for x in shape)
            frame = h * w
            if frame % merge_unit:
                raise ValueError('image grid is not divisible by spatial merge')
            raw += t * frame
            pairs += t * frame * frame
            actual_vision_tokens += t * frame // merge_unit
            grids.append(list(shape))
        if _count(sample, 'vision_tokens') != actual_vision_tokens:
            raise ValueError('sample image grid disagrees with vision tokens')
        merged += actual_vision_tokens
    if row.get('grid') != grids or _count(row, 'vision_tokens') != merged:
        raise ValueError('batch image grids or vision tokens disagree with samples')
    return {'real': real, 'physical': physical, 'padding': padding, 'lengths': lengths,
            'vision': {'raw_patches': raw, 'attention_pairs': pairs, 'merged_tokens': merged}}


def workload_from_step(model, trace_rows, router_rows, audit_rows, *, iteration, world_size, gradient_accumulation):
    """Return workload evidence for a single optimizer step.

    This interface currently supports TP=PP=CP=1, ordinary DP equal to world,
    and a single MTP layer. All ``trace_rows`` and ``router_rows`` have the
    existing committed ``iteration`` and DP ``rank`` fields. Each rank needs
    ``gradient_accumulation`` trace records with consecutive ``global_id``.
    Router entries use legacy integer layer numbers 1..N, or stable names
    ``trunk.0`` .. ``trunk.N-1``, and ``mtp.0``. In addition to current fields,
    each layer must record the explicitly observed ``useful_tokens`` and
    ``useful_assignments`` so padding is not silently counted as useful work.

    Each future ``flash_audit`` v1 rank record requires ``schema_version=1``
    and ``microbatches``. Each microbatch is keyed by ``global_id`` and contains
    ``mtp_tokens``, ``lm_head_tokens``, ``mtp_head_tokens``, ``vision_forwards``,
    observed ``vision`` tensor shapes and ``qsa``. The latter maps every full-attention stable layer name, plus
    ``mtp.0``, to observed ``indexer_tokens``, ``attention_pairs``,
    ``candidate_block_pairs``, ``selected_block_pairs`` and
    ``teacher_token_pairs``. The training loop does not yet emit this schema.

    Optional ``execution`` records independently describe physically executed
    MTP/head rows and QSA mask counts, including padding and MTP tail rows.
    Missing execution evidence is reported separately and no physical workload
    is constructed. Candidate score cells include masked dense matrix cells,
    while visible pairs count true mask values. Neither is hardware FLOPs.

    Missing records or missing future fields give INCOMPLETE and no work.
    Malformed, duplicate, inconsistent or invalid evidence raises ValueError.
    COMPLETE only indicates workload fields are populated and self-consistent.
    The resulting model FLOP estimate is still not acceptance-ready.
    """
    _integer(iteration, 'iteration', positive=True)
    _integer(world_size, 'world_size', positive=True)
    _integer(gradient_accumulation, 'gradient_accumulation', positive=True)
    try:
        text = model['text_config']
        types = text['layer_types']
        n = _integer(text['num_hidden_layers'], 'num_hidden_layers', positive=True)
        topk = _integer(text['num_experts_per_tok'], 'num_experts_per_tok', positive=True)
        experts = _integer(text['num_experts'], 'num_experts', positive=True)
        ratio = _integer(text['indexer_compress_ratio'], 'indexer_compress_ratio', positive=True)
        budget = _integer(text['indexer_budget'], 'indexer_budget', positive=True)
        merge = _integer(model['vision_config']['spatial_merge_size'], 'spatial_merge_size', positive=True) ** 2
    except (KeyError, TypeError) as exc:
        raise ValueError(f'invalid model geometry: {exc}') from exc
    if not isinstance(types, list) or len(types) != n or any(t not in ('linear_attention', 'full_attention') for t in types):
        raise ValueError('invalid model layer types')
    if topk > experts or text.get('mtp_num_hidden_layers') != 1 or budget % ratio:
        raise ValueError('unsupported MTP or expert topology')
    missing = []
    traces = {}
    for row in trace_rows:
        if not isinstance(row, Mapping):
            raise ValueError('trace record must be an object')
        rank, it, slot = (_count(row, key) for key in ('rank', 'iteration', 'global_id'))
        if rank >= world_size or it != iteration or (rank, slot) in traces:
            raise ValueError('duplicate, out-of-range, or wrong-step trace')
        traces[rank, slot] = row
    start = (iteration - 1) * gradient_accumulation
    expected = {(rank, slot) for rank in range(world_size) for slot in range(start, start + gradient_accumulation)}
    if set(traces) - expected:
        raise ValueError('trace has an unexpected microbatch slot')
    if expected - set(traces):
        missing.append('trace ranks or microbatch slots')
    routers = _per_rank(router_rows, world_size, iteration, 'router')
    audits = _per_rank(audit_rows, world_size, iteration, 'flash audit')
    for rank in range(world_size):
        if rank not in routers:
            missing.append(f'router rank {rank}')
        if rank not in audits:
            missing.append(f'flash audit rank {rank}')
    geometry = {key: _sample_geometry(row, merge) for key, row in traces.items()}
    for row in traces.values():
        if _count(row, 'optimizer_step') != iteration or _count(row, 'vision_forwards') != gradient_accumulation:
            raise ValueError('trace optimizer step or image forward count is inconsistent')
    qnames = [f'trunk.{i}' for i, t in enumerate(types) if t == 'full_attention'] + ['mtp.0']
    allnames = [f'trunk.{i}' for i in range(n)] + ['mtp.0']
    sparse_fields = ('indexer_tokens', 'attention_pairs', 'candidate_block_pairs', 'selected_block_pairs', 'teacher_token_pairs')

    def sparse_geometry(lengths, *, mtp):
        expected = Counter()
        limit = budget // ratio
        for length in lengths:
            for pos in range(max(0, length - int(mtp))):
                blocks, tail = divmod(pos + 1, ratio)
                selected = min(blocks, limit)
                pair_count = selected * ratio + tail
                expected['indexer_tokens'] += 1
                expected['candidate_block_pairs'] += blocks
                expected['selected_block_pairs'] += selected
                expected['attention_pairs'] += pair_count
                if blocks:
                    expected['teacher_token_pairs'] += pair_count
        return expected
    totals = {name: Counter() for name in allnames}
    vision_totals = Counter()
    heads = Counter()
    executed = {name: Counter() for name in allnames}
    executed_heads = Counter()
    execution_missing = []
    per_token_checked = len(routers) == world_size
    for rank in range(world_size):
        keys = [(rank, slot) for slot in range(start, start + gradient_accumulation)]
        if any(key not in geometry for key in keys):
            execution_missing.append(f'trace rank {rank} slots')
            per_token_checked = False
            continue
        real = sum(geometry[key]['real'] for key in keys)
        physical = sum(geometry[key]['physical'] for key in keys)
        expected_mtp = sum(max(0, length - 1) for key in keys for length in geometry[key]['lengths'])
        for key in keys:
            vision_totals.update(geometry[key]['vision'])
        audit = audits.get(rank)
        audit_batches = {}
        if audit is not None:
            if audit.get('schema_version') != 1:
                raise ValueError('unsupported flash audit schema')
            batches = audit.get('microbatches')
            if not isinstance(batches, list):
                missing.append(f'flash audit rank {rank} microbatches')
            else:
                for batch in batches:
                    slot = _count(batch, 'global_id')
                    if slot in audit_batches or (rank, slot) not in expected:
                        raise ValueError('duplicate or unexpected flash audit slot')
                    audit_batches[slot] = batch
                if set(audit_batches) != {slot for _, slot in keys}:
                    missing.append(f'flash audit rank {rank} slots')
        for key in keys:
            batch = audit_batches.get(key[1])
            if batch is None:
                execution_missing.append(f'flash audit rank {rank} slot {key[1]} execution')
                continue
            execution = batch.get('execution')
            if not isinstance(execution, Mapping):
                execution_missing.append(f'flash audit rank {rank} slot {key[1]} execution')
            else:
                exec_fields = ('mtp_tokens', 'lm_head_tokens', 'mtp_head_tokens', 'qsa')
                absent_execution = [field for field in exec_fields if field not in execution]
                execution_missing.extend(f'flash audit rank {rank} slot {key[1]} execution {field}'
                                         for field in absent_execution)
                if not absent_execution:
                    for field in exec_fields[:-1]:
                        value = _count(execution, field)
                        if value > geometry[key]['physical']:
                            raise ValueError(f'executed {field} exceeds physical input rows')
                        executed_heads[field] += value
                    exec_qsa = execution['qsa']
                    if not isinstance(exec_qsa, Mapping) or set(exec_qsa) - set(qnames):
                        raise ValueError('invalid executed QSA layers')
                    exec_fields_qsa = (*sparse_fields, 'candidate_score_cells')
                    for name in qnames:
                        if name not in exec_qsa:
                            execution_missing.append(f'flash audit rank {rank} slot {key[1]} execution {name}')
                            continue
                        entry = exec_qsa[name]
                        if not isinstance(entry, Mapping):
                            raise ValueError('executed QSA counts must be an object')
                        absent_qsa = [field for field in exec_fields_qsa if field not in entry]
                        execution_missing.extend(f'flash audit rank {rank} slot {key[1]} execution {name} {field}'
                                                 for field in absent_qsa)
                        if not absent_qsa:
                            values = {field: _count(entry, field) for field in exec_fields_qsa}
                            if (values['indexer_tokens'] > geometry[key]['physical']
                                    or values['selected_block_pairs'] > values['candidate_block_pairs']
                                    or values['candidate_block_pairs'] > values['candidate_score_cells']):
                                raise ValueError('executed QSA counts are inconsistent')
                            executed[name].update(values)
            required = ('mtp_tokens', 'lm_head_tokens', 'mtp_head_tokens', 'vision_forwards', 'vision', 'qsa')
            absent = [field for field in required if field not in batch]
            if absent:
                missing.extend(f'flash audit rank {rank} slot {key[1]} {field}' for field in absent)
                continue
            mtp = _count(batch, 'mtp_tokens')
            if mtp != sum(max(0, length - 1) for length in geometry[key]['lengths']):
                raise ValueError('MTP useful positions disagree with segment boundaries')
            lm, mh = _count(batch, 'lm_head_tokens'), _count(batch, 'mtp_head_tokens')
            if lm > geometry[key]['real'] or mh > mtp or _count(batch, 'vision_forwards') != 1:
                raise ValueError('invalid head positions or image forward count')
            observed_vision = batch['vision']
            expected_vision = geometry[key]['vision']
            if (not isinstance(observed_vision, Mapping) or observed_vision.get('grid') != traces[key]['grid']
                    or _count(observed_vision, 'raw_patches') != expected_vision['raw_patches']
                    or _count(observed_vision, 'merged_tokens') != expected_vision['merged_tokens']):
                raise ValueError('observed vision tensors disagree with trace geometry')
            heads.update(lm_head_tokens=lm, mtp_head_tokens=mh)
            qsa = batch['qsa']
            if not isinstance(qsa, Mapping):
                raise ValueError('QSA workload must be an object')
            if set(qsa) - set(qnames):
                raise ValueError('unknown QSA layer')
            for name in qnames:
                if name not in qsa:
                    missing.append(f'flash audit rank {rank} slot {key[1]} {name}')
                    continue
                fields = qsa[name]
                if not isinstance(fields, Mapping):
                    raise ValueError('QSA layer counts must be an object')
                for field in sparse_fields:
                    if field not in fields:
                        missing.append(f'flash audit rank {rank} slot {key[1]} {name} {field}')
                    else:
                        totals[name][field] += _count(fields, field)
                if all(field in fields for field in sparse_fields):
                    expected_qsa = sparse_geometry(geometry[key]['lengths'], mtp=name == 'mtp.0')
                    if any(fields[field] != expected_qsa[field] for field in sparse_fields):
                        raise ValueError(f'QSA counts do not match document boundaries for {name}')
        router = routers.get(rank)
        if router is None:
            execution_missing.append(f'router rank {rank}')
            per_token_checked = False
            continue
        if _count(router, 'microbatches') != gradient_accumulation:
            raise ValueError('router microbatch count differs from step')
        if _count(router, 'first_global_slot') != start:
            raise ValueError('router slot differs from step')
        entries = router.get('layers')
        if not isinstance(entries, list):
            missing.append(f'router rank {rank} layers')
            execution_missing.append(f'router rank {rank} layers')
            per_token_checked = False
            continue
        observed = {}
        for item in entries:
            raw_layer = item.get('layer') if isinstance(item, Mapping) else None
            name = f'trunk.{raw_layer-1}' if type(raw_layer) is int and 1 <= raw_layer <= n else raw_layer
            if name not in allnames or name in observed:
                raise ValueError('unknown or duplicate router layer')
            observed[name] = item
        for name in allnames:
            entry = observed.get(name)
            if entry is None:
                missing.append(f'router rank {rank} {name}')
                execution_missing.append(f'router rank {rank} {name}')
                per_token_checked = False
                continue
            if 'invalid_token_rows' not in entry:
                per_token_checked = False
            elif _count(entry, 'invalid_token_rows') != 0:
                raise ValueError(f'router {name} has invalid per-token output')
            tokens = expected_mtp if name == 'mtp.0' else real
            for field in ('useful_tokens', 'useful_assignments'):
                if field not in entry:
                    missing.append(f'router rank {rank} {name} {field}')
            if 'useful_tokens' not in entry or 'useful_assignments' not in entry:
                execution_missing.append(f'router rank {rank} {name} useful fields')
                per_token_checked = False
                continue
            expert_counts = entry.get('expert_counts')
            if (not isinstance(expert_counts, list) or len(expert_counts) != experts
                    or any(type(c) is not int or c < 0 for c in expert_counts)):
                raise ValueError('router expert counts incomplete or invalid')
            if (_count(entry, 'tokens') != physical or _count(entry, 'topk') != topk
                    or _count(entry, 'expected_assignments') != physical * topk
                    or _count(entry, 'actual_assignments') != physical * topk
                    or _count(entry, 'omitted_assignments') != 0 or sum(expert_counts) != physical * topk
                    or _count(entry, 'useful_tokens') != tokens or _count(entry, 'useful_assignments') != tokens * topk):
                raise ValueError(f'router {name} is inconsistent or dropped assignments')
            totals[name].update(tokens=tokens, routed_assignments=tokens * topk)
            executed[name].update(tokens=_count(entry, 'tokens'), routed_assignments=_count(entry, 'actual_assignments'))
    summary = {'iteration': iteration, 'world_size': world_size, 'gradient_accumulation': gradient_accumulation,
               'trace_records': len(traces), 'nonpadding_tokens': sum(g['real'] for g in geometry.values()),
               'physical_tokens': sum(g['physical'] for g in geometry.values()), 'vision': dict(vision_totals),
               'router_output_per_token_topk_verified': per_token_checked}
    missing = sorted(set(missing))
    if expected - set(traces):
        execution_missing.append('trace ranks or microbatch slots')
    if not execution_missing and executed_heads['mtp_tokens'] != executed['mtp.0']['tokens']:
        raise ValueError('executed MTP forward rows differ from observed MTP router rows')
    physical_work = None
    if not execution_missing:
        physical_work = {'layers': [dict(executed[f'trunk.{i}']) for i in range(n)],
                         'mtp': dict(executed['mtp.0']), 'vision': dict(vision_totals),
                         'lm_head_tokens': executed_heads['lm_head_tokens'],
                         'mtp_head_tokens': executed_heads['mtp_head_tokens']}
    execution_report = {'status': 'INCOMPLETE' if execution_missing else 'COMPLETE',
                        'missing': sorted(set(execution_missing)), 'work': physical_work,
                        'scope': 'observed physical rows and mask pairs; excludes kernel tiling'}
    if missing:
        return {'status': 'INCOMPLETE', 'missing': missing, 'summary': summary, 'work': None,
                'execution': execution_report}
    work = {'layers': [dict(totals[f'trunk.{i}']) for i in range(n)], 'mtp': dict(totals['mtp.0']),
            'vision': dict(vision_totals), 'lm_head_tokens': heads['lm_head_tokens'],
            'mtp_head_tokens': heads['mtp_head_tokens']}
    return {'status': 'COMPLETE', 'missing': [], 'summary': summary, 'work': work,
            'execution': execution_report}
