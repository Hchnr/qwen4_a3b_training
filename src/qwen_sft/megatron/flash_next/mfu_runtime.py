"""Opt-in, rank-local Flash-Next workload observations; never an MFU estimate.

Observations are made at existing forward/callback boundaries. The native
dense attention child can be observed, but sparse Flex versus its possible
masked-dense fallback remains unresolved. Observed shapes/counts are not a
calibrated FLOP model; every rank file remains INCOMPLETE.
"""
import json
import math
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import torch

from .update_batch import batch_loss_counts

_active = ContextVar('flash_mfu_active', default=None)


@contextmanager
def capture_forward(audit):
    token = _active.set(audit if audit is not None and audit.active else None)
    try:
        yield
    finally:
        _active.reset(token)


def record_qsa(indexer, selected_ids, valid_lengths, *, block_size, mtp, query_chunk, query, selection=None):
    audit = _active.get()
    if audit is not None:
        return audit.observe_qsa(indexer, selected_ids, valid_lengths, block_size=block_size,
                                 mtp=mtp, query_chunk=query_chunk, query=query, selection=selection)


@contextmanager
def observe_core_backend(record, core):
    """Observe the dense child actually called; sparse fallback remains unknown.

    No native core method or global backend is replaced. A sparse call could
    fall back internally from Flex to dense masked, so absence of this hook is
    deliberately not reported as a specific sparse backend.
    """
    child = getattr(core, 'dense_core_attention', None)
    if record is None or not callable(getattr(child, 'register_forward_hook', None)):
        yield
        return
    calls = []
    handle = child.register_forward_hook(lambda _module, _args, _output: calls.append(1))
    try:
        yield
    except BaseException:
        record['main_attention_backend'] = 'FAILED'
        raise
    else:
        record['main_attention_backend'] = 'DENSE_CORE_OBSERVED' if len(calls) == 1 else 'SPARSE_OR_UNKNOWN'
        record['dense_core_calls'] = len(calls)
    finally:
        handle.remove()


def record_vision(vision_input, grid_thw, vision_output):
    audit = _active.get()
    if audit is not None:
        audit.observe_vision(vision_input, grid_thw, vision_output)


def record_heads(main_hidden, mtp_hidden, main_logits, mtp_logits):
    audit = _active.get()
    if audit is not None:
        audit.observe_heads(main_hidden, mtp_hidden, main_logits, mtp_logits)


def record_head_piece(name, hidden, logits):
    """Record one compact head's real shape without retaining its logits."""
    audit = _active.get()
    if audit is not None:
        audit.observe_head_piece(name, hidden, logits)


class FlashRuntimeAudit:
    def __init__(self, out, interval, *, rank, world_size, dp_rank, dp_size, synchronize=None, clock=None):
        if type(interval) is not int or interval < 1:
            raise ValueError('audit interval must be a positive integer')
        if any(type(x) is not int for x in (rank, world_size, dp_rank, dp_size)) or not (0 <= rank < world_size and 0 <= dp_rank < dp_size):
            raise ValueError('invalid audit rank topology')
        self.out, self.interval = Path(out), interval
        self.rank, self.world_size, self.dp_rank, self.dp_size = rank, world_size, dp_rank, dp_size
        self._sync = synchronize if synchronize is not None else torch.cuda.synchronize
        self._clock = clock if clock is not None else time.perf_counter
        self.active = False
        self.rows = []
        self.elapsed = None
        self.qsa_names = {}

    def identify_qsa_modules(self, model):
        for name, module in model.named_modules():
            if name.endswith('.self_attention.indexer'):
                self.qsa_names[id(module)] = name

    def begin(self, iteration):
        if self.active:
            raise RuntimeError('previous audit step not finished')
        self.rows = []
        self.qsa = []
        self.vision = []
        self.heads = []
        self._head_pieces = {}
        self.elapsed = None
        self.iteration = iteration
        if iteration % self.interval:
            return
        self._sync()
        self.started = self._clock()
        self.active = True

    def observe_qsa(self, indexer, selected_ids, valid_lengths, *, block_size, mtp, query_chunk, query,
                    selection=None):
        """Count native KL selection in bounded chunks, retaining only GPU scalars."""
        selected_total = torch.zeros((), dtype=torch.int64, device=query.device)
        teacher_total = torch.zeros_like(selected_total)
        main_selected_total = torch.zeros_like(selected_total)
        main_visible_total = torch.zeros_like(selected_total)
        candidate_cells = 0
        useful_candidate_pairs = 0
        valid_queries = 0
        for real, ids in zip(valid_lengths, selected_ids, strict=True):
            end = max(0, real - int(mtp))
            complete, remainder = divmod(end, block_size)
            # Sum floor((position + 1) / block_size) over real useful queries.
            useful_candidate_pairs += (block_size * complete * (complete - 1) // 2
                                       + complete * (remainder + 1))
            chosen = ids[:end].ge(0).sum(dim=1, dtype=torch.int64)
            positions = torch.arange(end, device=query.device, dtype=torch.int64)
            main_selected_total = main_selected_total + chosen.sum()
            main_visible_total = main_visible_total + (chosen * block_size + (positions + 1) % block_size).sum()
            valid_queries += max(0, end - block_size + 1)
            for start in range(block_size - 1, end, query_chunk):
                stop = min(end, start + query_chunk)
                chosen = ids[start:stop].ge(0).sum(dim=1, dtype=torch.int64)
                positions = torch.arange(start, stop, device=query.device, dtype=torch.int64)
                selected_total = selected_total + chosen.sum()
                teacher_total = teacher_total + (chosen * block_size + (positions + 1) % block_size).sum()
                candidate_cells += (stop - start) * (stop // block_size)
        row = {'name': self.qsa_names.get(id(indexer)), 'microbatch_index': len(self.rows), 'mtp': bool(mtp),
                         'block_size': block_size,
                         'indexer_input_rows': query.shape[0], 'valid_lengths': list(valid_lengths),
                         'selection_type': type(selection).__name__ if selection is not None else None,
                         'selection_all_selected': getattr(selection, 'all_selected', None),
                         'main_attention_backend': 'UNOBSERVED',
                         'useful_main_queries': sum(max(0, n - int(mtp)) for n in valid_lengths),
                         'useful_candidate_block_pairs_from_lengths': useful_candidate_pairs,
                         'kl_queries': valid_queries, 'kl_candidate_score_cells': candidate_cells,
                         '_selected': selected_total, '_teacher': teacher_total,
                         '_main_selected': main_selected_total, '_main_visible': main_visible_total}
        self.qsa.append(row)
        return row

    def observe_vision(self, vision_input, grid_thw, vision_output):
        if not all(isinstance(t, torch.Tensor) for t in (vision_input, grid_thw, vision_output)):
            raise TypeError('vision observations require actual tensor inputs and outputs')
        self.vision.append({'microbatch_index': len(self.rows), 'input_shape': list(vision_input.shape),
                            'input_dtype': str(vision_input.dtype), 'output_shape': list(vision_output.shape),
                            'output_dtype': str(vision_output.dtype), 'output_requires_grad': vision_output.requires_grad,
                            '_grid_thw': grid_thw.detach().clone()})

    def observe_heads(self, main_hidden, mtp_hidden, main_logits, mtp_logits):
        tensors = (main_hidden, mtp_hidden, main_logits, mtp_logits)
        if not all(isinstance(t, torch.Tensor) for t in tensors):
            raise TypeError('head observations require actual input and output tensors')
        names = ('main_hidden', 'mtp_hidden', 'main_logits', 'mtp_logits')
        self.heads.append({'microbatch_index': len(self.rows),
                           **{name: {'shape': list(t.shape), 'dtype': str(t.dtype),
                                     'requires_grad': t.requires_grad} for name, t in zip(names, tensors, strict=True)}})

    def observe_head_piece(self, name, hidden, logits):
        if name not in ('main', 'mtp') or not isinstance(hidden, torch.Tensor) or not isinstance(logits, torch.Tensor):
            raise ValueError('invalid compact head observation')
        slot = len(self.rows)
        pieces = self._head_pieces.setdefault(slot, {})
        if name in pieces:
            raise ValueError('duplicate compact head observation')
        pieces[name] = {f'{name}_hidden': {'shape': list(hidden.shape), 'dtype': str(hidden.dtype),
                                         'requires_grad': hidden.requires_grad},
                        f'{name}_logits': {'shape': list(logits.shape), 'dtype': str(logits.dtype),
                                         'requires_grad': logits.requires_grad}}
        if set(pieces) == {'main', 'mtp'}:
            self.heads.append({'microbatch_index': slot, **pieces['main'], **pieces['mtp']})
            del self._head_pieces[slot]

    def observe(self, batch, output, *, head_execution=None):
        if not self.active:
            return
        # Staged tensors are CPU resident: no device sync or new autograd edges.
        counts = batch_loss_counts(batch)
        self.rows.append({
            'physical_tokens': int(batch.input_ids.numel()),
            'nonpadding_tokens': batch.lengths.physical,
            'supervised_tokens': counts.ce,
            'mtp_supervised_tokens': counts.mtp,
            'segment_lengths': list(batch.segment_lengths),
            'pixel_input_shape': list(batch.pixel_values.shape),
            'image_grid_thw': batch.image_grid_thw.tolist(),
            'ce_loss_shape': list(output.ce.shape),
            'mtp_loss_shape': list(output.mtp.shape),
            'qsa_loss_queries': list(output.qsa_queries),
        })
        if head_execution is not None:
            self.rows[-1]['head_execution'] = head_execution

    def end(self):
        if self.active:
            if self._head_pieces:
                raise ValueError('incomplete compact head observation')
            self._sync()
            self.elapsed = self._clock() - self.started
            if not math.isfinite(self.elapsed) or self.elapsed <= 0:
                raise ValueError('invalid sampled step duration')
            if self.qsa:
                values = torch.stack([torch.stack((item.pop('_selected'), item.pop('_teacher'),
                                                   item.pop('_main_selected'), item.pop('_main_visible')))
                                      for item in self.qsa]).cpu().tolist()
                for item, (selected, teacher, main_selected, main_visible) in zip(self.qsa, values, strict=True):
                    item['kl_selected_block_pairs'] = selected
                    item['kl_teacher_token_pairs'] = teacher
                    item['useful_main_selected_block_pairs'] = main_selected
                    item['useful_main_visible_token_pairs'] = main_visible
            for item in self.vision:
                item['grid_thw'] = item.pop('_grid_thw').cpu().tolist()

    def commit(self, records, router_record):
        if not self.active:
            return None
        if self.elapsed is None or len(records) != len(self.rows):
            raise ValueError('audit requires one completed forward for every committed microbatch')
        for row, record in zip(self.rows, records, strict=True):
            meta = record.to_record()
            row['global_id'] = meta['global_id']
            for field in ('sequence_length', 'supervised_tokens'):
                expected = row['nonpadding_tokens' if field == 'sequence_length' else field]
                if meta[field] != expected:
                    raise ValueError(f'audit {field} differs from committed trace')
        payload = {
            'schema_version': 1, 'status': 'INCOMPLETE', 'rank': self.rank,
            'world_size': self.world_size, 'dp_rank': self.dp_rank, 'dp_size': self.dp_size,
            'iteration': self.iteration, 'elapsed_seconds': self.elapsed,
            'gradient_accumulation': len(self.rows),
            'timing_boundary': 'CUDA synchronized callback step start before staging to callback step end after optimizer',
            'microbatches': self.rows, 'router': router_record,
            'qsa_observations': self.qsa,
            'vision_observations': self.vision, 'head_observations': self.heads,
            'missing': ['qsa_actual_backend_and_selection', 'qsa_executed_and_useful_geometry',
                        'vision_executed_geometry', 'lm_and_mtp_head_projection_rows',
                        'flops_calibration_and_backward_graph', 'sampling_overhead_validation'],
        }
        if router_record is None:
            payload['missing'].append('router_metrics')
        directory = self.out / 'flash_mfu_runtime' / f'iter_{self.iteration:07d}'
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f'rank_{self.rank:05d}_{time.time_ns()}.json'
        with path.open('x', encoding='utf-8') as stream:
            json.dump(payload, stream, allow_nan=False)
            stream.write('\n')
        self.active = False
        return payload


def aggregate_rank_records(records, *, iteration, world_size):
    """Aggregate only unreplicated DP records; missing/duplicates never imply zero."""
    if type(world_size) is not int or world_size < 1 or type(iteration) is not int or iteration < 1:
        raise ValueError('invalid iteration or world size')
    by_rank = {}
    for record in records:
        rank = record['rank']
        if (type(rank) is not int or rank < 0 or rank >= world_size or rank in by_rank
                or record['iteration'] != iteration or record['world_size'] != world_size
                or record['schema_version'] != 1 or record['status'] != 'INCOMPLETE'):
            raise ValueError('duplicate, wrong-step or invalid audit rank')
        by_rank[rank] = record
    missing = set()
    if set(by_rank) != set(range(world_size)):
        missing.add('rank_records')
    if any(r['dp_size'] != world_size or r['dp_rank'] != rank for rank, r in by_rank.items()):
        missing.add('unsupported_or_replicated_dp_topology')
    for record in by_rank.values():
        missing.update(record['missing'])
        ga = record.get('gradient_accumulation')
        if type(ga) is not int or ga < 1 or len(record['microbatches']) != ga:
            missing.add('microbatch_records')
            continue
        slots = [b['global_id'] for b in record['microbatches']]
        if slots != list(range((iteration - 1) * ga, iteration * ga)):
            raise ValueError('missing, repeated or out-of-order microbatch slots')
        if not math.isfinite(record['elapsed_seconds']) or record['elapsed_seconds'] <= 0:
            raise ValueError('invalid per-rank step duration')
        for row in record['microbatches']:
            fields = ('physical_tokens', 'nonpadding_tokens', 'supervised_tokens', 'mtp_supervised_tokens')
            if any(type(row[k]) is not int or row[k] < 0 for k in fields):
                raise ValueError('invalid token count')
            if (row['nonpadding_tokens'] > row['physical_tokens']
                    or row['supervised_tokens'] > row['nonpadding_tokens']
                    or row['mtp_supervised_tokens'] > row['nonpadding_tokens']):
                raise ValueError('inconsistent token counts')
    if len({r.get('gradient_accumulation') for r in by_rank.values()}) > 1:
        raise ValueError('gradient accumulation differs across ranks')
    # Partial sums would look global. Suppress them whenever a rank is absent
    # or TP/PP/CP replication is not explicitly excluded by rank mapping.
    safe = not ({'rank_records', 'unsupported_or_replicated_dp_topology', 'microbatch_records'} & missing)
    result = {'status': 'INCOMPLETE', 'iteration': iteration, 'world_size': world_size,
              'rank_records': len(by_rank), 'missing': sorted(missing), 'mfu': None}
    if safe:
        result['slowest_rank_seconds'] = max(r['elapsed_seconds'] for r in by_rank.values())
        result['tokens'] = {name: sum(b[name] for r in by_rank.values() for b in r['microbatches'])
                            for name in ('physical_tokens', 'nonpadding_tokens', 'supervised_tokens',
                                         'mtp_supervised_tokens')}
        if all(r.get('router') is not None for r in by_rank.values()):
            names = {f'trunk.{i}' for i in range(48)} | {'mtp.0'}
            sums = {name: {'physical_tokens': 0, 'physical_assignments': 0,
                           'useful_tokens': 0, 'useful_assignments': 0} for name in names}
            for r in by_rank.values():
                route = r['router']
                if (route['iteration'] != iteration or route['rank'] != r['dp_rank']
                        or route['microbatches'] != r['gradient_accumulation']):
                    raise ValueError('router record does not match audit')
                layers = route['layers']
                if len(layers) != len(names) or {x['layer'] for x in layers} != names:
                    raise ValueError('router layers missing or repeated')
                for layer in layers:
                    name, topk = layer['layer'], layer['topk']
                    physical, actual = layer['tokens'], layer['actual_assignments']
                    useful, useful_assignments = layer['useful_tokens'], layer['useful_assignments']
                    values = (topk, physical, actual, useful, useful_assignments)
                    if (any(type(v) is not int or v < 0 for v in values) or topk == 0
                            or actual != physical * topk or useful_assignments != useful * topk
                            or layer['expected_assignments'] != actual or layer['omitted_assignments'] != 0
                            or sum(layer['expert_counts']) != actual or useful > physical):
                        raise ValueError('invalid or dropped router assignments')
                    entry = sums[name]
                    entry['physical_tokens'] += physical
                    entry['physical_assignments'] += actual
                    entry['useful_tokens'] += useful
                    entry['useful_assignments'] += useful_assignments
            result['router_layers'] = sums
        # These are counts at the existing KL implementation boundary, not a
        # claim about the backend or FLOPs actually executed by main attention.
        qnames = [f'trunk.{i}' for i in range(3, 48, 4)] + ['mtp.0']
        qsum = {name: {'kl_queries': 0, 'kl_candidate_score_cells': 0,
                       'kl_selected_block_pairs': 0, 'kl_teacher_token_pairs': 0}
                for name in qnames}
        qsa_ok = True
        for r in by_rank.values():
            seen = set()
            for item in r.get('qsa_observations', []):
                path = item.get('name') or ''
                trunk = re.search(r'(?:^|\.)language_model\.decoder\.layers\.(\d+)\.self_attention\.indexer$', path)
                mtp = re.search(r'(?:^|\.)mtp\.decoder\.layers\.0\.self_attention\.indexer$', path)
                name = f'trunk.{int(trunk.group(1))}' if trunk else ('mtp.0' if mtp else None)
                mb = item['microbatch_index']
                if name not in qsum or type(mb) is not int or not 0 <= mb < r['gradient_accumulation'] or (mb, name) in seen:
                    qsa_ok = False
                    continue
                seen.add((mb, name))
                row = r['microbatches'][mb]
                if (item['indexer_input_rows'] != row['physical_tokens'] or item['mtp'] != (name == 'mtp.0')
                        or item['kl_queries'] != row['qsa_loss_queries'][qnames.index(name)]):
                    raise ValueError('QSA observations disagree with the forward output')
                for key in qsum[name]:
                    value = item[key]
                    if type(value) is not int or value < 0:
                        raise ValueError('invalid QSA observation count')
                    qsum[name][key] += value
                block, selected, teacher = item['block_size'], item['kl_selected_block_pairs'], item['kl_teacher_token_pairs']
                if (type(block) is not int or block < 1 or selected > item['kl_candidate_score_cells']
                        or not selected * block <= teacher <= selected * block + item['kl_queries'] * (block - 1)):
                    raise ValueError('inconsistent QSA selection geometry')
            if len(seen) != len(qnames) * r['gradient_accumulation']:
                qsa_ok = False
        if qsa_ok:
            result['qsa_kl_layers'] = qsum
        else:
            result['missing'] = sorted(set(result['missing']) | {'qsa_layer_observations'})
        observed, missing_observed = _aggregate_forward_observations(by_rank)
        result.update(observed)
        result['missing'] = sorted(set(result['missing']) | missing_observed)
    return result


def _aggregate_forward_observations(by_rank):
    """Aggregate only complete, consistent observations, never fill in gaps."""
    # Per-frame attention geometry is derived from the grid supplied to the
    # pinned vision model (which constructs one sequence per image frame).
    vision = {'raw_patch_rows': 0, 'vision_output_rows': 0, 'frames': 0,
              'frame_attention_pairs_from_grid': 0}
    heads = {'main_projected_rows': 0, 'mtp_projected_rows': 0}
    qnames = [f'trunk.{i}' for i in range(3, 48, 4)] + ['mtp.0']
    qsa = {name: {'useful_queries': 0, 'useful_candidate_block_pairs_from_lengths': 0,
                  'useful_selected_block_pairs': 0,
                  'useful_visible_token_pairs': 0, 'dense_core_observed': 0,
                  'sparse_or_unknown': 0} for name in qnames}
    vision_ok = heads_ok = qsa_ok = True

    def by_slot(items, expected):
        if not isinstance(items, list):
            return None
        slots = {}
        for item in items:
            if not isinstance(item, dict):
                raise ValueError('forward observation must be an object')
            slot = item.get('microbatch_index')
            if type(slot) is not int or slot < 0 or slot >= expected or slot in slots:
                raise ValueError('duplicate or invalid forward observation slot')
            slots[slot] = item
        return slots if set(slots) == set(range(expected)) else None

    def shape(value):
        if (not isinstance(value, list) or not value
                or any(type(x) is not int or x < 1 for x in value)):
            raise ValueError('invalid observed tensor shape')
        return value

    for record in by_rank.values():
        ga = record['gradient_accumulation']
        vs = by_slot(record.get('vision_observations'), ga)
        hs = by_slot(record.get('head_observations'), ga)
        if vs is None:
            vision_ok = False
        if hs is None:
            heads_ok = False
        for i, row in enumerate(record['microbatches']):
            if vs is not None:
                v = vs[i]
                grid = v.get('grid_thw')
                if (not isinstance(grid, list) or not grid or grid != row['image_grid_thw']
                        or any(not isinstance(g, list) or len(g) != 3
                               or any(type(x) is not int or x < 1 for x in g) for g in grid)):
                    raise ValueError('observed vision grid differs from staged input')
                input_shape, output_shape = shape(v['input_shape']), shape(v['output_shape'])
                patches = sum(t * h * w for t, h, w in grid)
                if input_shape != row['pixel_input_shape'] or input_shape[0] != patches:
                    raise ValueError('observed vision input differs from staged patches')
                if v['output_requires_grad'] is not True:
                    raise ValueError('observed vision output is not trainable')
                vision['raw_patch_rows'] += patches
                vision['vision_output_rows'] += output_shape[0]
                vision['frames'] += sum(g[0] for g in grid)
                vision['frame_attention_pairs_from_grid'] += sum(t * (h * w) ** 2 for t, h, w in grid)
            if hs is not None:
                h = hs[i]
                values = {}
                head_execution = row.get('head_execution')
                projected_rows = {'main': row['physical_tokens'], 'mtp': row['physical_tokens']}
                if head_execution is not None:
                    if not isinstance(head_execution, dict) or set(head_execution) != {'main', 'mtp'}:
                        raise ValueError('invalid head execution metadata')
                    for head in ('main', 'mtp'):
                        item = head_execution[head]
                        expected_supervised = row['supervised_tokens' if head == 'main' else 'mtp_supervised_tokens']
                        if (not isinstance(item, dict) or set(item) !=
                                {'mode', 'projected_rows', 'supervised_rows', 'useful_rows'}
                                or item['mode'] not in ('fixed_slots', 'dense_fallback')
                                or type(item['projected_rows']) is not int
                                or type(item['supervised_rows']) is not int
                                or type(item['useful_rows']) is not int
                                or item['supervised_rows'] != expected_supervised
                                or not 1 <= item['projected_rows'] <= row['physical_tokens']
                                or not 0 <= item['useful_rows'] <= item['projected_rows']
                                or expected_supervised > item['projected_rows']
                                or (item['mode'] == 'fixed_slots'
                                    and item['useful_rows'] != expected_supervised)
                                or (item['mode'] == 'dense_fallback'
                                    and item['projected_rows'] != row['physical_tokens'])):
                            raise ValueError('invalid head projection counts')
                        projected_rows[head] = item['projected_rows']
                for name in ('main_hidden', 'mtp_hidden', 'main_logits', 'mtp_logits'):
                    item = h.get(name)
                    if not isinstance(item, dict) or item.get('requires_grad') is not True:
                        raise ValueError('observed head input/output is absent or detached')
                    dims = shape(item.get('shape'))
                    head = 'main' if name.startswith('main_') else 'mtp'
                    if len(dims) != 3 or dims[0] * dims[1] != projected_rows[head]:
                        raise ValueError('observed head projection rows differ from staged batch')
                    values[name] = dims
                if (values['main_hidden'][:2] != values['main_logits'][:2]
                        or values['mtp_hidden'][:2] != values['mtp_logits'][:2]):
                    raise ValueError('observed head input/output geometry differs')
                heads['main_projected_rows'] += math.prod(values['main_logits'][:-1])
                heads['mtp_projected_rows'] += math.prod(values['mtp_logits'][:-1])
        seen = set()
        for item in record.get('qsa_observations', []):
            path = item.get('name') or ''
            trunk = re.search(r'(?:^|\.)language_model\.decoder\.layers\.(\d+)\.self_attention\.indexer$', path)
            mtp = re.search(r'(?:^|\.)mtp\.decoder\.layers\.0\.self_attention\.indexer$', path)
            name = f'trunk.{int(trunk.group(1))}' if trunk else ('mtp.0' if mtp else None)
            mb = item.get('microbatch_index')
            if name not in qsa or type(mb) is not int or mb not in range(ga) or (mb, name) in seen:
                qsa_ok = False
                continue
            seen.add((mb, name))
            fields = ('useful_main_queries', 'useful_main_selected_block_pairs',
                      'useful_main_visible_token_pairs', 'main_attention_backend', 'selection_type', 'valid_lengths',
                      'dense_core_calls', 'useful_candidate_block_pairs_from_lengths')
            if any(key not in item or item[key] is None for key in fields):
                qsa_ok = False
                continue
            valid = item['valid_lengths']
            if (not isinstance(valid, list) or not valid or any(type(x) is not int or x < 0 for x in valid)
                    or sum(valid) != record['microbatches'][mb]['nonpadding_tokens']):
                raise ValueError('QSA valid lengths differ from staged input')
            counts = [item[key] for key in fields[:3]]
            if any(type(x) is not int or x < 0 for x in counts):
                raise ValueError('invalid QSA main-attention count')
            queries, selected, visible = counts
            expected = [max(0, n - int(name == 'mtp.0')) for n in valid]
            block = item['block_size']
            candidate = item['useful_candidate_block_pairs_from_lengths']
            if type(candidate) is not int or candidate < 0:
                raise ValueError('invalid QSA candidate pair count')
            if (type(block) is not int or block < 1 or queries != sum(expected)
                    or not selected * block <= visible <= selected * block + queries * (block - 1)
                    or visible > sum(n * (n + 1) // 2 for n in expected)):
                raise ValueError('inconsistent QSA main-attention geometry')
            derived = sum(block * (n // block) * (n // block - 1) // 2
                          + (n // block) * (n % block + 1) for n in expected)
            if candidate != derived or selected > candidate:
                raise ValueError('QSA candidate pairs disagree with valid lengths')
            backend = item['main_attention_backend']
            if backend not in ('DENSE_CORE_OBSERVED', 'SPARSE_OR_UNKNOWN'):
                qsa_ok = False
                continue
            calls = item['dense_core_calls']
            if type(calls) is not int or calls < 0:
                raise ValueError('invalid dense core call count')
            if (backend == 'DENSE_CORE_OBSERVED' and calls != 1) or (backend == 'SPARSE_OR_UNKNOWN' and calls != 0):
                qsa_ok = False
                continue
            if (backend == 'DENSE_CORE_OBSERVED' and item['selection_type'] != '_DenseQSASelection'
                    and item.get('selection_all_selected') is not True):
                raise ValueError('dense core is inconsistent with the recorded selection')
            qsa[name]['useful_queries'] += queries
            qsa[name]['useful_candidate_block_pairs_from_lengths'] += candidate
            qsa[name]['useful_selected_block_pairs'] += selected
            qsa[name]['useful_visible_token_pairs'] += visible
            qsa[name]['dense_core_observed' if backend == 'DENSE_CORE_OBSERVED' else 'sparse_or_unknown'] += 1
        if len(seen) != len(qnames) * ga:
            qsa_ok = False
    result, missing = {}, set()
    if vision_ok:
        result['observed_vision'] = vision
    else:
        missing.add('vision_forward_observations')
    if heads_ok:
        result['observed_heads'] = heads
    else:
        missing.add('head_forward_observations')
    if qsa_ok:
        result['observed_qsa_main_layers'] = qsa
    else:
        missing.add('qsa_main_forward_observations')
    return result, missing


def _head_useful_rows(row, mtp_tokens):
    head_execution = row.get('head_execution')
    if head_execution is None:
        return row['nonpadding_tokens'], mtp_tokens
    useful = []
    for head, dense_rows in (('main', row['nonpadding_tokens']), ('mtp', mtp_tokens)):
        item = head_execution[head]
        expected = item['supervised_rows'] if item['mode'] == 'fixed_slots' else dense_rows
        if item['useful_rows'] != expected:
            raise ValueError(f'{head} useful rows disagree with execution mode')
        useful.append(expected)
    return tuple(useful)


def runtime_to_trace_audits(records, *, iteration, world_size):
    """Translate complete dense-path observations to the existing useful-work schema.

    This is not FLOP calibration or MFU acceptance. Head useful rows and MTP
    tail exclusion are derived from staged valid lengths; actual head projection
    shapes and all selected token pairs are separately observed. Physical
    execution details remain unavailable, so no execution subrecord is emitted.
    """
    records = list(records)
    summary = aggregate_rank_records(records, iteration=iteration, world_size=world_size)
    required = ('observed_vision', 'observed_heads', 'observed_qsa_main_layers')
    if any(key not in summary for key in required):
        raise ValueError('incomplete forward observations cannot form workload records')
    if any(layer['sparse_or_unknown'] for layer in summary['observed_qsa_main_layers'].values()):
        raise ValueError('unresolved sparse attention backend cannot form dense-path workload records')
    result = []
    for record in sorted(records, key=lambda item: item['rank']):
        vision = {v['microbatch_index']: v for v in record['vision_observations']}
        qsa_by_slot = {i: {} for i in range(record['gradient_accumulation'])}
        for q in record['qsa_observations']:
            path = q['name']
            trunk = re.search(r'(?:^|\.)language_model\.decoder\.layers\.(\d+)\.self_attention\.indexer$', path)
            name = f'trunk.{int(trunk.group(1))}' if trunk else 'mtp.0'
            qsa_by_slot[q['microbatch_index']][name] = q
        batches = []
        for slot, row in enumerate(record['microbatches']):
            v = vision[slot]
            selected = qsa_by_slot[slot]
            mtp = selected['mtp.0']['useful_main_queries']
            qsa = {name: {'indexer_tokens': q['useful_main_queries'],
                          'attention_pairs': q['useful_main_visible_token_pairs'],
                          'candidate_block_pairs': q['useful_candidate_block_pairs_from_lengths'],
                          'selected_block_pairs': q['useful_main_selected_block_pairs'],
                          'teacher_token_pairs': q['kl_teacher_token_pairs']}
                   for name, q in selected.items()}
            main_rows, mtp_rows = _head_useful_rows(row, mtp)
            batches.append({'global_id': row['global_id'], 'mtp_tokens': mtp,
                            'lm_head_tokens': main_rows, 'mtp_head_tokens': mtp_rows,
                            'vision_forwards': 1,
                            'vision': {'grid': v['grid_thw'], 'raw_patches': v['input_shape'][0],
                                       'merged_tokens': v['output_shape'][0]}, 'qsa': qsa})
        result.append({'schema_version': 1, 'rank': record['rank'], 'iteration': iteration,
                       'microbatches': batches,
                       'provenance': 'observed dense QSA, visual tensors and head shapes; useful rows use recorded head mode or valid lengths'})
    return result
