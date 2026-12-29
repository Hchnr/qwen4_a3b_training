"""Opt-in, rank-local Flash-Next workload observations; never an MFU estimate.

Only observations made at existing forward/callback boundaries are recorded.
QSA selection/backend, vision executed activations and FLOP calibration remain
unavailable; consequently even a complete set of rank files is INCOMPLETE.
"""
import json
import math
import re
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import torch

from .update_batch import batch_loss_counts

_active = ContextVar('flash_mfu_active', default=None)
_module_scope = ContextVar('flash_mfu_module_scope', default=None)


@contextmanager
def capture_forward(audit):
    token = _active.set(audit if audit is not None and audit.active else None)
    try:
        yield
    finally:
        _active.reset(token)


@contextmanager
def capture_module_calls(owner, specs):
    """Observe real calls within the sampled forward; never infer from losses.

    Hooks are removed before backward. Consequently checkpoint replay is not
    observed and grad mode alone is not used to infer recomputation.
    """
    audit = _active.get()
    if audit is None:
        yield
        return
    handles = []
    scope, origin_thread = object(), threading.get_ident()
    scope_token = _module_scope.set(scope)
    try:
        targets = []
        for attr, label in specs:
            try:
                module = getattr(owner, attr)
                if not isinstance(module, torch.nn.Module):
                    raise TypeError('target is not a module')
                targets.append((module, label))
            except Exception as exc:
                audit.module_observation_errors.append({'path': label, 'error_type': type(exc).__name__})
        for module, label in targets:
            if sum(candidate is module for candidate, _ in targets) > 1:
                audit.module_observation_errors.append({'path': label, 'error_type': 'AliasedModule'})
                continue
            if sum(candidate_label == label for _, candidate_label in targets) > 1:
                audit.module_observation_errors.append({'path': label, 'error_type': 'AmbiguousLabel'})
                continue
            try:
                state = {'depth': 0, 'reentered': False}
                def belongs():
                    return (_active.get() is audit and _module_scope.get() is scope
                            and threading.get_ident() == origin_thread)
                def prehook(_module, _args, _kwargs, *, _state=state):
                    if not belongs():
                        return
                    if _state['depth']:
                        _state['reentered'] = True
                    else:
                        _state['reentered'] = False
                    _state['depth'] += 1
                def hook(_module, args, kwargs, output, *, _label=label, _state=state):
                    if not belongs():
                        return
                    depth = _state['depth']
                    _state['depth'] = max(0, depth - 1)
                    if depth != 1 or _state['reentered']:
                        if depth == 1:
                            audit.module_observation_errors.append({'path': _label, 'error_type': 'ReentrantInvocation'})
                        return
                    try:
                        audit.observe_module_call(_label, args, kwargs, output)
                    except Exception as exc:
                        audit.module_observation_errors.append({'path': _label, 'error_type': type(exc).__name__})
                pre = module.register_forward_pre_hook(prehook, with_kwargs=True)
                try:
                    post = module.register_forward_hook(hook, with_kwargs=True, always_call=True)
                except Exception:
                    pre.remove()
                    raise
                handles.extend((pre, post))
            except Exception as exc:
                audit.module_observation_errors.append({'path': label, 'error_type': type(exc).__name__})
        yield
    finally:
        try:
            for handle in reversed(handles):
                handle.remove()
        finally:
            _module_scope.reset(scope_token)


def record_qsa(indexer, selected_ids, valid_lengths, *, block_size, mtp, query_chunk, query):
    audit = _active.get()
    if audit is not None:
        audit.observe_qsa(indexer, selected_ids, valid_lengths, block_size=block_size,
                          mtp=mtp, query_chunk=query_chunk, query=query)


def prepare_qsa_core(core, selection, query):
    audit = _active.get()
    if audit is None:
        return None
    from .qsa_backend_audit import classify_control_flow, pinned_contract
    return classify_control_flow(core, selection, int(query.shape[0]), pinned_contract())


def record_qsa_core(indexer, core, selection, query, key, value, segment_lengths, valid_lengths, *, mtp,
                    pre_backend=None):
    audit = _active.get()
    if audit is not None:
        audit.observe_qsa_core(indexer, core, selection, query, key, value,
                               segment_lengths, valid_lengths, mtp=mtp, pre_backend=pre_backend)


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
        self.qsa_main = []
        self.module_calls = []
        self.module_observation_errors = []
        self.elapsed = None
        self.iteration = iteration
        if iteration % self.interval:
            return
        self._sync()
        self.started = self._clock()
        self.active = True

    def observe_qsa(self, indexer, selected_ids, valid_lengths, *, block_size, mtp, query_chunk, query):
        """Count native KL selection in bounded chunks, retaining only GPU scalars."""
        selected_total = torch.zeros((), dtype=torch.int64, device=query.device)
        teacher_total = torch.zeros_like(selected_total)
        candidate_cells = 0
        valid_queries = 0
        for real, ids in zip(valid_lengths, selected_ids, strict=True):
            end = max(0, real - int(mtp))
            valid_queries += max(0, end - block_size + 1)
            for start in range(block_size - 1, end, query_chunk):
                stop = min(end, start + query_chunk)
                chosen = ids[start:stop].ge(0).sum(dim=1, dtype=torch.int64)
                positions = torch.arange(start, stop, device=query.device, dtype=torch.int64)
                selected_total = selected_total + chosen.sum()
                teacher_total = teacher_total + (chosen * block_size + (positions + 1) % block_size).sum()
                candidate_cells += (stop - start) * (stop // block_size)
        self.qsa.append({'name': self.qsa_names.get(id(indexer)), 'microbatch_index': len(self.rows), 'mtp': bool(mtp),
                         'block_size': block_size,
                         'indexer_input_rows': query.shape[0], 'valid_lengths': list(valid_lengths),
                         'kl_queries': valid_queries, 'kl_candidate_score_cells': candidate_cells,
                         '_selected': selected_total, '_teacher': teacher_total})

    def observe_qsa_core(self, indexer, core, selection, query, key, value, segment_lengths, valid_lengths, *, mtp,
                         pre_backend=None):
        from .qsa_backend_audit import observe_core
        observation = observe_core(core, selection, query, key, value, segment_lengths, valid_lengths, mtp=mtp)
        if pre_backend is None or observation['backend'] != pre_backend:
            observation['backend'] = 'unknown'
        observation.update(name=self.qsa_names.get(id(indexer)), microbatch_index=len(self.rows), mtp=mtp)
        self.qsa_main.append(observation)

    def observe_module_call(self, path, args, kwargs, output):
        def first_tensor(values):
            return next((value for value in values if isinstance(value, torch.Tensor)), None)
        input_tensor = first_tensor(args)
        if input_tensor is None:
            input_tensor = first_tensor(kwargs.values())
        output_tensor = first_tensor(output) if isinstance(output, (tuple, list)) else output
        def shape(tensor):
            if not isinstance(tensor, torch.Tensor) or any(type(x) is not int for x in tensor.shape):
                return None
            return list(tensor.shape)
        input_shape, output_shape = shape(input_tensor), shape(output_tensor)
        self.module_calls.append({
            'path': path, 'microbatch_index': len(self.rows),
            'capture_scope': 'sampled_model_forward', 'recompute': 'unknown',
            'grad_enabled': torch.is_grad_enabled(),
            'input_shape': input_shape, 'output_shape': output_shape,
            'head_input_rows_from_call_shape': (math.prod(input_shape[:-1])
                                                 if path in ('lm_head', 'mtp_head') and input_shape else None),
        })

    def observe(self, batch, output):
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

    def end(self):
        if self.active:
            self._sync()
            self.elapsed = self._clock() - self.started
            if not math.isfinite(self.elapsed) or self.elapsed <= 0:
                raise ValueError('invalid sampled step duration')
            if self.qsa:
                values = torch.stack([torch.stack((item.pop('_selected'), item.pop('_teacher')))
                                      for item in self.qsa]).cpu().tolist()
                for item, (selected, teacher) in zip(self.qsa, values, strict=True):
                    item['kl_selected_block_pairs'] = selected
                    item['kl_teacher_token_pairs'] = teacher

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
            'qsa_main_observations': self.qsa_main,
            'module_calls': self.module_calls,
            'module_observation_errors': self.module_observation_errors,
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
    return result
