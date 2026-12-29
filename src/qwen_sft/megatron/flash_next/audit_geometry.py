"""Opt-in runtime observations for Flash-Next workload auditing.

This is an isolated collector, not a model hook. Callers must pass tensors
observed at real forward operations. QSA observations are bounded by query
chunks and stored as CPU bitsets, never as full multihead attention matrices.
CPU copies synchronize devices and the per-row checks are costly. This is for
diagnostics, not a zero-overhead performance path. It is not connected to the
training loop and does not synthesize missing events.
"""

import torch


class MissingGeometryObservation(RuntimeError):
    """An audit was requested before every required observation arrived."""


def _int(value, name, *, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def _indices(value, *, name):
    if not isinstance(value, torch.Tensor) or value.ndim != 1 or value.dtype not in (torch.int32, torch.int64):
        raise ValueError(f'{name} must be a one-dimensional integer tensor')
    items = value.detach().cpu().tolist()
    if len(set(items)) != len(items):
        raise ValueError(f'{name} contains duplicate positions')
    return items


def _mask(value, *, ndim, name, max_rows=None, max_columns=None):
    if not isinstance(value, torch.Tensor) or value.ndim != ndim or value.dtype != torch.bool:
        raise ValueError(f'{name} must be a {ndim}-dimensional boolean tensor')
    if ((max_rows is not None and value.shape[0] > max_rows)
            or (max_columns is not None and value.shape[1] > max_columns)):
        raise ValueError(f'{name} exceeds bounded chunk size')
    return value.detach().cpu()


def _unique_put(destination, values, label):
    overlap = destination.keys() & values.keys()
    if overlap:
        raise ValueError(f'duplicate {label} observations: {sorted(overlap)[:4]}')
    destination.update(values)


def _bitmap(indices, extent):
    """Pack bounded nonnegative IDs into an integer, little-endian by bit."""
    packed = bytearray((extent + 7) // 8)
    for index in indices:
        packed[index // 8] |= 1 << (index % 8)
    return int.from_bytes(packed, 'little')


class MicrobatchGeometry:
    """Capture observations for a packed microbatch, using flattened row IDs."""

    def __init__(self, global_id, *, real_lengths, physical_length, layer_types,
                 num_experts, topk, block_size, budget_blocks, spatial_merge_size, max_query_chunk=64):
        self.global_id = _int(global_id, 'global_id')
        self.physical = _int(physical_length, 'physical_length', minimum=1)
        self.experts = _int(num_experts, 'num_experts', minimum=1)
        self.topk = _int(topk, 'topk', minimum=1)
        self.block = _int(block_size, 'block_size', minimum=1)
        self.budget = _int(budget_blocks, 'budget_blocks', minimum=1)
        self.merge = _int(spatial_merge_size, 'spatial_merge_size', minimum=1) ** 2
        self.max_query_chunk = _int(max_query_chunk, 'max_query_chunk', minimum=1)
        if (self.topk > self.experts or not isinstance(real_lengths, (list, tuple)) or not real_lengths
                or any(type(n) is not int or n < 1 for n in real_lengths)
                or sum(real_lengths) > self.physical or not isinstance(layer_types, (list, tuple))
                or not layer_types or any(x not in ('linear_attention', 'full_attention') for x in layer_types)):
            raise ValueError('invalid microbatch geometry')
        self.layers = [f'trunk.{i}' for i in range(len(layer_types))] + ['mtp.0']
        self.qsa_names = [f'trunk.{i}' for i, kind in enumerate(layer_types) if kind == 'full_attention'] + ['mtp.0']
        self.positions = {}
        self.mtp_rows = set()
        offset = 0
        for length in real_lengths:
            for pos in range(length):
                self.positions[offset + pos] = pos
                if pos < length - 1:
                    self.mtp_rows.add(offset + pos)
            offset += length
        self.real_rows = set(self.positions)
        self._mtp = None
        self._mtp_forward_rows = None
        self._vision = None
        self._heads = {}
        self._routers = {}
        self._qsa = {name: {'indexer': None, 'selection': {}, 'attention': {}, 'teacher': {},
                            'selection_seen': False, 'attention_seen': False, 'teacher_seen': False}
                     for name in self.qsa_names}
        self._execution_qsa = {name: {'projection': None, 'queries': {}, 'seen': False}
                               for name in self.qsa_names}

    def _valid_rows(self, layer):
        if layer not in self.layers:
            raise ValueError(f'unknown layer {layer}')
        return self.mtp_rows if layer == 'mtp.0' else self.real_rows

    def observe_mtp(self, next_input_valid, *, is_recompute=False):
        if is_recompute:
            return
        if self._mtp is not None:
            raise ValueError('duplicate MTP observation')
        mask = _mask(next_input_valid, ndim=1, name='MTP next-input mask')
        if len(mask) != self.physical:
            raise ValueError('MTP mask must cover all physical positions')
        positions = set(torch.nonzero(mask, as_tuple=True)[0].tolist())
        if positions != self.mtp_rows:
            raise ValueError('MTP mask disagrees with packed document boundaries')
        self._mtp = len(positions)

    def observe_mtp_forward(self, row_indices, *, is_recompute=False):
        """Record rows actually processed by MTP, including masked and padding rows."""
        if is_recompute:
            return
        if self._mtp_forward_rows is not None:
            raise ValueError('duplicate MTP forward observation')
        rows = set(_indices(row_indices, name='MTP forward rows'))
        if not rows <= set(range(self.physical)):
            raise ValueError('MTP forward row is outside the physical batch')
        self._mtp_forward_rows = rows

    def observe_vision(self, image_grid_thw, patch_tensor, merged_features, *, is_recompute=False):
        """Record real tensor shapes at a vision forward and its merger output."""
        if is_recompute:
            return
        if self._vision is not None:
            raise ValueError('duplicate vision forward')
        if (not isinstance(image_grid_thw, torch.Tensor) or image_grid_thw.ndim != 2
                or image_grid_thw.shape[1] != 3 or image_grid_thw.dtype not in (torch.int32, torch.int64)
                or not len(image_grid_thw) or not isinstance(patch_tensor, torch.Tensor) or patch_tensor.ndim < 2
                or not isinstance(merged_features, torch.Tensor) or merged_features.ndim != 2):
            raise ValueError('invalid observed vision tensors')
        grids = image_grid_thw.detach().cpu().tolist()
        raw = merged = 0
        for t, h, w in grids:
            if min(t, h, w) < 1 or h * w % self.merge:
                raise ValueError('invalid vision grid')
            raw += t * h * w
            merged += t * h * w // self.merge
        if patch_tensor.shape[0] != raw or merged_features.shape[0] != merged:
            raise ValueError('vision tensor sizes do not match the observed grid')
        self._vision = {'grid': grids, 'raw_patches': raw, 'merged_tokens': merged}

    def observe_head(self, name, projected_row_indices, *, is_recompute=False):
        """Record all physical rows actually submitted to the main or MTP head."""
        if is_recompute:
            return
        if name not in ('lm_head', 'mtp_head') or name in self._heads:
            raise ValueError('invalid or duplicate head observation')
        rows = set(_indices(projected_row_indices, name=name))
        valid = self.real_rows if name == 'lm_head' else self.mtp_rows
        if not rows <= set(range(self.physical)):
            raise ValueError('head observation includes a row outside the physical batch')
        self._heads[name] = {'useful': len(rows & valid), 'executed': len(rows)}

    def observe_router(self, layer, routing_map, useful_mask, *, is_recompute=False):
        """Capture actual per-token expert IDs or boolean dispatch map once."""
        if is_recompute:
            return
        valid = self._valid_rows(layer)
        if layer in self._routers:
            raise ValueError(f'duplicate router observation for {layer}')
        useful = _mask(useful_mask, ndim=1, name='router useful mask')
        if len(useful) != self.physical or set(torch.nonzero(useful, as_tuple=True)[0].tolist()) != valid:
            raise ValueError('router useful mask disagrees with packed positions')
        if not isinstance(routing_map, torch.Tensor) or routing_map.ndim != 2 or routing_map.shape[0] != self.physical:
            raise ValueError('invalid routing map')
        routes = routing_map.detach().cpu()
        if routes.dtype == torch.bool and routes.shape[1] == self.experts:
            counts = routes.sum(0, dtype=torch.int64)
            per_row = routes.sum(1, dtype=torch.int64)
        elif routes.dtype in (torch.int32, torch.int64) and routes.shape[1] == self.topk:
            if bool(((routes < -1) | (routes >= self.experts)).any()):
                raise ValueError('router expert ID out of range')
            ordered = routes.sort(dim=1).values
            if bool(((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any()):
                raise ValueError('duplicate expert within a router row')
            selected = routes >= 0
            counts = torch.bincount(routes[selected].long(), minlength=self.experts)
            per_row = selected.sum(1, dtype=torch.int64)
        else:
            raise ValueError('unsupported routing map dtype or dimensions')
        if bool((per_row > self.topk).any()):
            raise ValueError('router selected more than top-k experts')
        actual = int(counts.sum())
        self._routers[layer] = {'layer': layer, 'tokens': self.physical, 'topk': self.topk,
                                'expert_counts': counts.tolist(), 'expected_assignments': self.physical * self.topk,
                                'actual_assignments': actual, 'omitted_assignments': self.physical * self.topk - actual,
                                'useful_tokens': int(useful.sum()), 'useful_assignments': int(per_row[useful].sum())}

    def observe_indexer_projection(self, layer, projected_row_indices, *, is_recompute=False):
        """Record rows actually passed through the trainable indexer projection."""
        if is_recompute:
            return
        if layer not in self._qsa or self._qsa[layer]['indexer'] is not None:
            raise ValueError('invalid or duplicate QSA indexer observation')
        rows = set(_indices(projected_row_indices, name='indexer rows'))
        if not rows <= self._valid_rows(layer):
            raise ValueError('indexer observed a non-useful row')
        self._qsa[layer]['indexer'] = rows

    def observe_executed_indexer_projection(self, layer, projected_row_indices, *, is_recompute=False):
        """Record all physically projected rows, including padding and MTP tails."""
        if is_recompute:
            return
        if layer not in self._execution_qsa or self._execution_qsa[layer]['projection'] is not None:
            raise ValueError('invalid or duplicate executed indexer observation')
        rows = set(_indices(projected_row_indices, name='executed indexer rows'))
        if not rows <= set(range(self.physical)):
            raise ValueError('executed indexer row is outside the physical batch')
        self._execution_qsa[layer]['projection'] = rows

    def observe_executed_qsa(self, layer, query_rows, candidate_mask, selected_mask,
                             attention_mask, teacher_mask, *, is_recompute=False):
        """Observe physical query pairs from actual forward masks.

        Candidate/selected masks must share a shape. Attention and teacher
        masks may have different widths but must have one row per query. All
        masks describe actual forward execution, including padding and MTP
        tail rows, and are counted without deriving values from lengths.
        Mask pair counts exclude kernel tiling and are not hardware FLOPs.
        """
        if is_recompute:
            return
        if layer not in self._execution_qsa:
            raise ValueError(f'unknown QSA layer {layer}')
        rows = _indices(query_rows, name='executed QSA query rows')
        max_blocks = (self.physical + self.block - 1) // self.block
        masks = [_mask(x, ndim=2, name=name, max_rows=self.max_query_chunk, max_columns=width) for x, name, width in (
            (candidate_mask, 'executed candidate mask', max_blocks),
            (selected_mask, 'executed selected mask', max_blocks),
            (attention_mask, 'executed attention mask', self.physical + self.block - 1),
            (teacher_mask, 'executed teacher mask', self.physical + self.block - 1))]
        candidate, selected, attention, teacher = masks
        if (any(x.shape[0] != len(rows) for x in masks) or candidate.shape != selected.shape
                or len(rows) > self.max_query_chunk or bool((selected & ~candidate).any())
                or candidate.shape[1] > (self.physical + self.block - 1) // self.block
                or max(attention.shape[1], teacher.shape[1]) > self.physical + self.block - 1
                or not set(rows) <= set(range(self.physical))):
            raise ValueError('invalid executed QSA masks or query rows')
        actual = {}
        for i, row in enumerate(rows):
            actual[row] = {'candidate_block_pairs': int(candidate[i].sum()),
                           'selected_block_pairs': int(selected[i].sum()),
                           'attention_pairs': int(attention[i].sum()),
                           'teacher_token_pairs': int(teacher[i].sum()),
                           'candidate_score_cells': candidate.shape[1]}
        _unique_put(self._execution_qsa[layer]['queries'], actual, f'{layer} executed QSA')
        self._execution_qsa[layer]['seen'] = True

    def observe_selection(self, layer, query_rows, candidate_mask, selected_mask, *, is_recompute=False):
        """Record candidate and selected block masks from the real QSA path."""
        if is_recompute:
            return
        if layer not in self._qsa:
            raise ValueError(f'unknown QSA layer {layer}')
        rows = _indices(query_rows, name='selection query rows')
        max_blocks = (self.physical + self.block - 1) // self.block
        candidates = _mask(candidate_mask, ndim=2, name='candidate mask', max_rows=self.max_query_chunk,
                           max_columns=max_blocks)
        selected = _mask(selected_mask, ndim=2, name='selected mask', max_rows=self.max_query_chunk,
                         max_columns=max_blocks)
        if (candidates.shape != selected.shape or candidates.shape[0] != len(rows)
                or len(rows) > self.max_query_chunk
                or candidates.shape[1] > (self.physical + self.block - 1) // self.block
                or bool((selected & ~candidates).any())):
            raise ValueError('invalid candidate/selection masks')
        observed = {}
        for i, row in enumerate(rows):
            if row not in self._valid_rows(layer):
                raise ValueError('selection observed a non-useful row')
            blocks = (self.positions[row] + 1) // self.block
            expected = torch.arange(candidates.shape[1]) < blocks
            if not blocks or blocks > candidates.shape[1] or not torch.equal(candidates[i], expected):
                raise ValueError('candidate mask violates document boundaries')
            chosen = int(selected[i].sum())
            if chosen != min(blocks, self.budget):
                raise ValueError('selected block count violates budget')
            block_ids = torch.nonzero(selected[i], as_tuple=True)[0].tolist()
            observed[row] = (int(candidates[i].sum()), _bitmap(block_ids, candidates.shape[1]))
        _unique_put(self._qsa[layer]['selection'], observed, f'{layer} selection')
        self._qsa[layer]['selection_seen'] = True

    def observe_attention(self, layer, query_rows, token_positions, observed_token_mask, *, teacher=False, is_recompute=False):
        """Record visible query-token pairs from an actual attention mask.

        ``token_positions`` are the segment-local key positions associated
        with each mask column. For the detached teacher, pass only queries for
        which it ran. Padded columns must be false. Each query is recorded once.
        """
        if is_recompute:
            return
        if layer not in self._qsa:
            raise ValueError(f'unknown QSA layer {layer}')
        rows = _indices(query_rows, name='attention query rows')
        token_mask = _mask(observed_token_mask, ndim=2, name='attention token mask', max_rows=self.max_query_chunk,
                           max_columns=self.physical + self.block - 1)
        if (not isinstance(token_positions, torch.Tensor) or token_positions.ndim != 2
                or token_positions.dtype not in (torch.int32, torch.int64)
                or token_positions.shape != token_mask.shape or token_mask.shape[0] != len(rows)
                or len(rows) > self.max_query_chunk or token_mask.shape[1] > self.physical + self.block - 1):
            raise ValueError('attention mask and query rows disagree')
        valid = self._valid_rows(layer)
        if not set(rows) <= valid:
            raise ValueError('attention observed a non-useful query')
        positions = token_positions.detach().cpu()
        observed = {}
        for i, row in enumerate(rows):
            actual = positions[i][token_mask[i]].tolist()
            if len(actual) != len(set(actual)) or any(p < 0 or p > self.positions[row] for p in actual):
                raise ValueError('attention token positions contain duplicates or exceed the causal boundary')
            observed[row] = _bitmap(actual, self.positions[row] + 1)
        key = 'teacher' if teacher else 'attention'
        _unique_put(self._qsa[layer][key], observed, f'{layer} {key}')
        self._qsa[layer][f'{key}_seen'] = True

    def finish(self):
        missing = []
        if self._mtp is None:
            missing.append('MTP')
        if self._vision is None:
            missing.append('vision')
        missing.extend(name for name in ('lm_head', 'mtp_head') if name not in self._heads)
        missing.extend(f'router {name}' for name in self.layers if name not in self._routers)
        result_qsa = {}
        for name, stats in self._qsa.items():
            valid = self._valid_rows(name)
            eligible = {row for row in valid if (self.positions[row] + 1) // self.block}
            for key, expected in (('indexer', valid), ('selection', eligible), ('attention', valid), ('teacher', eligible)):
                actual = stats[key]
                if actual is None or set(actual) != expected or (key != 'indexer' and not stats[f'{key}_seen']):
                    missing.append(f'{name} {key}')
            if any(item.startswith(f'{name} ') for item in missing):
                continue
            for row in valid:
                blocks = (self.positions[row] + 1) // self.block
                chosen = stats['selection'][row][1] if blocks else 0
                full_block_mask = (1 << self.block) - 1
                expected_positions = sum(full_block_mask << (block_id * self.block)
                                         for block_id in range(blocks) if (chosen >> block_id) & 1)
                tail = (self.positions[row] + 1) % self.block
                expected_positions |= ((1 << tail) - 1) << (blocks * self.block)
                if stats['attention'][row] != expected_positions:
                    raise ValueError(f'{name} attention mask disagrees with selection at row {row}')
                if blocks and stats['teacher'][row] != expected_positions:
                    raise ValueError(f'{name} teacher mask disagrees with selection at row {row}')
            result_qsa[name] = {'indexer_tokens': len(stats['indexer']),
                                'attention_pairs': sum(x.bit_count() for x in stats['attention'].values()),
                                'candidate_block_pairs': sum(x[0] for x in stats['selection'].values()),
                                'selected_block_pairs': sum(x[1].bit_count() for x in stats['selection'].values()),
                                'teacher_token_pairs': sum(x.bit_count() for x in stats['teacher'].values())}
        if missing:
            raise MissingGeometryObservation(', '.join(missing))
        executed = {'lm_head_tokens': self._heads['lm_head']['executed'],
                    'mtp_head_tokens': self._heads['mtp_head']['executed'], 'qsa': {}}
        if self._mtp_forward_rows is not None:
            executed['mtp_tokens'] = len(self._mtp_forward_rows)
        for name, observed in self._execution_qsa.items():
            rows = observed['queries']
            expected = self._mtp_forward_rows if name == 'mtp.0' else set(range(self.physical))
            if observed['projection'] is None or not observed['seen'] or expected is None or set(rows) != expected:
                continue
            executed['qsa'][name] = {'indexer_tokens': len(observed['projection']),
                                     **{field: sum(row[field] for row in rows.values()) for field in (
                                         'candidate_block_pairs', 'selected_block_pairs', 'attention_pairs',
                                         'teacher_token_pairs', 'candidate_score_cells')}}
        return {'global_id': self.global_id, 'mtp_tokens': self._mtp,
                'lm_head_tokens': self._heads['lm_head']['useful'],
                'mtp_head_tokens': self._heads['mtp_head']['useful'], 'vision_forwards': 1,
                'vision': dict(self._vision), 'qsa': result_qsa, 'execution': executed}, self._routers


class StepGeometry:
    """Combine fully observed rank-local microbatches into flash-audit v1 records."""

    def __init__(self, *, rank, iteration, gradient_accumulation):
        self.rank = _int(rank, 'rank')
        self.iteration = _int(iteration, 'iteration', minimum=1)
        self.ga = _int(gradient_accumulation, 'gradient_accumulation', minimum=1)
        self._batches = {}

    def add(self, microbatch):
        if not isinstance(microbatch, MicrobatchGeometry):
            raise ValueError('expected MicrobatchGeometry')
        slot = microbatch.global_id
        first = (self.iteration - 1) * self.ga
        if not first <= slot < first + self.ga or slot in self._batches:
            raise ValueError('duplicate or out-of-step microbatch')
        self._batches[slot] = microbatch

    def finish(self):
        first = (self.iteration - 1) * self.ga
        if set(self._batches) != set(range(first, first + self.ga)):
            raise MissingGeometryObservation('incomplete step microbatches')
        batches, aggregate = [], {}
        for slot in sorted(self._batches):
            batch, routers = self._batches[slot].finish()
            batches.append(batch)
            if aggregate and set(aggregate) != set(routers):
                raise ValueError('router layer sets differ across microbatches')
            for name, row in routers.items():
                if name not in aggregate:
                    aggregate[name] = dict(row, expert_counts=row['expert_counts'].copy())
                    continue
                dst = aggregate[name]
                if dst['topk'] != row['topk'] or len(dst['expert_counts']) != len(row['expert_counts']):
                    raise ValueError('router geometry differs across microbatches')
                for field in ('tokens', 'expected_assignments', 'actual_assignments', 'omitted_assignments',
                              'useful_tokens', 'useful_assignments'):
                    dst[field] += row[field]
                dst['expert_counts'] = [a + b for a, b in zip(dst['expert_counts'], row['expert_counts'], strict=True)]
        audit = {'schema_version': 1, 'rank': self.rank, 'iteration': self.iteration, 'microbatches': batches}
        router = {'rank': self.rank, 'iteration': self.iteration, 'global_id': self.iteration - 1,
                  'first_global_slot': first, 'microbatches': self.ga, 'layers': list(aggregate.values())}
        return audit, router
