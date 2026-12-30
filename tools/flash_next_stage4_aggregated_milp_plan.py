"""Optional geometry-type MILP for private fresh plans; offline research only.

Identical geometries share pattern-count variables only inside the solver.
Every original occurrence is restored in stable order and independently
verified. Geometry, type counts, and solution indexes are sensitive and are
sent only via anonymous subprocess pipes; no raw records or logs are written.
"""
from collections import Counter, deque
from itertools import combinations_with_replacement
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

from tools.flash_next_stage4_fresh_plan import FreshNodePlan, FreshPlanIssue, _dims, _validated_source, audit_fresh_node
from tools.flash_next_stage4_milp_plan import MilpPlanUnknown


class AggregatedMilpUnknown(MilpPlanUnknown):
    """Optional safe solver status; still never a feasibility conclusion."""
    def __init__(self, code, *, solver_status=None, integer_incumbent=None, solver_phase='not_available'):
        super().__init__(code)
        self.solver_status = solver_status
        self.integer_incumbent = integer_incumbent
        self.solver_phase = solver_phase


def _patterns(types, *, deadline, max_patterns):
    result = []
    for size in (3, 2, 1):
        for index, pattern in enumerate(combinations_with_replacement(range(len(types)), size)):
            if index % 256 == 0 and time.monotonic() >= deadline:
                raise MilpPlanUnknown('solver_timeout_or_unproven')
            counts = Counter(pattern)
            if (sum(types[i][0] for i in pattern) <= 2048 and sum(types[i][1] for i in pattern) <= 730
                    and all(count <= types[i][2] for i, count in counts.items())):
                if len(result) >= max_patterns:
                    raise MilpPlanUnknown('candidate_budget')
                result.append(pattern)
    return result


def solve_aggregated_node_milp(source_packs, *, node, iteration, max_seconds=20, max_patterns=63000,
                               max_nodes=100000):
    """Construct and verify a complete plan, or return a typed unknown error."""
    if (type(max_seconds) not in (int, float) or not math.isfinite(max_seconds) or not 0 <= max_seconds <= 30
            or type(max_patterns) is not int or not 1 <= max_patterns <= 63000
            or type(max_nodes) is not int or not 1 <= max_nodes <= 100000):
        raise MilpPlanUnknown('solver_configuration')
    source, samples = _validated_source(source_packs, node, iteration)
    ids = tuple(sorted(samples))
    dims = {ident: _dims(samples[ident]) for ident in ids}
    if (not 32 <= len(ids) <= 72 or sum(x[0] for x in dims.values()) > 24 * 2048
            or sum(x[1] for x in dims.values()) > 24 * 730):
        raise FreshPlanIssue('geometry_infeasible')
    by_geometry = {}
    for ident in ids:
        by_geometry.setdefault(dims[ident], []).append(ident)
    types = tuple((length, vision, len(members)) for (length, vision), members in sorted(by_geometry.items()))
    deadline = time.monotonic() + max_seconds
    if time.monotonic() >= deadline:
        raise MilpPlanUnknown('solver_timeout_or_unproven')
    patterns = _patterns(types, deadline=deadline, max_patterns=max_patterns)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise MilpPlanUnknown('solver_timeout_or_unproven')
    payload = struct.pack('!4sIdII', b'FNA1', len(types), remaining, max_nodes, max_patterns)
    payload += b''.join(struct.pack('!HHH', *row) for row in types)
    env = os.environ.copy()
    env.update({'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                'MKL_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1'})
    worker = Path(__file__).with_name('flash_next_stage4_aggregated_highs_worker.py').resolve(strict=True)
    try:
        proc = subprocess.Popen([sys.executable, '-I', '-B', str(worker)], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env)
        try:
            output, _ = proc.communicate(payload, timeout=max(0.001, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                raise MilpPlanUnknown('solver_child_uninterruptible') from None
            raise AggregatedMilpUnknown('solver_timeout_or_unproven', solver_phase='wall_timeout') from None
    except MilpPlanUnknown:
        raise
    except Exception:
        raise MilpPlanUnknown('solver_failure') from None
    if output == b'N':
        raise MilpPlanUnknown('solver_unavailable')
    if output == b'V':
        raise MilpPlanUnknown('solver_version_mismatch')
    if len(output) == 4 and output[:1] == b'D':
        status, incumbent, phase = output[1:]
        phases = {1: 'solve_result', 2: 'solve_exception', 3: 'candidate_enumeration', 4: 'integer_validation',
                  5: 'matrix_construction', 6: 'input_validation', 7: 'solver_import'}
        if status not in (0, 1, 2, 3, 4, 255) or incumbent not in (0, 1, 2) or phase not in phases:
            raise MilpPlanUnknown('invalid_solution')
        raise AggregatedMilpUnknown('solver_timeout_or_unproven',
            solver_status=None if status == 255 else status,
            integer_incumbent=None if incumbent == 2 else bool(incumbent), solver_phase=phases[phase])
    if time.monotonic() > deadline or proc.returncode != 0 or output == b'U':
        raise MilpPlanUnknown('solver_timeout_or_unproven')
    if len(output) < 5 or output[:1] != b'O':
        raise MilpPlanUnknown('invalid_solution')
    count = struct.unpack('!I', output[1:5])[0]
    if not 1 <= count <= 24 or len(output) != 5 + count * 6:
        raise MilpPlanUnknown('invalid_solution')
    selected = [struct.unpack_from('!IH', output, 5 + i * 6) for i in range(count)]
    if len({index for index, _ in selected}) != count or any(index >= len(patterns) or not 1 <= qty <= 24
                                                               for index, qty in selected):
        raise MilpPlanUnknown('invalid_solution')
    packs = [patterns[index] for index, qty in selected for _ in range(qty)]
    observed = Counter(item for pack in packs for item in pack)
    if (len(packs) != 24 or observed != Counter({index: types[index][2] for index in range(len(types))})
            or sum(len(pack) >= 2 for pack in packs) < 8
            or any(not 1 <= len(pack) <= 3 or sum(types[i][0] for i in pack) > 2048
                   or sum(types[i][1] for i in pack) > 730 for pack in packs)):
        raise MilpPlanUnknown('invalid_solution')
    remaining_ids = [deque(by_geometry[(length, vision)]) for length, vision, _ in types]
    expanded = [tuple(remaining_ids[index].popleft() for index in pack) for pack in packs]
    if any(remaining_ids) or Counter(ident for pack in expanded for ident in pack) != Counter({ident: 1 for ident in ids}):
        raise MilpPlanUnknown('invalid_solution')
    multi, single = [p for p in expanded if len(p) >= 2], [p for p in expanded if len(p) == 1]
    ranks = [[multi.pop(0)] for _ in range(8)]
    rest = multi + single
    for rank in ranks:
        rank.extend((rest.pop(0), rest.pop(0)))
    b = tuple(tuple(rank) for rank in ranks)
    aprime = tuple(((rank[0][0],), tuple(rank[0][1:]), *rank[1:]) for rank in b)
    plan = FreshNodePlan(node, iteration, tuple(source[key] for key in sorted(source)), aprime, b)
    try:
        audit_fresh_node(plan)
    except Exception:
        raise MilpPlanUnknown('invalid_solution') from None
    return plan
