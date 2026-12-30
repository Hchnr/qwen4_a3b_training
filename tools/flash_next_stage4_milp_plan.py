"""Optional isolated exact-cover MILP for fresh private research plans.

Not imported by the training runtime or launcher. Only sensitive geometry and
solution indices cross anonymous subprocess pipes; no raw records, paths,
fingerprints or solver output are logged or written to disk. Timeout and any
unverified solver result mean unknown, never infeasible.
"""
from itertools import combinations
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

from tools.flash_next_stage4_fresh_plan import (FreshNodePlan, FreshPlanIssue, _dims,
                                                _validated_source, audit_fresh_node)

_UNKNOWN = frozenset({'solver_unavailable', 'candidate_budget', 'solver_timeout_or_unproven',
                      'solver_failure', 'invalid_solution', 'solver_configuration', 'solver_child_uninterruptible',
                      'solver_version_mismatch'})


class MilpPlanUnknown(RuntimeError):
    def __init__(self, code):
        if code not in _UNKNOWN:
            raise ValueError('invalid MILP diagnostic code')
        self.code = code
        super().__init__('fresh MILP plan is unknown')


def _columns(dims, *, deadline, max_candidates):
    columns = []
    for size in (3, 2, 1):
        for index, group in enumerate(combinations(range(len(dims)), size)):
            if index % 256 == 0 and time.monotonic() >= deadline:
                raise MilpPlanUnknown('solver_timeout_or_unproven')
            if sum(dims[i][0] for i in group) <= 2048 and sum(dims[i][1] for i in group) <= 730:
                if len(columns) >= max_candidates:
                    raise MilpPlanUnknown('candidate_budget')
                columns.append(group)
    return columns


def solve_fresh_node_milp(source_packs, *, node, iteration, max_seconds=20, max_candidates=63000,
                          max_nodes=100000):
    """Return independently verified 8x3/8x4 plan, or an unknown result.

    The MILP selects exactly 24 feasible <=3-document packs, covers every
    occurrence once and selects >=8 multi-document packs. With no rank-specific
    restrictions, those 8 packs can be assigned one to each target rank and
    split to give four A-prime packs in identical rank-local order.
    """
    if (type(max_seconds) not in (int, float) or not math.isfinite(max_seconds) or not 0 <= max_seconds <= 30
            or type(max_candidates) is not int or not 1 <= max_candidates <= 63000
            or type(max_nodes) is not int or not 1 <= max_nodes <= 100000):
        raise MilpPlanUnknown('solver_configuration')
    source, samples = _validated_source(source_packs, node, iteration)
    ids = tuple(sorted(samples))
    dims = tuple(_dims(samples[ident]) for ident in ids)
    if (not 32 <= len(ids) <= 72 or sum(x[0] for x in dims) > 24 * 2048
            or sum(x[1] for x in dims) > 24 * 730):
        raise FreshPlanIssue('geometry_infeasible')
    deadline = time.monotonic() + max_seconds
    if time.monotonic() >= deadline:
        raise MilpPlanUnknown('solver_timeout_or_unproven')
    columns = _columns(dims, deadline=deadline, max_candidates=max_candidates)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise MilpPlanUnknown('solver_timeout_or_unproven')
    payload = struct.pack('!4sIdII', b'FNM1', len(dims), remaining, max_nodes, max_candidates)
    payload += b''.join(struct.pack('!HH', *pair) for pair in dims)
    env = os.environ.copy()
    env.update({'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                'MKL_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1'})
    worker = Path(__file__).with_name('flash_next_stage4_highs_worker.py').resolve(strict=True)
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
            raise MilpPlanUnknown('solver_timeout_or_unproven') from None
    except MilpPlanUnknown:
        raise
    except Exception:
        raise MilpPlanUnknown('solver_failure') from None
    if output == b'N':
        raise MilpPlanUnknown('solver_unavailable')
    if output == b'V':
        raise MilpPlanUnknown('solver_version_mismatch')
    if time.monotonic() > deadline or proc.returncode != 0 or output == b'U':
        raise MilpPlanUnknown('solver_timeout_or_unproven')
    if len(output) != 97 or output[:1] != b'O':
        raise MilpPlanUnknown('invalid_solution')
    indexes = struct.unpack('!24I', output[1:])
    if len(set(indexes)) != 24 or any(index >= len(columns) for index in indexes):
        raise MilpPlanUnknown('invalid_solution')
    selected = [columns[index] for index in indexes]
    occurrence = [item for group in selected for item in group]
    if (len(selected) != 24 or sorted(occurrence) != list(range(len(ids)))
            or sum(len(group) >= 2 for group in selected) < 8
            or any(not 1 <= len(group) <= 3 or sum(dims[i][0] for i in group) > 2048
                   or sum(dims[i][1] for i in group) > 730 for group in selected)):
        raise MilpPlanUnknown('invalid_solution')
    multi = [tuple(ids[i] for i in group) for group in selected if len(group) >= 2]
    other = [tuple(ids[i] for i in group) for group in selected if len(group) == 1]
    ranks = [[multi.pop(0)] for _ in range(8)]
    rest = multi + other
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
