"""Optional offline LP-dual lower bound with independent exact integer check.

Sensitive geometry/weights cross anonymous pipes only. No identities, paths,
raw geometry, weights or sample data are logged or written to disk. A checked
bound >24 proves no packing exists under the stated capacities for these input
geometries; any missing certificate or insufficient bound remains UNKNOWN.
"""
from collections import Counter
from dataclasses import dataclass
from itertools import combinations_with_replacement
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

from tools.flash_next_stage4_milp_plan import MilpPlanUnknown


@dataclass(frozen=True)
class ExactLpBound:
    status: str
    numerator: int
    denominator: int
    pattern_count: int


def _patterns(types, *, deadline, max_patterns):
    patterns = []
    for size in (1, 2, 3):
        for index, pattern in enumerate(combinations_with_replacement(range(len(types)), size)):
            if index % 256 == 0 and time.monotonic() >= deadline:
                raise MilpPlanUnknown('solver_timeout_or_unproven')
            counts = Counter(pattern)
            if (sum(types[i][0] for i in pattern) <= 2048 and sum(types[i][1] for i in pattern) <= 730
                    and all(count <= types[i][2] for i, count in counts.items())):
                if len(patterns) >= max_patterns:
                    raise MilpPlanUnknown('candidate_budget')
                patterns.append(pattern)
    return patterns


def _verify_exact(types, patterns, weights, scale):
    """Independent integer feasibility and objective; no float comparisons."""
    if (type(scale) is not int or not 1 <= scale <= 10**12 or type(weights) not in (tuple, list)
            or len(weights) != len(types) or any(type(w) is not int or not 0 <= w <= scale for w in weights)):
        raise MilpPlanUnknown('invalid_solution')
    if any(sum(weights[i] for i in pattern) > scale for pattern in patterns):
        raise MilpPlanUnknown('invalid_solution')
    numerator = sum(types[i][2] * weights[i] for i in range(len(types)))
    return ExactLpBound('PROVEN_GT_24' if numerator > 24 * scale else 'UNKNOWN', numerator, scale, len(patterns))


def solve_lp_lower_bound(geometries, *, max_seconds=20, max_patterns=63000):
    if (type(max_seconds) not in (int, float) or not math.isfinite(max_seconds) or not 0 <= max_seconds <= 30
            or type(max_patterns) is not int or not 1 <= max_patterns <= 63000
            or type(geometries) not in (tuple, list) or not 32 <= len(geometries) <= 72):
        raise MilpPlanUnknown('solver_configuration')
    for pair in geometries:
        if (type(pair) is not tuple or len(pair) != 2 or any(type(x) is not int for x in pair)
                or not 0 < pair[0] <= 2048 or not 0 <= pair[1] <= min(pair[0], 730)):
            raise MilpPlanUnknown('solver_configuration')
    counts = Counter(geometries)
    types = tuple((length, vision, count) for (length, vision), count in sorted(counts.items()))
    deadline = time.monotonic() + max_seconds
    if time.monotonic() >= deadline:
        raise MilpPlanUnknown('solver_timeout_or_unproven')
    patterns = _patterns(types, deadline=deadline, max_patterns=max_patterns)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise MilpPlanUnknown('solver_timeout_or_unproven')
    payload = struct.pack('!4sIdI', b'FLP1', len(types), remaining, max_patterns)
    payload += b''.join(struct.pack('!HHH', *row) for row in types)
    env = os.environ.copy()
    env.update({'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                'MKL_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1'})
    worker = Path(__file__).with_name('flash_next_stage4_lp_highs_worker.py').resolve(strict=True)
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
    if len(output) != 9 + 8 * len(types) or output[:1] != b'O':
        raise MilpPlanUnknown('invalid_solution')
    scale = struct.unpack_from('!Q', output, 1)[0]
    weights = [struct.unpack_from('!Q', output, 9 + 8 * i)[0] for i in range(len(types))]
    return _verify_exact(types, patterns, weights, scale)
