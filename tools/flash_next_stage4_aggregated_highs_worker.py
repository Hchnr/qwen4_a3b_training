"""Offline HiGHS pattern-count worker; geometry only via anonymous pipes."""
from collections import Counter
from itertools import combinations_with_replacement
import struct
import sys

_STAGE = 6


def _diagnostic(status, incumbent, phase):
    # One-byte enums only: no data, patterns, paths, or raw error strings.
    sys.stdout.buffer.write(b'D' + bytes((status, incumbent, phase)))


def main():
    global _STAGE
    raw = sys.stdin.buffer.read(4096)
    header = struct.calcsize('!4sIdII')
    if len(raw) < header:
        return 1
    magic, n, seconds, max_nodes, max_patterns = struct.unpack('!4sIdII', raw[:header])
    if (magic != b'FNA1' or not 1 <= n <= 72 or not 0 < seconds <= 30
            or not 1 <= max_nodes <= 100000 or not 1 <= max_patterns <= 63000
            or len(raw) != header + 6 * n):
        return 1
    types = [struct.unpack_from('!HHH', raw, header + 6 * i) for i in range(n)]
    if (types != sorted(types) or len({x[:2] for x in types}) != n
            or not 32 <= sum(x[2] for x in types) <= 72
            or any(not 0 < length <= 2048 or not 0 <= vision <= min(length, 730) or not 1 <= count <= 72
                   for length, vision, count in types)):
        return 1
    _STAGE = 7
    try:
        import numpy as np
        import scipy
        if scipy.__version__ != '1.16.3':
            sys.stdout.buffer.write(b'V'); return 0
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import csc_matrix
    except (ImportError, ModuleNotFoundError):
        sys.stdout.buffer.write(b'N'); return 0
    _STAGE = 3
    patterns = []
    for size in (3, 2, 1):
        for pattern in combinations_with_replacement(range(n), size):
            counts = Counter(pattern)
            if (sum(types[i][0] for i in pattern) <= 2048 and sum(types[i][1] for i in pattern) <= 730
                    and all(count <= types[i][2] for i, count in counts.items())):
                if len(patterns) >= max_patterns:
                    _diagnostic(255, 2, 3); return 0
                patterns.append(pattern)
    _STAGE = 5
    rows, cols, values, bounds = [], [], [], []
    for column, pattern in enumerate(patterns):
        counts = Counter(pattern)
        for item, count in counts.items():
            rows.append(item); cols.append(column); values.append(float(count))
        rows.append(n); cols.append(column); values.append(1.0)
        if len(pattern) >= 2:
            rows.append(n + 1); cols.append(column); values.append(1.0)
        bounds.append(min(24, *(types[i][2] // count for i, count in counts.items())))
    matrix = csc_matrix((values, (rows, cols)), shape=(n + 2, len(patterns)))
    lower = np.asarray([x[2] for x in types] + [24, 8], dtype=float)
    upper = np.asarray([x[2] for x in types] + [24, np.inf], dtype=float)
    _STAGE = 2
    try:
        result = milp(c=np.zeros(len(patterns)), integrality=np.ones(len(patterns), dtype=np.uint8),
                      bounds=Bounds(np.zeros(len(patterns)), np.asarray(bounds)),
                      constraints=LinearConstraint(matrix, lower, upper),
                      options={'disp': False, 'time_limit': seconds, 'node_limit': max_nodes,
                               'mip_rel_gap': 0.0, 'threads': 1})
    except Exception:
        _diagnostic(255, 2, 2); return 0
    status = int(result.status) if type(result.status) in (int, np.int32, np.int64) and int(result.status) in range(5) else 255
    if result.x is None:
        if status != 0:
            _diagnostic(status, 0, 1); return 0
        _diagnostic(status, 0, 4); return 0
    _STAGE = 4
    x = np.asarray(result.x)
    integer = (x.shape == (len(patterns),) and np.isfinite(x).all()
               and bool(np.all(np.abs(x - np.rint(x)) <= 1e-7)))
    if status != 0:
        _diagnostic(status, int(integer), 1); return 0
    if (x.shape != (len(patterns),) or not np.isfinite(x).all() or np.any(x < -1e-7)
            or np.any(x - np.asarray(bounds) > 1e-7) or np.any(np.abs(x - np.rint(x)) > 1e-7)):
        _diagnostic(status, int(integer), 4); return 0
    chosen = [(int(i), int(round(x[i]))) for i in np.flatnonzero(np.rint(x))]
    if not 1 <= len(chosen) <= 24:
        _diagnostic(status, int(integer), 4); return 0
    sys.stdout.buffer.write(b'O' + struct.pack('!I', len(chosen)) +
                            b''.join(struct.pack('!IH', index, count) for index, count in chosen))
    return 0


if __name__ == '__main__':
    try:
        code = main()
    except BaseException:
        _diagnostic(255, 2, _STAGE)
        code = 1
    raise SystemExit(code)
