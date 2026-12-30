"""Isolated HiGHS worker. Anonymous binary pipes only; no logs or files."""
from itertools import combinations
import math
import struct
import sys


def main():
    raw = sys.stdin.buffer.read(4096)
    header = struct.calcsize('!4sIdII')
    if len(raw) < header:
        return 1
    magic, n, seconds, max_nodes, max_candidates = struct.unpack('!4sIdII', raw[:header])
    if (magic != b'FNM1' or not 32 <= n <= 72 or not 0 < seconds <= 30
            or not 1 <= max_nodes <= 100000 or not 1 <= max_candidates <= 63000
            or len(raw) != header + 4 * n):
        return 1
    dims = [struct.unpack_from('!HH', raw, header + 4 * i) for i in range(n)]
    if any(not 0 < length <= 2048 or not 0 <= vision <= min(length, 730) for length, vision in dims):
        return 1
    try:
        import numpy as np
        import scipy
        if scipy.__version__ != '1.16.3':
            sys.stdout.buffer.write(b'V')
            return 0
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import csc_matrix
    except (ImportError, ModuleNotFoundError):
        sys.stdout.buffer.write(b'N')
        return 0
    columns = []
    for size in (3, 2, 1):
        for group in combinations(range(n), size):
            if sum(dims[i][0] for i in group) <= 2048 and sum(dims[i][1] for i in group) <= 730:
                if len(columns) >= max_candidates:
                    sys.stdout.buffer.write(b'U')
                    return 0
                columns.append(group)
    rows, cols, values = [], [], []
    for column, group in enumerate(columns):
        for item in group:
            rows.append(item); cols.append(column); values.append(1.0)
        rows.append(n); cols.append(column); values.append(1.0)
        if len(group) >= 2:
            rows.append(n + 1); cols.append(column); values.append(1.0)
    matrix = csc_matrix((values, (rows, cols)), shape=(n + 2, len(columns)))
    lower = np.asarray([1.0] * n + [24.0, 8.0])
    upper = np.asarray([1.0] * n + [24.0, np.inf])
    try:
        result = milp(c=np.zeros(len(columns)), integrality=np.ones(len(columns), dtype=np.uint8),
                      bounds=Bounds(np.zeros(len(columns)), np.ones(len(columns))),
                      constraints=LinearConstraint(matrix, lower, upper),
                      options={'disp': False, 'time_limit': seconds, 'node_limit': max_nodes, 'mip_rel_gap': 0.0, 'threads': 1})
    except Exception:
        sys.stdout.buffer.write(b'U')
        return 0
    if result.status != 0 or result.x is None:
        sys.stdout.buffer.write(b'U')
        return 0
    vector = np.asarray(result.x)
    if (vector.shape != (len(columns),) or not np.isfinite(vector).all()
            or np.any(vector < -1e-7) or np.any(vector > 1 + 1e-7)
            or np.any(np.abs(vector - np.rint(vector)) > 1e-7)):
        sys.stdout.buffer.write(b'U')
        return 0
    chosen = np.flatnonzero(np.rint(vector).astype(np.uint8)).tolist()
    if len(chosen) != 24:
        sys.stdout.buffer.write(b'U')
        return 0
    sys.stdout.buffer.write(b'O' + struct.pack('!24I', *chosen))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
