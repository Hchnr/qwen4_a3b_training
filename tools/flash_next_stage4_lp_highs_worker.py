"""Private LP dual worker; geometry in, scaled weights out, anonymous pipes only."""
from collections import Counter
from itertools import combinations_with_replacement
import math
import struct
import sys


def main():
    raw = sys.stdin.buffer.read(4096)
    header = struct.calcsize('!4sIdI')
    if len(raw) < header:
        return 1
    magic, n, seconds, max_patterns = struct.unpack('!4sIdI', raw[:header])
    if (magic != b'FLP1' or not 1 <= n <= 72 or not 0 < seconds <= 30
            or not 1 <= max_patterns <= 63000 or len(raw) != header + 6 * n):
        return 1
    types = [struct.unpack_from('!HHH', raw, header + 6 * i) for i in range(n)]
    if (types != sorted(types) or len({x[:2] for x in types}) != n
            or not 32 <= sum(x[2] for x in types) <= 72
            or any(not 0 < length <= 2048 or not 0 <= vision <= min(length, 730) or not 1 <= count <= 72
                   for length, vision, count in types)):
        return 1
    try:
        import numpy as np
        import scipy
        if scipy.__version__ != '1.16.3':
            sys.stdout.buffer.write(b'V'); return 0
        from scipy.optimize import linprog
        from scipy.sparse import csr_matrix
    except (ImportError, ModuleNotFoundError):
        sys.stdout.buffer.write(b'N'); return 0
    patterns = []
    for size in (1, 2, 3):
        for pattern in combinations_with_replacement(range(n), size):
            counts = Counter(pattern)
            if (sum(types[i][0] for i in pattern) <= 2048 and sum(types[i][1] for i in pattern) <= 730
                    and all(count <= types[i][2] for i, count in counts.items())):
                if len(patterns) >= max_patterns:
                    sys.stdout.buffer.write(b'U'); return 0
                patterns.append(pattern)
    rows, cols, values = [], [], []
    for row, pattern in enumerate(patterns):
        for item, count in Counter(pattern).items():
            rows.append(row); cols.append(item); values.append(float(count))
    matrix = csr_matrix((values, (rows, cols)), shape=(len(patterns), n))
    try:
        result = linprog(c=-np.asarray([x[2] for x in types], dtype=float), A_ub=matrix,
                         b_ub=np.ones(len(patterns)), bounds=(0, None), method='highs',
                         options={'disp': False, 'time_limit': seconds, 'threads': 1})
    except Exception:
        sys.stdout.buffer.write(b'U'); return 0
    if result.status != 0 or result.x is None:
        sys.stdout.buffer.write(b'U'); return 0
    x = np.asarray(result.x)
    if x.shape != (n,) or not np.isfinite(x).all() or np.any(x < -1e-7) or np.any(x > 1 + 1e-7):
        sys.stdout.buffer.write(b'U'); return 0
    scale = 100_000_000
    weights = [int(math.floor(max(0.0, min(1.0, float(value))) * scale)) for value in x]
    largest = max((sum(weights[i] for i in pattern) for pattern in patterns), default=0)
    if largest > scale:
        weights = [weight * scale // largest for weight in weights]
    if any(sum(weights[i] for i in pattern) > scale for pattern in patterns):
        sys.stdout.buffer.write(b'U'); return 0
    sys.stdout.buffer.write(b'O' + struct.pack('!Q', scale) + b''.join(struct.pack('!Q', w) for w in weights))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
