"""Private offline geometry feasibility experiment; never use as a training plan."""
from collections import Counter, deque
from itertools import combinations_with_replacement
import math
import sys
import time


def patterns_for(types, cap, max_docs=3):
    return [p for n in range(max_docs, 0, -1) for p in combinations_with_replacement(range(len(types)), n)
            if sum(types[i][0] for i in p) <= 2048 and sum(types[i][1] for i in p) <= cap
            and all(qty <= types[i][2] for i, qty in Counter(p).items())]


def verify_solution(types, cap, patterns, counts, max_docs=3):
    if (len(patterns) != len(counts) or any(type(x) is not int or x < 0 or x > 24 for x in counts)):
        raise ValueError('solution rejected')
    packs = [p for p, count in zip(patterns, counts) for _ in range(count)]
    if (len(packs) != 24 or any(not 1 <= len(p) <= max_docs or any(type(i) is not int or i < 0 or i >= len(types) for i in p)
            or sum(types[i][0] for i in p) > 2048 or sum(types[i][1] for i in p) > cap for p in packs)
            or Counter(i for p in packs for i in p) != Counter({i: t[2] for i, t in enumerate(types)})
            or sum(len(p) >= 2 for p in packs) < 8):
        raise ValueError('solution rejected')
    queues = [deque((i, n) for n in range(t[2])) for i, t in enumerate(types)]
    expanded = [tuple(queues[i].popleft() for i in p) for p in packs]
    expected = Counter((i, n) for i, t in enumerate(types) for n in range(t[2]))
    if any(queues) or Counter(x for p in expanded for x in p) != expected:
        raise ValueError('occurrence coverage rejected')
    multi = [p for p in expanded if len(p) >= 2]
    single = [p for p in expanded if len(p) == 1]
    ranks = [[multi.pop(0)] for _ in range(8)]
    rest = iter(multi + single)
    for rank in ranks:
        rank.extend((next(rest), next(rest)))
    aprime = [((rank[0][0],), rank[0][1:], *rank[1:]) for rank in ranks]
    if (len(ranks) != 8 or any(len(r) != 3 for r in ranks) or any(len(r) != 4 for r in aprime)
            or any(tuple(x for p in rank for x in p) != tuple(x for p in split for x in p)
                   for rank, split in zip(ranks, aprime))):
        raise ValueError('rank split rejected')
    return max(sum(types[i][1] for i in p) for p in packs)


def solve(types, cap, seconds=25, max_docs=3, diagnostics=None):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix
    if (not isinstance(types, tuple) or cap not in (750, 768, 800, 960, 980, 1008, 1024)
            or type(max_docs) is not int or max_docs not in (3,4) or not 0 < seconds <= 25
            or any(len(t) != 3 or any(type(v) is not int or v < 0 for v in t) or t[2] < 1 for t in types)):
        raise ValueError('input rejected')
    patterns = patterns_for(types, cap, max_docs)
    matrix = lil_matrix((len(types) + 2, len(patterns)), dtype=float)
    for j, p in enumerate(patterns):
        for i in p: matrix[i, j] += 1
        matrix[len(types), j] = 1
        matrix[len(types) + 1, j] = len(p) >= 2
    demand = [t[2] for t in types]
    lower = np.array(demand + [24, 8], dtype=float)
    upper = np.array(demand + [24, np.inf], dtype=float)
    res = milp(c=np.zeros(len(patterns)), integrality=np.ones(len(patterns)),
               bounds=Bounds(np.zeros(len(patterns)), np.full(len(patterns), 24)),
               constraints=LinearConstraint(matrix.tocsc(), lower, upper),
               options={'time_limit': seconds, 'node_limit': 100000, 'presolve': True, 'threads': 1})
    if diagnostics is not None:
        diagnostics.update({'solver_status': int(res.status) if int(res.status) in (0,1,2,3,4) else None,
                            'incumbent_returned': res.x is not None})
    if res.x is None or not np.all(np.isfinite(res.x)) or np.max(np.abs(res.x - np.rint(res.x))) > 1e-7:
        return None
    counts = [int(x) for x in np.rint(res.x)]
    return verify_solution(types, cap, patterns, counts, max_docs)


def main():
    import json
    from tools.flash_next_stage4_certificate_match import load_private_certificate
    started = time.monotonic()
    try:
        cap = int(sys.argv[1])
        max_docs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
        certificate = load_private_certificate()
        diagnostics = {}
        max_vision = solve(certificate.types, cap, max_docs=max_docs, diagnostics=diagnostics)
        result = {'cap':cap, 'max_documents':max_docs, 'status':'found' if max_vision is not None else 'unknown',
                  'elapsed_seconds':round(time.monotonic()-started,2), **diagnostics}
        if max_vision is not None:
            result['maximum_used_vision'] = max_vision
        print(json.dumps(result), flush=True)
    except BaseException:
        print(json.dumps({'status':'unknown'}), flush=True)
        return 1
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
