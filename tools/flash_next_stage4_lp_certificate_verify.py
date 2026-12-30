"""Independently verify a node-local, private exact LP-dual certificate.

No SciPy or model/data access. Inputs may reveal geometry and must remain in
an owner-only directory. Output contains only aggregate result and no weights.
"""
from collections import Counter
from itertools import combinations_with_replacement
import json
import os
from pathlib import Path
import stat
import sys


def verify_certificate(certificate, patterns):
    if type(certificate) is not dict or set(certificate) != {'schema', 'scope', 'matches_current_capture',
                                                              'types', 'scale', 'weights', 'numerator'}:
        raise ValueError('invalid certificate envelope')
    if (certificate['schema'] != 'redacted-lp-bound-v1'
            or certificate['scope'] != 'historical redacted geometry only'
            or certificate['matches_current_capture'] is not False):
        raise ValueError('invalid certificate scope')
    types, weights, scale = certificate['types'], certificate['weights'], certificate['scale']
    if (type(types) is not list or not 1 <= len(types) <= 72 or any(type(row) is not list or len(row) != 3
            or any(type(x) is not int for x in row) or not 0 < row[0] <= 2048
            or not 0 <= row[1] <= min(row[0], 730) or not 1 <= row[2] <= 72 for row in types)
            or types != sorted(types) or len({tuple(row[:2]) for row in types}) != len(types)
            or not 32 <= sum(row[2] for row in types) <= 72
            or type(scale) is not int or not 1 <= scale <= 10**12
            or type(weights) is not list or len(weights) != len(types)
            or any(type(w) is not int or not 0 <= w <= scale for w in weights)):
        raise ValueError('invalid certificate parameters')
    expected = []
    for size in (1, 2, 3):
        for pattern in combinations_with_replacement(range(len(types)), size):
            counts = Counter(pattern)
            if (sum(types[i][0] for i in pattern) <= 2048 and sum(types[i][1] for i in pattern) <= 730
                    and all(count <= types[i][2] for i, count in counts.items())):
                expected.append(list(pattern))
    if type(patterns) is not list or patterns != expected:
        raise ValueError('pattern inventory mismatch')
    if any(sum(weights[i] for i in pattern) > scale for pattern in expected):
        raise ValueError('invalid dual weights')
    numerator = sum(types[i][2] * weights[i] for i in range(len(types)))
    if type(certificate['numerator']) is not int or certificate['numerator'] != numerator or numerator <= 24 * scale:
        raise ValueError('bound is not strictly above 24')
    return {'status': 'PASS', 'occurrence_count': sum(row[2] for row in types),
            'geometry_type_count': len(types), 'pattern_count': len(expected),
            'bound_numerator': numerator, 'bound_denominator': scale, 'proved_at_least_bins': 25,
            'matches_current_capture': 'NOT_VERIFIED'}


def main():
    try:
        root = Path(sys.argv[1])
        if not root.is_absolute() or root.parent != Path('/tmp'):
            raise ValueError('unsafe private directory')
        directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            info = os.fstat(directory)
            if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
                raise ValueError('unsafe private directory')
            inputs = []
            for name in ('certificate.json', 'patterns.json'):
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=directory)
                try:
                    info = os.fstat(fd)
                    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o600:
                        raise ValueError('unsafe private file')
                    with os.fdopen(fd, 'r') as stream:
                        fd = None
                        inputs.append(json.load(stream))
                finally:
                    if fd is not None:
                        os.close(fd)
            result = verify_certificate(*inputs)
        finally:
            os.close(directory)
    except BaseException:
        result = {'status': 'INCOMPLETE', 'code': 'certificate_rejected', 'matches_current_capture': 'NOT_VERIFIED'}
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
