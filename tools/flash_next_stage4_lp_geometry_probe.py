"""Check historical redacted geometry with an exact LP-dual certificate."""
import json
import os
import struct
import sys
import time


def _run():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU only')
    raw = sys.stdin.buffer.read(4096)
    if not raw.startswith(b'FGP1'):
        raise ValueError('invalid input')
    from tools.flash_next_stage4_lp_bound import solve_lp_lower_bound
    cursor, geometries = 4, []
    for _ in range(32):
        if cursor >= len(raw):
            raise ValueError('missing pack')
        count = raw[cursor]; cursor += 1
        if not 1 <= count <= 72 or cursor + 4 * count > len(raw):
            raise ValueError('invalid pack')
        length_sum = 0
        for _ in range(count):
            length, vision = struct.unpack_from('!HH', raw, cursor); cursor += 4
            if not 0 < length <= 2048 or not 0 <= vision <= min(length, 730):
                raise ValueError('invalid geometry')
            geometries.append((length, vision)); length_sum += length
        if length_sum > 2048:
            raise ValueError('invalid original pack')
    if cursor != len(raw) or len(geometries) != 63 or len(set(geometries)) != 23:
        raise ValueError('unexpected historical inventory')
    started = time.monotonic()
    result = solve_lp_lower_bound(geometries, max_seconds=20)
    return {'status': result.status, 'scope': 'historical redacted geometry only',
            'occurrence_count': 63, 'geometry_type_count': 23, 'pattern_count': result.pattern_count,
            'bound_numerator': result.numerator, 'bound_denominator': result.denominator,
            'certificate_verified_with_integer_arithmetic': True,
            'matches_current_capture': 'NOT_VERIFIED', 'elapsed_seconds': round(time.monotonic() - started, 3),
            'gpu_used': False, 'model_weights_loaded': False, 'mfu': None}


def main():
    try:
        result = _run()
    except BaseException as exc:
        code = getattr(exc, 'code', None)
        allowed = {'solver_unavailable', 'candidate_budget', 'solver_timeout_or_unproven', 'solver_failure',
                   'invalid_solution', 'solver_configuration', 'solver_child_uninterruptible', 'solver_version_mismatch'}
        result = {'status': 'UNKNOWN', 'scope': 'historical redacted geometry only',
                  'code': code if type(code) is str and code in allowed else 'probe_rejected',
                  'matches_current_capture': 'NOT_VERIFIED', 'gpu_used': False,
                  'model_weights_loaded': False, 'mfu': None}
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
    return 0 if result.get('certificate_verified_with_integer_arithmetic') is True else 1


if __name__ == '__main__':
    raise SystemExit(main())
