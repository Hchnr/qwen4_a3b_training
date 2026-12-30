"""Read de-identified pack geometry from stdin, report aggregate status only.

The input is private despite de-identification. It stays in memory; no
per-sample geometry, identity, fingerprint, source path or raw error is logged.
"""
from collections import Counter
import json
import os
import struct
import sys
import time


def _run():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU-only probe required')
    raw = sys.stdin.buffer.read(4096)
    if not raw.startswith(b'FGP1'):
        raise ValueError('invalid aggregate probe input')
    from qwen_sft.data.loader import Candidate, Delivered
    from tools.flash_next_stage4_fresh_plan import audit_fresh_node
    from tools.flash_next_stage4_aggregated_milp_plan import solve_aggregated_node_milp
    cursor, records, geometries = 4, [], []
    for rank in range(8):
        for slot in range(4):
            if cursor >= len(raw):
                raise ValueError('missing source pack')
            count = raw[cursor]; cursor += 1
            if not 1 <= count <= 72 or cursor + 4 * count > len(raw):
                raise ValueError('invalid source pack')
            samples = []
            for ordinal in range(count):
                length, vision = struct.unpack_from('!HH', raw, cursor); cursor += 4
                if not 0 < length <= 2048 or not 0 <= vision <= min(length, 730):
                    raise ValueError('invalid document geometry')
                geometries.append((length, vision))
                candidate = Candidate(slot * 100 + ordinal, 0, 0, 0, 0, ordinal, 0)
                samples.append(Delivered(rank, candidate, 'synthetic-deidentified', 0,
                    {'sequence_length': length, 'vision_tokens': vision, 'supervised_tokens': 1}, (), 0))
            length = sum(item.trace['sequence_length'] for item in samples)
            vision = sum(item.trace['vision_tokens'] for item in samples)
            if length > 2048:
                raise ValueError('original source pack exceeds context')
            records.append(Delivered(rank, Candidate(slot, 0, 0, 0, 0, slot, 0), 'synthetic-deidentified', 0,
                {'sequence_length': length, 'vision_tokens': vision, 'supervised_tokens': len(samples),
                 'physical_sequence_length': 2048, 'padding_tokens': 2048 - length}, (), 0, tuple(samples)))
    if cursor != len(raw) or len(geometries) != 63 or len(set(geometries)) != 23:
        raise ValueError('historical aggregate inventory differs')
    started = time.monotonic()
    plan = solve_aggregated_node_milp(tuple(records), node=0, iteration=1, max_seconds=20)
    if not audit_fresh_node(plan):
        raise ValueError('independent plan audit failed')
    return {'status': 'PASS', 'scope': 'historical redacted geometry only',
            'occurrence_count': 63, 'geometry_type_count': 23, 'source_packs': 32,
            'candidate_packs': 24, 'independent_occurrence_audit': True,
            'matches_current_capture': 'NOT_VERIFIED', 'elapsed_seconds': round(time.monotonic() - started, 3),
            'gpu_used': False, 'model_weights_loaded': False, 'mfu': None}


def main():
    try:
        result = _run()
    except BaseException as exc:
        code = getattr(exc, 'code', None)
        allowed = {'solver_unavailable', 'candidate_budget', 'solver_timeout_or_unproven', 'solver_failure',
                   'invalid_solution', 'solver_configuration', 'solver_child_uninterruptible',
                   'solver_version_mismatch', 'geometry_infeasible'}
        result = {'status': 'INCOMPLETE', 'scope': 'historical redacted geometry only',
                  'code': code if type(code) is str and code in allowed else 'probe_rejected',
                  'matches_current_capture': 'NOT_VERIFIED', 'gpu_used': False,
                  'model_weights_loaded': False, 'mfu': None}
        status = getattr(exc, 'solver_status', None)
        incumbent = getattr(exc, 'integer_incumbent', None)
        phase = getattr(exc, 'solver_phase', 'not_available')
        result['solver_status'] = status if type(status) is int and status in range(5) else None
        result['integer_incumbent'] = incumbent if type(incumbent) is bool else None
        result['solver_phase'] = phase if phase in {'solve_result', 'solve_exception', 'candidate_enumeration', 'matrix_construction',
            'input_validation', 'solver_import', 'integer_validation', 'wall_timeout', 'not_available'} else 'not_available'
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
