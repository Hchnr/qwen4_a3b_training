"""Strict first-pass gate for 2K synthetic BF16 MFSDP static-compile arms.

The existing comparator owns the original bitwise criteria. This wrapper adds
an explicit mode/graph gate and never weakens or replaces its result.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def validate_modes(directories):
    results = []
    for arm, path in directories.items():
        expected = arm.startswith('b')
        for rank in (0, 1):
            data = json.loads((path / f'rank-{rank}.json').read_text())
            actual = data['static_compile_enabled']
            if type(actual) is not bool or actual != expected:
                raise ValueError(f'{arm} rank {rank}: incorrect compile mode')
            if data['qsa_precast_teacher'] is not False:
                raise ValueError(f'{arm} rank {rank}: unrelated QSA candidate enabled')
            if data['static_moe_boundary'] is not True:
                raise ValueError(f'{arm} rank {rank}: metadata boundary missing')
            if expected and (data['static_compile_dynamic'] is not False
                             or data['static_compile_fullgraph'] is not False
                             or type(data['dynamo_unique_graphs']) is not int
                             or data['dynamo_unique_graphs'] < 1):
                raise ValueError(f'{arm} rank {rank}: no observed static graph')
            results.append({'arm': arm, 'rank': rank, 'compiled': actual,
                            'unique_graphs': data['dynamo_unique_graphs']})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arm in ('a1', 'a2', 'b1', 'b2'):
        parser.add_argument(arm, type=Path)
    parser.add_argument('--comparator', type=Path,
                        default=Path(__file__).with_name('flash_qsa_teacher_compare_2k.py'))
    args = parser.parse_args()
    directories = {arm: getattr(args, arm) for arm in ('a1', 'a2', 'b1', 'b2')}
    mode_rows = validate_modes(directories)
    result = subprocess.run([sys.executable, str(args.comparator), *(str(x) for x in directories.values())],
                            capture_output=True, text=True, check=False)
    try:
        comparison = json.loads(result.stdout)
    except (ValueError, TypeError):
        # Preserve the comparator failure rather than reporting a misleading
        # numerical failure when its output is missing or malformed.
        comparison = {'error': 'invalid_comparator_output',
                      'stderr': result.stderr[-4096:]}
    passed = (result.returncode == 0 and comparison.get('repeat_aa_bb_pass') is True
              and comparison.get('strict_ab_bitwise_pass') is True)
    print(json.dumps({'status': 'PASS' if passed else 'FAIL', 'mode_checks': mode_rows,
                      'comparison_exit': result.returncode, 'comparison': comparison,
                      'scope': 'one cold synthetic 2K BF16 MFSDP2 EP1/DP2 step',
                      'limitations': ['graph counters are global and observer may cause graph breaks',
                                      'no graph reuse, optimizer, EP8, real data, or MFU']}, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
