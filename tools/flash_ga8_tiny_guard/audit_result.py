"""Summarize a completed GA8 matched-scale WORLD2 run; never launches work."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re

EXPECTED_MANIFEST = '953ed1acf10cf094c391ce0c1aacb720bce76aae8bed717581f3fdf1ae30c5cb'
REQUIRED = ('vision','mtp_indexer','mtp','ple_non_table','trunk_indexer',
            'experts','output_head','input_embedding')


def read_json(path):
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f'{path.name}: expected object')
    return value


def audit(path):
    root = Path(path)
    errors = []
    guard = pre = post = None
    reports = []
    for name in ('guard-result.json', 'source-preflight.json', 'source-postflight.json'):
        try:
            value = read_json(root/name)
            if name == 'guard-result.json': guard = value
            elif name == 'source-preflight.json': pre = value
            else: post = value
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f'{name}: {type(exc).__name__}: {exc}')
    if guard is not None:
        rescue = guard.get('rescue') or {}
        if (not isinstance(rescue,dict) or guard.get('rank_exit_codes') != [0,0] or guard.get('incidents') != []
                or rescue.get('tree_empty_echild') is not True
                or rescue.get('observer_alive_before_stop') is not True
                or rescue.get('errors') != [] or rescue.get('rescued') != []
                or rescue.get('timed_out') is not False):
            errors.append('guard exit, incident, observer, or cleanup did not pass')
    for name, entry in (('preflight',pre),('postflight',post)):
        if entry is not None:
            source=entry.get('source'); runtime=entry.get('runtime')
            if (not isinstance(source,dict) or source.get('manifest_sha256') != EXPECTED_MANIFEST
                    or source.get('entries') != 266 or not isinstance(runtime,dict)
                    or runtime.get('model_config_sha256') != '889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b'
                    or runtime.get('megatron_revision') != '5c5da125f91bad5503894347972bfd876f38e60d'):
                errors.append(f'{name} source or runtime identity mismatch')
    for rank in (0,1):
        try:
            report = read_json(root/f'ga8-rank{rank}.json')
            reports.append(report)
            if (report.get('rank') != rank or report.get('world') != 2 or report.get('ga') != 8
                    or report.get('finite') is not True
                    or report.get('candidate_optimizer_success') is not True
                    or report.get('reference_optimizer_success') is not True
                    or not isinstance(report.get('frozen_before'),str)
                    or re.fullmatch('[0-9a-f]{64}',report['frozen_before']) is None
                    or report.get('frozen_before') != report.get('frozen_after')):
                errors.append(f'rank {rank} identity, finite, optimizer or frozen-table check failed')
            if report.get('limits') != {'gradient_relative_l2':0.05,
                    'gradient_max_absolute':'max(1e-7, 0.05*ref_max)', 'master_max_absolute':0.0021}:
                errors.append(f'rank {rank} tolerance declaration mismatch')
            counts = report.get('global_counts')
            if (not isinstance(counts,list) or len(counts) != 15 or counts[0] != 1264
                    or any(type(c) is not int or c <= 0 for c in counts)):
                errors.append(f'rank {rank} global loss counts invalid')
            coverage = report.get('coverage')
            if (not isinstance(coverage,list) or len(coverage) != len(REQUIRED)
                    or report.get('coverage_groups') != list(REQUIRED)
                    or any(not isinstance(row,list) or len(row)!=2 or any(type(x) is not int or x<=0 for x in row) for row in coverage)):
                errors.append(f'rank {rank} parameter group coverage invalid')
            indexers = report.get('qsa_indexer_nonzero_across_ranks')
            if (not isinstance(indexers,list) or len(indexers)!=13
                    or any(type(x) is not int or x<=0 for x in indexers)):
                errors.append(f'rank {rank} QSA indexer coverage invalid')
            for group,g in report['gradients'].items():
                relative = float(g['relative_l2']); maximum = float(g['max_abs']); reference = float(g['ref_max'])
                expected = math.sqrt(float(g['diff_sq'])/max(float(g['ref_sq']),1e-60))
                if (not all(math.isfinite(x) and x>=0 for x in (relative,maximum,reference,expected))
                        or not math.isclose(relative,expected,rel_tol=1e-7,abs_tol=1e-12)
                        or relative>0.05 or maximum>max(1e-7,0.05*reference)):
                    errors.append(f'rank {rank} gradient threshold failed: {group}')
            for group,g in report['updates'].items():
                maximum=float(g['master_max_abs'])
                if not math.isfinite(maximum) or maximum<0 or maximum>0.0021:
                    errors.append(f'rank {rank} master update threshold failed: {group}')
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            errors.append(f'rank {rank} report: {type(exc).__name__}: {exc}')
    if len(reports)==2 and reports[0].get('global_counts') != reports[1].get('global_counts'):
        errors.append('global counts differ across ranks')
    if len(reports)==2:
        for kind in ('gradients','updates'):
            groups = set().union(*(set(r.get(kind,{})) for r in reports))
            if not set(REQUIRED).issubset(groups):
                errors.append(f'{kind} group reports are incomplete')
    namespace_status='NOT_RECORDED'
    try:
        namespace_status=read_json(root/'namespace-status.json').get('status','MALFORMED')
    except (OSError,ValueError,json.JSONDecodeError):
        pass
    return {'status':'PASS' if not errors else 'INCOMPLETE_OR_FAILED', 'errors':errors,
            'nvml_pid_namespace_mapping':namespace_status,
            'scope':'matched-scale WORLD2 tiny proxy; not FP64 gradient, 16-GPU training or MFU',
            'expert_relative_l2':[r.get('gradients',{}).get('experts',{}).get('relative_l2') for r in reports]}


def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args()
    result=audit(a.output);print(json.dumps(result,indent=2,allow_nan=False))
    return 0 if result['status']=='PASS' else 1


if __name__=='__main__':
    raise SystemExit(main())
