"""Audit a completed OMP8/OMP16 WORLD2 optimizer contract; no launches."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re

EXPECTED_MANIFEST='6a80d2d38112c6e2a49e340c5872e1ada8f2c3d0192a98c444f59fadf692fd4a'


def read_json(path):
    value=json.loads(path.read_text())
    if not isinstance(value,dict):raise ValueError(f'{path.name}: expected object')
    return value


def audit(path):
    root=Path(path);errors=[];guard=pre=post=None;reports=[]
    for name in ('guard-result.json','source-preflight.json','source-postflight.json'):
        try:
            value=read_json(root/name)
            if name=='guard-result.json':guard=value
            elif name=='source-preflight.json':pre=value
            else:post=value
        except (OSError,ValueError,json.JSONDecodeError) as exc:
            errors.append(f'{name}: {type(exc).__name__}: {exc}')
    if guard is not None:
        rescue=guard.get('rescue') or {}
        if (not isinstance(rescue,dict) or guard.get('rank_exit_codes')!=[0,0]
                or guard.get('incidents')!=[] or rescue.get('tree_empty_echild') is not True
                or rescue.get('observer_alive_before_stop') is not True or rescue.get('errors')!=[]
                or rescue.get('rescued')!=[] or rescue.get('timed_out') is not False):
            errors.append('guard exit, incident, observer or cleanup did not pass')
    for name,entry in (('preflight',pre),('postflight',post)):
        if entry is not None:
            source=entry.get('source');runtime=entry.get('runtime')
            if (not isinstance(source,dict) or source.get('manifest_sha256')!=EXPECTED_MANIFEST
                    or source.get('entries')!=285 or not isinstance(runtime,dict)
                    or runtime.get('model_config_sha256')!='889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b'
                    or runtime.get('megatron_revision')!='5c5da125f91bad5503894347972bfd876f38e60d'):
                errors.append(f'{name} source or runtime identity mismatch')
    for rank in (0,1):
        try:
            report=read_json(root/f'omp-mfsdp2-rank-{rank}.json');reports.append(report)
            if (report.get('rank')!=rank or report.get('world')!=2
                    or report.get('omp_threads_compared')!=[8,16]
                    or report.get('actual_thread_events')!=[[8,8],[16,16]]*3
                    or report.get('candidate_bucket_bytes')!=8*1024*1024):
                errors.append(f'rank {rank} identity, configuration, or actual threads mismatch')
            modes=report.get('adamw_group_modes')
            if (not isinstance(modes,list) or not modes
                    or any(not isinstance(x,dict) or x.get('fused') is not True for x in modes)):
                errors.append(f'rank {rank} fused AdamW mode not established')
            steps=report.get('steps')
            if not isinstance(steps,list) or len(steps)!=3:
                errors.append(f'rank {rank} does not have 3 completed steps')
                continue
            table_hash=None
            for i,step in enumerate(steps,1):
                if not isinstance(step,dict):
                    errors.append(f'rank {rank} step {i} malformed');continue
                digest=step.get('frozen_sha256');loss=step.get('loss');norm=step.get('grad_norm')
                if (step.get('step')!=i or step.get('all_gradients_weights_master_m_v_step_match') is not True
                        or type(step.get('gradient_shards')) is not int or step['gradient_shards']<=0
                        or type(step.get('compared_shards')) is not int or step['compared_shards']<=0
                        or type(loss) not in (int,float) or not math.isfinite(loss)
                        or type(norm) not in (int,float) or not math.isfinite(norm)
                        or not isinstance(digest,str) or re.fullmatch('[0-9a-f]{64}',digest) is None
                        or (table_hash is not None and digest!=table_hash)):
                    errors.append(f'rank {rank} step {i} contract or frozen-table check failed')
                table_hash=digest
        except (OSError,ValueError,TypeError,KeyError,json.JSONDecodeError) as exc:
            errors.append(f'rank {rank} report: {type(exc).__name__}: {exc}')
    namespace_status='NOT_RECORDED'
    try:namespace_status=read_json(root/'namespace-status.json').get('status','MALFORMED')
    except (OSError,ValueError,json.JSONDecodeError):pass
    return {'status':'PASS' if not errors else 'INCOMPLETE_OR_FAILED','errors':errors,
            'nvml_pid_namespace_mapping':namespace_status,
            'scope':'same-gradient WORLD2 tiny MFSDP optimizer contract; not independent forward/backward, GA4, 16-GPU training, or MFU',
            'rank_reports':len(reports)}


def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args()
    result=audit(a.output);print(json.dumps(result,indent=2,allow_nan=False))
    return 0 if result['status']=='PASS' else 1


if __name__=='__main__':raise SystemExit(main())
