"""Preregistered exploratory screening of full-model parity, not equivalence proof.

No GPU use. Separate commands ensure the holdout and candidate cannot influence
calibration. Inputs must be complete raw snapshots made by full_model_parity.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_full_model_parity as cmp

POLICY = {
    "version": 1, "rms_rel_cap": 0.01, "max_rel_cap": 0.10,
    "float32_floor_rel": 2**-16, "bf16_floor_rel": 2**-8,
    "absolute_floor": 1e-12, "calibration_multiplier": 2.0,
    "max_floor_multiplier": 8.0, "loss_relative_cap": 1e-3,
    "grad_norm_relative_cap": 0.05, "scalar_absolute_floor": 1e-6,
    "update_rel_cap": 0.01, "steps": 3, "world_size": 8,
}


def digest_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def write_new(path, obj):
    path = Path(path)
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(root, run):
    """Bind all manifest bytes and run metadata; raw payload integrity checked by _index."""
    root, run = Path(root).resolve(strict=True), Path(run).resolve(strict=True)
    names = ['initial-weights'] + [f'step-{i:03d}-{k}' for i in range(1, 4)
                                   for k in ('grad', 'weights', 'optimizer')]
    records = {}
    for rank in range(8):
        r = root / f'rank-{rank:05d}'
        for name in ['complete'] + names:
            p = r / f'{name}.json'
            records[str(p.relative_to(root))] = file_digest(p)
        p = run / 'trace' / f'dp_rank_{rank:05d}.jsonl'
        records[f'trace/{p.name}'] = file_digest(p)
    for p in (run / 'run_config.json', run.parent / 'exit', run.parent / 'integrity.json'):
        records[str(p)] = file_digest(p)
    return dict(root=str(root), run=str(run), files=records, digest=digest_json(records))


def assert_identity(actual, registered):
    if actual != registered:
        raise ValueError('Snapshot, traces, identity or paths changed after calibration')


def metric_arrays(groups, converters, total):
    """Read aligned global shards; converters specify (source indexes, dtype/reconstruct)."""
    idx = [0] * len(groups)
    pos = 0
    with ExitStack() as stack:
        streams = {}
        while pos < total:
            for i, group in enumerate(groups):
                while idx[i] < len(group) and group[idx[i]]['end'] <= pos:
                    idx[i] += 1
            if any(idx[i] == len(g) or g[idx[i]]['start'] > pos for i, g in enumerate(groups)):
                raise ValueError('Missing aligned shard segment')
            count = min(cmp._CHUNK, total-pos, *(g[idx[i]]['end']-pos for i,g in enumerate(groups)))
            raw = [cmp._read(g[idx[i]], pos, count, streams, stack) for i,g in enumerate(groups)]
            vals = []
            for ids, dtype in converters:
                vals.append(cmp._master(raw[ids[0]], raw[ids[1]]) if dtype == 'master'
                            else cmp._float(raw[ids[0]], dtype))
            if any(not np.isfinite(x).all() for x in vals):
                raise ValueError('Nonfinite model, grad, optimizer or update value')
            yield vals
            pos += count


def tensor_metrics(a, b, *, aw=None, bw=None, initial=None, initial_weight=None):
    """RMS/max difference and reference scale, plus optional reference update scale."""
    ea, eb = a[0]['entry'], b[0]['entry']
    if ea['global_shape'] != eb['global_shape'] or ea['dtype'] != eb['dtype']:
        raise ValueError('Shape or dtype mismatch')
    total = math.prod(ea['global_shape'])
    if total == 0:
        raise ValueError('Empty global tensor')
    master = ea['dtype'] == 'torch.int16'
    groups, converters = [], []
    def add(pieces, *, weight=None):
        if not pieces or pieces[0]['entry']['global_shape'] != ea['global_shape']:
            raise ValueError('Missing or inconsistent initial/master shape')
        if weight is not None:
            if pieces[0]['entry']['dtype'] != 'torch.int16' or weight[0]['entry']['dtype'] != 'torch.bfloat16':
                raise ValueError('Invalid master representation')
            hi, lo = len(groups), len(groups)+1
            groups.extend((weight, pieces)); converters.append(((hi, lo), 'master'))
        else:
            i = len(groups); groups.append(pieces)
            converters.append(((i,), pieces[0]['entry']['dtype']))
    if master:
        if aw is None or bw is None:
            raise ValueError('Missing BF16 weights for FP32 master reconstruction')
        add(a, weight=aw); add(b, weight=bw)
    else:
        add(a); add(b)
    if initial is not None:
        add(initial, weight=initial_weight)
    ref_sq=diff_sq=update_sq=maximum=0.0
    for vals in metric_arrays(groups, converters, total):
        x, y = vals[:2]
        d = np.abs(x-y)
        ref_sq += float(np.dot(x,x)); diff_sq += float(np.dot(d,d))
        maximum = max(maximum, float(d.max()))
        if initial is not None:
            u = x-vals[2]; update_sq += float(np.dot(u,u))
    out = dict(reference_rms=math.sqrt(ref_sq/total), difference_rms=math.sqrt(diff_sq/total),
               max_abs=maximum, numel=total, dtype=ea['dtype'], shape=ea['global_shape'],
               reconstructed_fp32_master=master)
    if initial is not None:
        out['reference_update_rms'] = math.sqrt(update_sq/total)
    return out


def threshold(m, stage, name=''):
    dtype = m['dtype']
    if dtype not in ('torch.float32', 'torch.bfloat16', 'torch.int16'):
        raise ValueError(f'Unsupported numerical policy dtype: {dtype}')
    scale = max(m['reference_rms'], POLICY['absolute_floor'])
    floor = max(POLICY['absolute_floor'], scale * (POLICY['bf16_floor_rel'] if dtype == 'torch.bfloat16'
                                                 else POLICY['float32_floor_rel']))
    rms = min(2*m['difference_rms'] + floor, POLICY['rms_rel_cap']*scale + floor)
    mx = min(2*m['max_abs'] + 8*floor, POLICY['max_rel_cap']*scale + 8*floor)
    result = dict(rms=rms, max_abs=mx, reference_rms=m['reference_rms'], floor=floor,
                  dtype=dtype, shape=m['shape'], numel=m['numel'])
    if 'reference_update_rms' in m:
        result['update_rms'] = POLICY['update_rel_cap'] * max(m['reference_update_rms'], floor)
    if stage == 'initial-weights':
        result['rms'] = result['max_abs'] = 0.0
    if stage == 'step-001-weights' or (stage == 'step-001-optimizer' and name.endswith('::master_param')):
        result['rms'] = result['max_abs'] = 0.0
    return result


def check_metric(m, t):
    if (m['shape'], m['dtype'], m['numel']) != (t['shape'], t['dtype'], t['numel']):
        raise ValueError('Tensor identity mismatch')
    failures=[]
    for key, value in [('rms',m['difference_rms']), ('max_abs',m['max_abs'])]:
        if value > t[key]: failures.append(key)
    if 'update_rms' in t and m['difference_rms'] > t['update_rms']:
        failures.append('update_rms')
    return failures


def scalar_thresholds(rows):
    result={}
    for x in rows:
        key=f"{x['rank']}:{x['slot']}:{x['field']}"
        cap=POLICY['grad_norm_relative_cap'] if x['field']=='grad_norm' else POLICY['loss_relative_cap']
        f=POLICY['scalar_absolute_floor']; scale=max(abs(x['reference']),1e-8)
        result[key]=min(2*x['absolute_difference']+f, cap*scale+f)
    if len(result) != len(rows): raise ValueError('Duplicate scalar trace')
    return result


def check_scalars(rows, thresholds):
    seen=set(); failures=[]
    for x in rows:
        key=f"{x['rank']}:{x['slot']}:{x['field']}"; seen.add(key)
        if key not in thresholds: raise ValueError('Missing scalar threshold')
        if x['absolute_difference'] > thresholds[key]: failures.append(key)
    if seen != set(thresholds): raise ValueError('Incomplete scalar trace coverage')
    return failures


def _lr_zero(run):
    for rank in range(8):
        rows=[json.loads(x) for x in (Path(run)/'trace'/f'dp_rank_{rank:05d}.jsonl').read_text().splitlines()]
        if len(rows) != 9 or any(float(row['lr']) != 0.0 for row in rows[:3]):
            raise ValueError('Three-step policy requires step 1 LR=0 on every rank')


def compare_pair(reference, candidate, run_a, run_b, comparison, *, emit):
    """Visit all global parameters/states; callbacks see one metric at a time."""
    provenance = cmp.compare_run_configs(run_a, run_b, comparison=comparison)
    trace = cmp.compare_traces(run_a, run_b, steps=3, atol=0, rtol=0)
    _lr_zero(run_a); _lr_zero(run_b)
    cache={}
    def index(root, stage):
        key=(str(root),stage)
        if key not in cache: cache[key]=cmp._index(Path(root),stage,3,8)
        return cache[key]
    ini_a, _ = index(reference, 'initial-weights'); ini_b, _ = index(candidate, 'initial-weights')
    names=set(ini_a)
    if not names or names != set(ini_b): raise ValueError('Initial parameter coverage mismatch')
    first_w_a, _ = index(reference, 'step-001-weights')
    first_opt_a, _ = index(reference, 'step-001-optimizer')
    stages=['initial-weights']+[f'step-{i:03d}-{s}' for i in range(1,4) for s in ('grad','weights','optimizer')]
    count=0
    for stage in stages:
        a,ma=index(reference,stage); b,mb=index(candidate,stage)
        if a.keys()!=b.keys() or ma!=mb:
            raise ValueError(f'Tensor or optimizer metadata mismatch: {stage}')
        if stage.endswith(('grad','weights')) and set(a)!=names:
            raise ValueError(f'Missing or unexpected model tensors: {stage}')
        if stage.endswith('optimizer'):
            required={f'{name}::{state}' for name in names for state in ('exp_avg','exp_avg_sq','master_param')}
            if set(a)!=required: raise ValueError('Incomplete or extra optimizer states')
        weights_a,weights_b=(index(reference,stage.replace('optimizer','weights'))[0],
                             index(candidate,stage.replace('optimizer','weights'))[0]) if stage.endswith('optimizer') else (None,None)
        for name in sorted(a):
            kwargs={}
            if stage.endswith('optimizer') and name.endswith('::master_param') and a[name][0]['entry']['dtype']=='torch.int16':
                base=name.removesuffix('::master_param')
                kwargs.update(aw=weights_a[base],bw=weights_b[base])
                if stage != 'step-001-optimizer':
                    kwargs.update(initial=first_opt_a[name],initial_weight=first_w_a[base])
            elif stage.endswith('weights') and stage != 'initial-weights':
                kwargs['initial']=ini_a[name]
            elif stage.endswith('optimizer') and name.endswith('::master_param'):
                if stage != 'step-001-optimizer': kwargs['initial']=first_opt_a[name]
            m=tensor_metrics(a[name],b[name],**kwargs)
            if stage=='step-001-weights' and m.get('reference_update_rms') != 0:
                raise ValueError('LR0 reference weights changed during first step')
            if stage=='step-001-weights': m.pop('reference_update_rms',None)
            emit(stage,name,m)
            count+=1
    return dict(provenance=provenance, traces=trace['values'], tensors=count)


def evaluate_pair(a,b,run_a,run_b,comparison,limits=None):
    metrics={}; failures=[]
    def emit(stage,name,m):
        key=stage+'\0'+name
        if key in metrics: raise ValueError('Duplicate tensor')
        metrics[key]=m
        if limits is not None:
            if key not in limits: raise ValueError('Tensor absent from frozen calibration')
            failed=check_metric(m,limits[key])
            if failed: failures.append(dict(stage=stage,name=name,failed=failed,metrics=m,limits=limits[key]))
    info=compare_pair(a,b,run_a,run_b,comparison,emit=emit)
    if limits is not None and set(metrics)!=set(limits): raise ValueError('Frozen tensor coverage mismatch')
    return metrics, failures, info


def verified(path, kind):
    data=json.loads(Path(path).read_text())
    if data.get('kind') != kind or data.get('policy') != POLICY or data.get('sha256') != digest_json({k:v for k,v in data.items() if k!='sha256'}):
        raise ValueError(f'Invalid or edited {kind} artifact')
    return data


def seal(obj):
    obj['sha256']=digest_json(obj)
    return obj


def source_identity():
    return {'policy_sha256': file_digest(__file__), 'comparator_sha256': file_digest(cmp.__file__),
            'numpy_version': np.__version__, 'python_version': sys.version}


def calibration(args):
    a=identity(args.reference,args.reference_run); b=identity(args.baseline,args.baseline_run)
    if a['digest']==b['digest']: raise ValueError('Calibration requires independent snapshot identities')
    metrics,_,info=evaluate_pair(a['root'],b['root'],a['run'],b['run'],'repeat')
    limits={k:threshold(m,*k.split('\0',1)) for k,m in metrics.items()}
    scalar_limits=scalar_thresholds(info['traces'])
    # A/B must itself meet the independent engineering cap.
    failures=[k for k,m in metrics.items() if check_metric(m,limits[k])]
    scalar_fail=check_scalars(info['traces'],scalar_limits)
    status='CALIBRATED' if not failures and not scalar_fail else 'INCONCLUSIVE'
    write_new(args.out,seal(dict(kind='calibration',policy=POLICY,status=status,
                                reference=a,baseline=b,tensor_thresholds=limits,
                                scalar_thresholds=scalar_limits,baseline_failures=failures,source=source_identity(),
                                baseline_metrics=metrics,baseline_scalars=info['traces'],
                                baseline_scalar_failures=scalar_fail,provenance=info['provenance'])))
    print(status, 'tensors',len(limits),'baseline_failures',len(failures),'scalar_failures',len(scalar_fail))


def holdout(args):
    cal=verified(args.calibration,'calibration')
    if cal.get('source') != source_identity(): raise ValueError('Screening or comparator source changed since registration')
    if cal['status']!='CALIBRATED': raise ValueError('Calibration is inconclusive; candidate is barred')
    a,b=cal['reference'],cal['baseline']
    assert_identity(identity(a['root'],a['run']),a); assert_identity(identity(b['root'],b['run']),b)
    c=identity(args.holdout,args.holdout_run)
    if c['digest'] in (a['digest'],b['digest']): raise ValueError('Holdout must be independent')
    all_fail=[]; scalar_fail=[]; compared={}
    for ref in (a,b):
        metrics,fail,info=evaluate_pair(ref['root'],c['root'],ref['run'],c['run'],'repeat',cal['tensor_thresholds'])
        compared[ref['root']]={'metrics':metrics,'scalars':info['traces']}
        all_fail.extend(dict(reference=ref['root'],**x) for x in fail)
        scalar_fail.extend(dict(reference=ref['root'],key=x) for x in check_scalars(info['traces'],cal['scalar_thresholds']))
    status='VALIDATED' if not all_fail and not scalar_fail else 'INCONCLUSIVE'
    write_new(args.out,seal(dict(kind='holdout',policy=POLICY,status=status,calibration_sha256=cal['sha256'],
                                reference=a,baseline=b,holdout=c,failures=all_fail,scalar_failures=scalar_fail,
                                comparisons=compared)))
    print(status,'tensor_failures',len(all_fail),'scalar_failures',len(scalar_fail))


def candidate(args):
    cal=verified(args.calibration,'calibration'); held=verified(args.holdout,'holdout')
    if cal.get('source') != source_identity(): raise ValueError('Screening or comparator source changed since registration')
    if cal['status']!='CALIBRATED' or held['status']!='VALIDATED' or held['calibration_sha256']!=cal['sha256']:
        raise ValueError('Candidate barred: frozen calibration or independent holdout not validated')
    for obj in (cal['reference'],cal['baseline'],held['holdout']):
        assert_identity(identity(obj['root'],obj['run']),obj)
    c=identity(args.candidate,args.candidate_run)
    if c['digest'] in (cal['reference']['digest'],cal['baseline']['digest'],held['holdout']['digest']):
        raise ValueError('Candidate must be independent')
    a=cal['reference']
    metrics,fail,info=evaluate_pair(a['root'],c['root'],a['run'],c['run'],'mixed',cal['tensor_thresholds'])
    scalar_fail=check_scalars(info['traces'],cal['scalar_thresholds'])
    status='SCREEN_PASS' if not fail and not scalar_fail else 'MISMATCH'
    write_new(args.out,seal(dict(kind='candidate',policy=POLICY,status=status,calibration_sha256=cal['sha256'],
                                holdout_sha256=held['sha256'],reference=a,candidate=c,failures=fail,scalar_failures=scalar_fail,
                                metrics=metrics,scalars=info['traces'])))
    print(status,'tensor_failures',len(fail),'scalar_failures',len(scalar_fail))


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('calibrate')
    for flag in ('reference','reference-run','baseline','baseline-run','out'): q.add_argument('--'+flag,required=True)
    q.set_defaults(fn=calibration)
    q=sub.add_parser('holdout')
    for flag in ('calibration','holdout','holdout-run','out'): q.add_argument('--'+flag,required=True)
    q.set_defaults(fn=holdout)
    q=sub.add_parser('candidate')
    for flag in ('calibration','holdout','candidate','candidate-run','out'): q.add_argument('--'+flag,required=True)
    q.set_defaults(fn=candidate)
    args=p.parse_args()
    try:
        args.fn(args)
    except Exception as exc:
        # Preserve a fail-closed, inspectable result on malformed data or I/O failure.
        # Never replace an existing successful or failed artifact.
        if not Path(args.out).exists():
            write_new(args.out,seal(dict(kind=args.command,policy=POLICY,status='INCONCLUSIVE',
                                         error_type=type(exc).__name__,error=str(exc),source=source_identity())))
        raise


if __name__=='__main__': main()
