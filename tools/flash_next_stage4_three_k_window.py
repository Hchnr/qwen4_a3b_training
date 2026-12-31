"""Private trace-based 3K window estimate; does not certify model or run.

Only aggregated counts, measured rank-boundary times and dominant FLOPs are
returned. Missing ranks, actual QSA backend, geometry or clocks fail closed.
Caller must separately authenticate collected files and model/checkpoint pins.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

from qwen_sft.megatron.flash_next.mfu import estimate
from qwen_sft.megatron.flash_next.mfu_runtime import runtime_to_trace_audits
from qwen_sft.megatron.flash_next.mfu_trace import workload_from_step


def _clock(records, iteration):
    if len(records)!=16 or {r.get('rank') for r in records}!=set(range(16)):
        raise ValueError('rank clock coverage incomplete')
    local=[];world=[]
    for row in records:
        r=row.get('record',{}); completion=row.get('gpu_completion',{})
        if (row.get('world_size')!=16 or completion.get('cuda_synchronize_required') is not True
                or r.get('iteration')!=iteration or type(r.get('start_monotonic_ns')) is not int
                or type(r.get('end_monotonic_ns')) is not int or type(r.get('local_elapsed_ns')) is not int
                or type(r.get('world_max_local_elapsed_ns')) is not int
                or r['end_monotonic_ns']-r['start_monotonic_ns']!=r['local_elapsed_ns']
                or r['local_elapsed_ns']<=0):
            raise ValueError('rank clock rejected')
        local.append(r['local_elapsed_ns']);world.append(r['world_max_local_elapsed_ns'])
    if len(set(world))!=1 or world[0]!=max(local):raise ValueError('WORLD clock reduction differs')
    return world[0]/1e9


def analyze(model,shapes,steps,*,first,last,peak,ga=2):
    if (type(first) is not int or type(last) is not int or not 1<=first<=last<=60
            or type(peak) not in (float,int) or not math.isfinite(peak) or peak<=0
            or type(ga) is not int or ga not in (2,4)
            or [s.get('iteration') for s in steps]!=list(range(first,last+1))):
        raise ValueError('window rejected')
    total_flops=0;tokens=0;seconds=0;per_step=[]
    for step in steps:
        it=step['iteration'];dt=_clock(step['clocks'],it)
        audits=runtime_to_trace_audits(step['runtime'],iteration=it,world_size=16)
        workload=workload_from_step(model,step['traces'],step['routers'],audits,
                                    iteration=it,world_size=16,gradient_accumulation=ga)
        if workload['status']!='COMPLETE':raise ValueError('useful work incomplete')
        calc=estimate(model,shapes,workload['work'],world_size=16,peak_bf16_tflops=peak,
                      seconds=dt,engram_trainable=False)
        count=workload['summary']['nonpadding_tokens'];flops=calc['dominant_flops']
        if type(count) is not int or count<=0 or not math.isfinite(flops) or flops<=0:
            raise ValueError('useful work rejected')
        total_flops+=flops;tokens+=count;seconds+=dt
        per_step.append({'iteration':it,'seconds':dt,'effective_tokens':count})
    return {'status':'DIAGNOSTIC_ESTIMATE_NOT_ACCEPTANCE','window':[first,last],
            'effective_tokens':tokens,'seconds':seconds,'effective_tokens_per_second':tokens/seconds,
            'dominant_flops':total_flops,'peak_bf16_tflops_per_gpu':peak,'gradient_accumulation':ga,
            'dominant_mfu_percent':100*total_flops/(16*peak*1e12*seconds),
            'per_step':per_step,'acceptance_ready':False,
            'limitations':['dominant-operation FLOP estimate; incomplete model and kernel count',
              'sum of per-step maximum rank-local intervals, not a single global coordinated clock',
              'excludes final boundary write/vote and end-of-run cleanup',
              'sampled CUDA synchronization does not independently verify all asynchronous work',
              'source/model/run evidence and final node exit must be independently authenticated',
              'one verified logical update is repeated, not distinct training batches',
              'GA4 repeats the original two 3K packs twice inside each update' if ga==4 else
              'GA2 uses the original two 3K packs per update']}


def _read_json(path):
    return json.loads(path.read_text())


def load_steps(roots,first,last):
    if len(roots)!=2:raise ValueError('two nodes required')
    by_step={it:{'iteration':it,'traces':[],'routers':[],'runtime':[],'clocks':[]}
             for it in range(first,last+1)}
    for rank in range(16):
        root=Path(roots[rank//8])
        for dirname,key in (('trace','traces'),('router_metrics','routers')):
            path=root/dirname/f'dp_rank_{rank:05d}.jsonl'
            for line in path.read_text().splitlines():
                if not line:continue
                row=json.loads(line);it=row.get('iteration')
                if it in by_step:
                    if row.get('rank')!=rank:raise ValueError('rank trace mismatch')
                    by_step[it][key].append(row)
        for it in by_step:
            directory=root/'flash_mfu_runtime'/f'iter_{it:07d}'
            files=list(directory.glob(f'rank_{rank:05d}_*.json'))
            if len(files)!=1:raise ValueError('runtime rank coverage incomplete')
            by_step[it]['runtime'].append(_read_json(files[0]))
            by_step[it]['clocks'].append(_read_json(root/'research_step_wallclock'/f'iter_{it:07d}'/f'rank_{rank:05d}.json'))
    return [by_step[it] for it in sorted(by_step)]


def _pinned(path,want):
    if re.fullmatch(r'[0-9a-f]{64}',want) is None:raise ValueError('digest required')
    data=Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest()!=want:raise ValueError('model metadata digest differs')
    return json.loads(data)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--node-training',action='append',required=True)
    p.add_argument('--model-config',required=True);p.add_argument('--model-sha256',required=True)
    p.add_argument('--weight-shapes',required=True);p.add_argument('--shapes-sha256',required=True)
    p.add_argument('--first',type=int,default=10);p.add_argument('--last',type=int,default=59)
    p.add_argument('--ga',type=int,choices=(2,4),default=2)
    p.add_argument('--peak-bf16-tflops',type=float,required=True)
    a=p.parse_args()
    try:
        result=analyze(_pinned(a.model_config,a.model_sha256),_pinned(a.weight_shapes,a.shapes_sha256),
            load_steps(a.node_training,a.first,a.last),first=a.first,last=a.last,peak=a.peak_bf16_tflops,ga=a.ga)
        print(json.dumps(result,sort_keys=True,allow_nan=False))
    except Exception:
        print(json.dumps({'status':'INCOMPLETE','reason':'required evidence or analysis check failed'}))
        raise SystemExit(1)
