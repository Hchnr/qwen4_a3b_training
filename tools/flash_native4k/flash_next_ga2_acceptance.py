"""Check 60-step GA2 exits/window/traces; never computes or certifies MFU."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from flash_next_ga2_window import check_mode,check_candidate
from flash_next_teardown_guard import check_trace
from flash_next_terminal_evidence import read_node


def check(*, session, training, activities, launcher_exits, subreapers):
    check_mode(60,{'QWEN_FLASH_MFU_WINDOW':'10:59','QWEN_FLASH_MFU_SESSION':session},session)
    if not all(len(x)==2 for x in (training,activities,launcher_exits,subreapers)):
        raise ValueError('exactly two nodes of evidence are required')
    issues=[]
    for node in (0,1):
        issues.extend(f'node{node}: {issue}' for issue in read_node(activities[node],launcher_exits[node],subreapers[node]))
    if issues:
        raise ValueError('terminal evidence incomplete: '+'; '.join(issues))
    roots=[Path(p) for p in training]
    candidate_path=roots[0]/'flash_mfu_window'/session/'candidate.json'
    candidate=check_candidate(candidate_path,session)
    trace_hashes={}
    runtime_records=0
    for rank in range(16):
        root=roots[rank//8]
        trace_hashes[str(rank)]=check_trace(root/'trace'/f'dp_rank_{rank:05d}.jsonl',rank,60)
        for step in range(10,60):
            directory=root/'flash_mfu_runtime'/f'iter_{step:07d}'
            files=list(directory.glob(f'rank_{rank:05d}_*.json'))
            if len(files)!=1 or files[0].is_symlink():
                raise ValueError(f'rank{rank} step{step}: missing or duplicate runtime record')
            data=json.loads(files[0].read_text(),parse_constant=lambda value: (_ for _ in ()).throw(ValueError('nonfinite runtime JSON')))
            elapsed=data.get('elapsed_seconds');micro=data.get('microbatches')
            if (data.get('schema_version')!=1 or data.get('status')!='INCOMPLETE'
                or data.get('rank')!=rank or data.get('world_size')!=16 or data.get('dp_rank')!=rank
                or data.get('dp_size')!=16 or data.get('iteration')!=step
                or data.get('gradient_accumulation')!=2 or not isinstance(micro,list) or len(micro)!=2
                or [item.get('global_id') for item in micro]!=[2*(step-1),2*(step-1)+1]
                or isinstance(elapsed,bool) or not isinstance(elapsed,(int,float))
                or not math.isfinite(elapsed) or elapsed<=0 or not isinstance(data.get('router'),dict)):
                raise ValueError(f'rank{rank} step{step}: invalid runtime record')
            runtime_records+=1
    return {'status':'READY_FOR_CONDITIONAL_MFU_AUDIT','session':session,'window':[10,59],
            'world_size':16,'ga':2,'verified_updates_per_rank':60,'runtime_records':runtime_records,
            'coordinator_elapsed_ns':candidate['coordinator_end_ns']-candidate['coordinator_start_ns'],
            'trace_sha256':trace_hashes,'candidate_sha256':hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
            'mfu':'NOT_COMPUTED','scope':'terminal/window/trace checks only; source/proof and estimator require independent validation'}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--session',required=True)
    for node in (0,1):
        for field in ('training','activity','launcher-exit','subreaper'):
            p.add_argument(f'--node{node}-{field}',required=True)
    a=p.parse_args()
    result=check(session=a.session,
                 training=[getattr(a,f'node{n}_training') for n in (0,1)],
                 activities=[getattr(a,f'node{n}_activity') for n in (0,1)],
                 launcher_exits=[getattr(a,f'node{n}_launcher_exit') for n in (0,1)],
                 subreapers=[getattr(a,f'node{n}_subreaper') for n in (0,1)])
    print(json.dumps(result,sort_keys=True))

if __name__=='__main__':main()
