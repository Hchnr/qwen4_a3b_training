"""Private one-shot child solver for fresh node geometry; no disk transport."""
import json
import os
from pathlib import Path
import subprocess
import sys
from collections import Counter
from tools.flash_next_stage4_fresh_plan import FreshSourceCapture,_dims,_validated_source
from tools.flash_next_stage4_three_k_certificate_verify import verify
from tools.flash_next_stage4_three_k_binding import bind_fresh_occurrences


def source_types(captures,node):
    if (type(node) is not int or node not in (0,1) or type(captures) not in (list,tuple) or len(captures)!=8
            or any(type(c) is not FreshSourceCapture for c in captures)):
        raise ValueError('source rejected')
    ordered=sorted(captures,key=lambda c:c.rank)
    if ([c.rank for c in ordered]!=list(range(8*node,8*node+8)) or any(len(c.records)!=4 for c in ordered)
            or any(c.source_fingerprints!=ordered[0].source_fingerprints for c in ordered)):
        raise ValueError('source rejected')
    packs=tuple(pack for c in ordered for pack in c.records)
    _,samples=_validated_source(packs,node,1)
    counts=Counter(_dims(sample) for sample in samples.values())
    return tuple((length,vision,count) for (length,vision),count in sorted(counts.items()))


def solve_private_geometry(types,*,timeout=30):
    if type(timeout) not in (int,float) or not 0<timeout<=30:
        raise ValueError('solver rejected')
    worker=Path(__file__).with_name('flash_next_stage4_three_k_fresh_solver_worker.py').resolve(strict=True)
    env=os.environ.copy();env.update({'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
                                     'MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1','PYTHONWARNINGS':'ignore'})
    process=subprocess.Popen([sys.executable,str(worker)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL,env=env)
    try:
        try:
            payload=json.dumps({'types':types},separators=(',',':')).encode()
            output,_=process.communicate(payload,timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill();process.communicate(timeout=5)
            raise RuntimeError('solver unknown') from None
        if process.returncode!=0 or not 1<=len(output)<=100000:
            raise ValueError('solver unknown')
        proof=json.loads(output)
        verify(proof,types)
        return proof
    except Exception:
        if process.poll() is None:
            process.kill()
            try:process.communicate(timeout=5)
            except subprocess.TimeoutExpired:pass
        raise RuntimeError('solver unknown') from None


def make_fresh_binding(captures,*,node,timeout=30):
    types=source_types(captures,node)
    proof=solve_private_geometry(types,timeout=timeout)
    return bind_fresh_occurrences(captures,node=node,proof=proof,expected_types=types)
