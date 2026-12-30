"""Research-only 3K GA2 packing from authenticated private geometry.

B packages are required to split independently into two nonempty 2K A' packs;
therefore failure cannot establish infeasibility of less restricted solutions.
Only scalar summaries leave the process; no sample identity/geometry is logged.
"""
from collections import Counter, deque
from itertools import combinations, combinations_with_replacement
import json
import math
import os
from pathlib import Path
import tempfile
import time


def _dimensions(group, types):
    return sum(types[i][0] for i in group), sum(types[i][1] for i in group)


def _two_way_split(group, types):
    for n in range(1, len(group)):
        for positions in combinations(range(len(group)), n):
            selected=set(positions)
            left=tuple(group[i] for i in positions)
            right=tuple(group[i] for i in range(len(group)) if i not in selected)
            ll,lv=_dimensions(left,types); rl,rv=_dimensions(right,types)
            if ll<=2048 and rl<=2048 and lv<=730 and rv<=730:
                return left,right
    return None


def generate_patterns(types, cap, maxdocs=6):
    patterns=[]
    for n in range(2,maxdocs+1):
        for group in combinations_with_replacement(range(len(types)),n):
            length,vision=_dimensions(group,types)
            if (length>3072 or vision>cap or
                    any(count>types[i][2] for i,count in Counter(group).items())):
                continue
            split=_two_way_split(group,types)
            if split is not None:
                patterns.append(split)
    return patterns


def independently_verify(types, cap, patterns, counts, maxdocs=6, proof_out=None):
    if len(patterns)!=len(counts) or any(type(x) is not int or x<0 or x>16 for x in counts):
        raise ValueError('invalid result')
    selected=[pair for pair,n in zip(patterns,counts) for _ in range(n)]
    if len(selected)!=16:
        raise ValueError('invalid pack count')
    remaining=[deque((i,n) for n in range(t[2])) for i,t in enumerate(types)]
    packs=[]
    for left,right in selected:
        if not left or not right or len(left)+len(right)>maxdocs:
            raise ValueError('invalid split')
        if any(type(i) is not int or i<0 or i>=len(types) for i in left+right):
            raise ValueError('invalid occurrence type')
        segments=[]
        for group in (left,right):
            length=sum(types[i][0] for i in group)
            vision=sum(types[i][1] for i in group)
            if length>2048 or vision>730:
                raise ValueError('invalid A-prime capacity')
            segments.append(tuple(remaining[i].popleft() for i in group))
        full=left+right
        length=sum(types[i][0] for i in full)
        vision=sum(types[i][1] for i in full)
        if length>3072 or vision>cap:
            raise ValueError('invalid B capacity')
        packs.append((tuple(segments),length,vision,len(full)))
    expected=Counter((i,n) for i,t in enumerate(types) for n in range(t[2]))
    got=Counter(item for segments,*_ in packs for segment in segments for item in segment)
    if any(remaining) or got!=expected:
        raise ValueError('occurrence mismatch')
    for rank in range(8):
        b=packs[rank*2:rank*2+2]
        aprime=[segment for segments,*_ in b for segment in segments]
        if len(b)!=2 or len(aprime)!=4 or tuple(x for segments,*_ in b for s in segments for x in s)!=tuple(x for s in aprime for x in s):
            raise ValueError('rank order mismatch')
    if proof_out is not None:
        proof_out.append({'schema':'private-3k-geometry-v1', 'types':types, 'vision_cap':cap,
                          'ranks':[[packs[i*2][0],packs[i*2+1][0]] for i in range(8)]})
    return {'peak_b_vision':max(x[2] for x in packs), 'peak_b_tokens':max(x[1] for x in packs),
            'peak_b_documents':max(x[3] for x in packs),
            'peak_aprime_vision':max(sum(types[x[0]][1] for x in segment)
                                     for segments,*_ in packs for segment in segments)}


def solve(types,cap,seconds=25,diagnostics=None,proof_out=None):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix
    if (type(types) is not tuple or not types or cap not in (1024,1200,1460)
            or not 0<seconds<=25 or any(len(t)!=3 or any(type(x) is not int for x in t)
                                      or t[0]<=0 or t[1]<0 or t[2]<=0 for t in types)):
        raise ValueError('invalid configuration')
    patterns=generate_patterns(types,cap)
    if not patterns:
        return None
    matrix=lil_matrix((len(types)+1,len(patterns)),dtype=float)
    for j,(left,right) in enumerate(patterns):
        for i in left+right: matrix[i,j]+=1
        matrix[len(types),j]=1
    target=np.array([t[2] for t in types]+[16],dtype=float)
    res=milp(c=np.zeros(len(patterns)),integrality=np.ones(len(patterns)),
             bounds=Bounds(np.zeros(len(patterns)),np.full(len(patterns),16)),
             constraints=LinearConstraint(matrix.tocsc(),target,target),
             options={'time_limit':seconds,'node_limit':100000,'presolve':True,'threads':1})
    if diagnostics is not None:
        diagnostics.update({'solver_status':int(res.status) if int(res.status) in (0,1,2,3,4) else None,
                            'incumbent_returned':res.x is not None})
    if res.x is None or not np.all(np.isfinite(res.x)) or np.max(np.abs(res.x-np.rint(res.x)))>1e-7:
        return None
    return independently_verify(types,cap,patterns,[int(x) for x in np.rint(res.x)],proof_out=proof_out)


def main():
    import sys
    from tools.flash_next_stage4_certificate_match import load_private_certificate
    start=time.monotonic()
    try:
        cap=int(sys.argv[1]); types=load_private_certificate().types; diag={}; proof=[]
        outcome=solve(types,cap,diagnostics=diag,proof_out=proof)
        result={'cap':cap,'status':'found' if outcome else 'unknown','elapsed_seconds':round(time.monotonic()-start,2),**diag}
        if outcome:
            directory=Path(tempfile.mkdtemp(prefix='flash-ga3-three-k-proof-',dir='/tmp'))
            fd=os.open(directory/'certificate.json',os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
            with os.fdopen(fd,'w') as stream: json.dump(proof[0],stream,sort_keys=True)
            result.update(outcome)
            result['private_certificate_directory']=str(directory)
        print(json.dumps(result),flush=True)
        return 0
    except BaseException:
        print(json.dumps({'status':'unknown'}),flush=True)
        return 1

if __name__=='__main__': raise SystemExit(main())
