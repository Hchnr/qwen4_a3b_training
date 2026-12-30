"""CPU-only LP bound for authenticated, previously matched private geometry."""
from collections import Counter
from itertools import combinations, combinations_with_replacement
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time


def enumerate_patterns(types):
    return [p for n in (1,2,3,4) for p in combinations_with_replacement(range(len(types)),n)
            if sum(types[i][0] for i in p)<=2048 and all(q<=types[i][2] for i,q in Counter(p).items())]


def validate_dual(types, weights, scale):
    if (type(types) is not tuple or not types or type(weights) not in (list,tuple) or len(types)!=len(weights)
            or type(scale) is not int or scale <= 0
            or any(len(t)!=3 or any(type(x) is not int for x in t) or t[0]<=0 or t[1]<0 or t[2]<=0 for t in types)
            or any(type(w) is not int or w<0 or w>scale for w in weights)):
        raise ValueError('dual rejected')
    # Independently enumerate actual occurrence indices instead of solver's
    # compressed geometry patterns; no floating-point arithmetic is involved.
    occurrences=[i for i,t in enumerate(types) for _ in range(t[2])]
    count=0
    max_vision=0
    for size in (1,2,3,4):
        for subset in combinations(occurrences,size):
            if sum(types[i][0] for i in subset)>2048:
                continue
            if sum(weights[i] for i in subset)>scale:
                raise ValueError('dual rejected')
            count+=1
            max_vision=max(max_vision,sum(types[i][1] for i in subset))
    numerator=sum(t[2]*weights[i] for i,t in enumerate(types))
    return numerator, count, max_vision


def solve(types, seconds=25):
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import lil_matrix
    patterns=enumerate_patterns(types)
    matrix=lil_matrix((len(patterns),len(types)),dtype=float)
    for row,p in enumerate(patterns):
        for i in p: matrix[row,i] += 1
    res=linprog(-np.asarray([t[2] for t in types],dtype=float), A_ub=matrix.tocsr(),
                b_ub=np.ones(len(patterns)), bounds=(0,None), method='highs',
                options={'time_limit':seconds,'threads':1})
    status=int(res.status) if int(res.status) in (0,1,2,3,4) else None
    if status!=0 or res.x is None or not np.all(np.isfinite(res.x)):
        return status,None
    scale=100000000
    weights=[max(0,math.floor(float(x)*scale)) for x in res.x]
    numerator,count,max_vision=validate_dual(types,weights,scale)
    if numerator <= 24*scale:
        return status,None
    return status,{'types':types,'weights':weights,'scale':scale,'numerator':numerator,
                   'patterns':count,'max_vision':max_vision}


def main():
    from tools.flash_next_stage4_certificate_match import load_private_certificate
    started=time.monotonic()
    try:
        types=load_private_certificate().types
        status,proof=solve(types)
        result={'solver_status':status,'status':'proven' if proof else 'unknown',
                'elapsed_seconds':round(time.monotonic()-started,2)}
        if proof:
            # Store only an authenticated-geometry derived proof in an owner-only location.
            path=Path(tempfile.mkdtemp(prefix='flash-ga3-fourdoc-proof-',dir='/tmp'))
            fd=os.open(path/'certificate.json',os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
            with os.fdopen(fd,'w') as stream: json.dump(proof,stream,sort_keys=True)
            result.update({'certificate_directory':str(path),'bound_numerator':proof['numerator'],
                           'bound_denominator':proof['scale'],'pattern_count':proof['patterns'],
                           'max_vision':proof['max_vision']})
        print(json.dumps(result),flush=True)
    except BaseException:
        print(json.dumps({'status':'unknown'}),flush=True)
        return 1
    return 0

if __name__=='__main__': raise SystemExit(main())
