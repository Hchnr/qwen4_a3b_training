"""Exact offline certificate verification on matched private geometry only."""
from collections import Counter
from itertools import combinations_with_replacement
import hashlib
import json


def verify_cap_certificate(types, weights, scale, cap):
    if (type(types) is not tuple or not types or type(weights) not in (tuple,list) or len(types) != len(weights)
            or type(scale) is not int or scale <= 0 or type(cap) is not int or cap < 0
            or any(len(t) != 3 or any(type(x) is not int for x in t) or t[0] <= 0 or t[1] < 0 or t[2] <= 0 for t in types)
            or any(type(w) is not int or w < 0 or w > scale for w in weights)):
        raise ValueError('certificate rejected')
    unlimited=[]
    for size in (1,2,3):
        for p in combinations_with_replacement(range(len(types)),size):
            if sum(types[i][0] for i in p) <= 2048 and all(n <= types[i][2] for i,n in Counter(p).items()):
                unlimited.append(p)
    allowed=[p for p in unlimited if sum(types[i][1] for i in p) <= cap]
    valid=all(sum(weights[i] for i in p) <= scale for p in allowed)
    numerator=sum(types[i][2]*weights[i] for i in range(len(types)))
    return {'cap':cap,'pattern_count':len(allowed),'covers_all_token_valid_patterns':len(allowed)==len(unlimited),
            'dual_valid':valid,'bound_gt_24':numerator>24*scale,'bound_numerator':numerator,'bound_denominator':scale}


def main():
    try:
        from tools.flash_next_stage4_certificate_match import load_private_certificate,CERT_DIR,_EXPECTED
        types=load_private_certificate().types
        raw=(CERT_DIR/'certificate.json').read_bytes()
        if hashlib.sha256(raw).hexdigest()!=_EXPECTED['certificate.json']:
            raise ValueError('certificate rejected')
        cert=json.loads(raw)
        if tuple(map(tuple,cert['types']))!=types:
            raise ValueError('certificate rejected')
        result=verify_cap_certificate(types,cert['weights'],cert['scale'],768)
        print(json.dumps(result,sort_keys=True),flush=True)
        return 0 if result['dual_valid'] and result['bound_gt_24'] and result['covers_all_token_valid_patterns'] else 1
    except BaseException:
        print(json.dumps({'status':'unknown'}),flush=True)
        return 1

if __name__=='__main__':
    raise SystemExit(main())
