"""Independent stdlib verifier for private 3K/2K geometry certificate."""
from collections import Counter
import json
import os
from pathlib import Path
import stat
import sys


def verify(data, expected_types):
    if (type(data) is not dict or set(data)!={'schema','types','vision_cap','ranks'}
            or data['schema']!='private-3k-geometry-v1' or tuple(map(tuple,data['types']))!=expected_types
            or data['vision_cap'] not in (1024,1200,1460) or type(data['ranks']) is not list or len(data['ranks'])!=8):
        raise ValueError('invalid certificate')
    types=expected_types
    expected=Counter((i,j) for i,(_,_,n) in enumerate(types) for j in range(n))
    actual=Counter()
    b_visual=[]; b_length=[]; b_docs=[]; a_visual=[]
    for rank in data['ranks']:
        if type(rank) is not list or len(rank)!=2: raise ValueError('invalid rank')
        original=[]; split=[]
        for pack in rank:
            if type(pack) is not list or len(pack)!=2: raise ValueError('invalid package')
            bitems=[]
            for part in pack:
                if type(part) is not list or not part: raise ValueError('invalid 2K split')
                segment=[]
                for item in part:
                    if (type(item) is not list or len(item)!=2 or any(type(x) is not int for x in item)
                            or not 0<=item[0]<len(types) or not 0<=item[1]<types[item[0]][2]):
                        raise ValueError('invalid occurrence')
                    token=tuple(item); segment.append(token); actual[token]+=1
                length=sum(types[x[0]][0] for x in segment)
                vision=sum(types[x[0]][1] for x in segment)
                if length>2048 or vision>730: raise ValueError('invalid A-prime capacity')
                split.extend(segment); bitems.extend(segment); a_visual.append(vision)
            length=sum(types[x[0]][0] for x in bitems)
            vision=sum(types[x[0]][1] for x in bitems)
            if length>3072 or vision>data['vision_cap'] or len(bitems)>6: raise ValueError('invalid B capacity')
            b_visual.append(vision);b_length.append(length);b_docs.append(len(bitems));original.extend(bitems)
        if original!=split: raise ValueError('rank order mismatch')
    if actual!=expected: raise ValueError('occurrence mismatch')
    return {'verified':True,'rank_count':8,'b_packs':16,'aprime_packs':32,
            'peak_b_vision':max(b_visual),'peak_b_tokens':max(b_length),'peak_b_documents':max(b_docs),
            'peak_aprime_vision':max(a_visual)}


def main():
    try:
        from tools.flash_next_stage4_certificate_match import load_private_certificate
        d=Path(sys.argv[1]); f=d/'certificate.json'
        if (not d.is_absolute() or d.parent!=Path('/tmp') or d.is_symlink() or f.is_symlink()
                or d.stat().st_uid!=os.geteuid() or f.stat().st_uid!=os.geteuid()
                or stat.S_IMODE(d.stat().st_mode)!=0o700 or stat.S_IMODE(f.stat().st_mode)!=0o600
                or not stat.S_ISREG(f.stat().st_mode) or f.stat().st_size>1<<20):
            raise ValueError('unsafe certificate')
        result=verify(json.loads(f.read_bytes()),load_private_certificate().types)
        print(json.dumps(result,sort_keys=True),flush=True)
        return 0
    except BaseException:
        print(json.dumps({'verified':False}),flush=True)
        return 1

if __name__=='__main__': raise SystemExit(main())
