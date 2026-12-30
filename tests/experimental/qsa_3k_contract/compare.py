"""Strict A/A and A/B comparison; synthetic WORLD2, no MFU."""
import json
import sys
from pathlib import Path
import torch

def eq(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and torch.equal(a.reshape(-1).contiguous().view(torch.uint8), b.reshape(-1).contiguous().view(torch.uint8))
def compare(a,b,rank,repeat):
    ra=json.loads((a/f'rank-{rank}.json').read_text())
    rb=json.loads((b/f'rank-{rank}.json').read_text())
    keys=('weights_sha256','inputs_sha256','torch_tf32_matmul','torch_float32_matmul_precision',
          'tf32_env','physical_tokens','real_tokens','segment_lengths','sharded_parameters',
          'gradient_tensors','module_hashes','compile')
    metadata={k:ra[k]==rb[k] for k in keys}
    if repeat:
        metadata.update(qsa=ra['qsa']==rb['qsa'],
                        qsa_packed_shortcut=ra['qsa_packed_shortcut']==rb['qsa_packed_shortcut'],
                        qsa_dense_implicit=ra['qsa_dense_implicit']==rb['qsa_dense_implicit'])
    else:
        metadata.update(expected_path=(not ra['qsa_packed_shortcut'] and rb['qsa_packed_shortcut']
                        and ra['qsa_dense_implicit']=='0' and rb['qsa_dense_implicit']=='1'))
    result={'rank':rank,'invariants':metadata,'peak_allocated_a':ra['cuda_peak_allocated'],
            'peak_reserved_a':ra['cuda_peak_reserved'],'peak_allocated_b':rb['cuda_peak_allocated'],
            'peak_reserved_b':rb['cuda_peak_reserved']}
    for label in ('loss-tensors','gradients'):
        x=torch.load(a/f'rank-{rank}-{label}.pt',map_location='cpu',weights_only=True)
        y=torch.load(b/f'rank-{rank}-{label}.pt',map_location='cpu',weights_only=True)
        mismatches=sorted(k for k in x.keys() & y.keys() if not eq(x[k],y[k]))
        result[label]={'same_keys':x.keys()==y.keys(),'different_tensors':len(mismatches),
                       'examples':mismatches[:20]}
    result['pass']=all(metadata.values()) and all(result[k]['same_keys'] and not result[k]['different_tensors'] for k in ('loss-tensors','gradients'))
    return result

a1,a2,b=map(Path,sys.argv[1:])
report={'aa':[compare(a1,a2,r,True) for r in range(2)],
        'ab':[compare(a1,b,r,False) for r in range(2)],
        'scope':'synthetic 3K BF16 48-layer TE/MFSDP EP1 DP2; paired shortcut and implicit; no optimizer, MFU, production or WORLD16 claim'}
report['pass']=all(x['pass'] for xs in (report['aa'],report['ab']) for x in xs)
print(json.dumps(report,indent=2))
raise SystemExit(0 if report['pass'] else 1)
