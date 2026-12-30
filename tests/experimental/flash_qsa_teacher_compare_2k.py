"""Fixed repeat, strict, and separate exploratory gates for four tiny arms."""
import argparse
import json
import math
from pathlib import Path

import torch

from flash_qsa_dtype_compare import compare_rank, compare_tensor_dicts, bitwise_equal


def gradient_metrics(ga,gb):
    names_a,names_b=set(ga),set(gb)
    if names_a!=names_b: return {'same_keys':False,'only_a':sorted(names_a-names_b),'only_b':sorted(names_b-names_a)}
    groups={name:{'tensors':0,'empty_shards':0,'differing_tensors':0,'differing_elements':0,
                   'nonfinite_elements':0,'bf16_tolerance_violations':0,'fp32_tolerance_violations':0,
                   'max_abs':0.0,'max_normalized_bf16':0.0,'max_normalized_fp32':0.0,
                   'reference_norm2':0.0,'error_norm2':0.0,'worst_tensor':None}
            for name in ('all','indexer')}
    for name in sorted(names_a):
        a,b=ga[name].double(),gb[name].double()
        if a.shape!=b.shape or ga[name].dtype!=gb[name].dtype:
            return {'same_keys':True,'shape_or_dtype_mismatch':name}
        finite=torch.isfinite(a)&torch.isfinite(b)
        diff=torch.where(finite,(a-b).abs(),torch.zeros_like(a))
        finite_a=torch.where(finite,a,torch.zeros_like(a))
        targets=[groups['all']]+([groups['indexer']] if '.indexer.' in name else [])
        for g in targets:
            g['tensors']+=1
            if not a.numel():
                g['empty_shards']+=1
                continue
            g['nonfinite_elements']+=int((~finite).sum())
            g['differing_tensors']+=int(not bitwise_equal(ga[name],gb[name]))
            g['differing_elements']+=int(((diff!=0)|(~finite)).sum())
            limit_bf=0.002+0.05*finite_a.abs(); limit_fp=1e-5+1e-4*finite_a.abs()
            g['bf16_tolerance_violations']+=int((diff>limit_bf).sum())
            g['fp32_tolerance_violations']+=int((diff>limit_fp).sum())
            max_abs=float(diff.max())
            if max_abs>g['max_abs']: g['max_abs']=max_abs; g['worst_tensor']=name
            g['max_normalized_bf16']=max(g['max_normalized_bf16'],float((diff/limit_bf).max()))
            g['max_normalized_fp32']=max(g['max_normalized_fp32'],float((diff/limit_fp).max()))
            g['reference_norm2']+=float((finite_a*finite_a).sum());g['error_norm2']+=float((diff*diff).sum())
    for g in groups.values():
        g['relative_l2']=math.sqrt(g.pop('error_norm2'))/max(math.sqrt(g.pop('reference_norm2')),1e-12)
    return {'same_keys':True,'groups':groups}


def candidate_rank(a,b,rank):
    ra=json.loads((a/f'rank-{rank}.json').read_text());rb=json.loads((b/f'rank-{rank}.json').read_text())
    ga=torch.load(a/f'rank-{rank}-gradients.pt',map_location='cpu',weights_only=True)
    gb=torch.load(b/f'rank-{rank}-gradients.pt',map_location='cpu',weights_only=True)
    la=torch.load(a/f'rank-{rank}-loss-tensors.pt',map_location='cpu',weights_only=True)
    lb=torch.load(b/f'rank-{rank}-loss-tensors.pt',map_location='cpu',weights_only=True)
    grads=gradient_metrics(ga,gb)
    qsa=[]
    for reference,candidate in zip(ra['loss']['qsa_sums'],rb['loss']['qsa_sums'],strict=True):
        finite=math.isfinite(reference) and math.isfinite(candidate)
        err=abs(reference-candidate) if finite else None
        allowance=1e-6+1e-5*abs(reference) if finite else None
        qsa.append({'reference':reference,'candidate':candidate,'max_abs':err,
                    'within_exploration':finite and err<=allowance})
    if len(qsa)!=13: raise RuntimeError('13 QSA sums required')
    invariant_names=('weights_sha256','inputs_sha256','torch_tf32_matmul','tf32_env','qsa_dense_implicit',
                     'qsa','physical_tokens','real_tokens','segment_lengths','module_hashes')
    invariant={key:ra[key]==rb[key] for key in invariant_names}
    g=grads.get('groups',{}).get('all',{})
    exploratory=(all(invariant.values()) and all(v['within_exploration'] for v in qsa)
                 and grads.get('same_keys') and 'shape_or_dtype_mismatch' not in grads
                 and g.get('nonfinite_elements')==0 and g.get('bf16_tolerance_violations')==0
                 and g.get('relative_l2',float('inf'))<=0.007)
    loss_mismatch=compare_tensor_dicts(la,lb)
    return {'rank':rank,'invariants':invariant,'loss_bitwise_equal':not loss_mismatch,
            'loss_bitwise_mismatches':loss_mismatch,
            'qsa':qsa,'gradients':grads,'exploratory_pass':bool(exploratory)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('a1','a2','b1','b2'): parser.add_argument(name,type=Path)
    args=parser.parse_args()
    repeat_a=[compare_rank(args.a1,args.a2,r) for r in range(2)]
    repeat_b=[compare_rank(args.b1,args.b2,r) for r in range(2)]
    repeat_ok=all(x['pass'] for x in repeat_a+repeat_b)
    candidate=[candidate_rank(args.a1,args.b1,r) for r in range(2)]
    strict=all(r['loss_bitwise_equal'] and r['gradients'].get('groups',{}).get('all',{}).get('differing_tensors')==0
               and all(r['invariants'].values()) for r in candidate)
    exploration=all(r['exploratory_pass'] for r in candidate)
    report={'repeat_aa_bb_pass':repeat_ok,'strict_ab_bitwise_pass':strict,
            'separate_exploration_pass':exploration,'a_repeats':repeat_a,'b_repeats':repeat_b,
            'candidate_ranks':candidate,'prior_global_strict_gate':'FAILED_IN_PRIOR_EXPERIMENT',
            'scope':'synthetic BF16 MFSDP tiny; not full model, MFU, or training approval'}
    print(json.dumps(report,indent=2,allow_nan=False))
    if not (repeat_ok and strict): raise SystemExit(1)


if __name__=='__main__': main()
