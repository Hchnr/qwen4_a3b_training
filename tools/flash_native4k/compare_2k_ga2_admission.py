#!/usr/bin/env python3
"""Compare 2K GA4 and 4K GA2 sample order, independent of pack geometry.

Both sets of fresh source-bound CPU audits are validated first. The shorter
sample stream determines the compared prefix; no claim is made about the rest.
This does not establish GPU training correctness, throughput or MFU.
"""
import argparse
import json
from pathlib import Path

import ga2_admission
from native4k_admission import load_node, read_rank, verify_source


def check(base, candidate, target, base_source_sha, candidate_source_sha, base_shas, candidate_shas, *, session, not_before):
    ga2=ga2_admission.check(candidate,target,candidate_source_sha,candidate_shas,session=session,not_before=not_before)
    verify_source(base,target,base_source_sha)
    roots=[load_node(base,'reference',node,base_shas[node]) for node in (0,1)]
    ranks=[read_rank(roots[rank//8],'reference',rank) for rank in range(16)]
    for start,_,_ in ranks:ga2_admission.check_freshness(start,session,not_before)
    steps=ranks[0][0]['steps']
    if any(start['steps']!=steps for start,_,_ in ranks):
        raise ValueError('2K ranks disagree on step count')
    for step in range(steps):
        total=[0]*15
        for rank,(_,updates,_) in enumerate(ranks):
            for pack in updates[step]['packs']:
                ga2_admission.validate_pack(pack,rank)
                for index,value in enumerate((pack['ce'],pack['mtp'],*pack['qsa'])):
                    total[index]+=value
        if total[0]<=0 or any(updates[step]['global_counts']!=total for _,updates,_ in ranks):
            raise ValueError(f'2K step{step+1}: global denominator mismatch')
    roots4=[load_node(candidate,'ga2',node,candidate_shas['ga2'][node]) for node in (0,1)]
    comparison=[]
    for rank in range(16):
        _,_,left=ranks[rank]
        _,_,right=read_rank(roots4[rank//8],'candidate',rank,geometry=(4096,2),
                            fingerprint=ga2_admission.FINGERPRINTS['ga2'],exact_steps=60)
        count=min(len(left),len(right))
        if count<3 or left[:count]!=right[:count]:
            raise ValueError(f'rank{rank}: 2K/4K common sample prefix differs or is too short')
        comparison.append({'rank':rank,'common_samples':count,'samples_2k':len(left),'samples_4k_ga2':len(right)})
    return {'status':'PASS','world_size':16,'2k_updates':steps,'4k_ga2_updates':60,
            'ranks':comparison,'ga2_data_gate':ga2,
            'scope':'only common prefix of real sample identities and content, independent of pack geometry',
            'remaining_uncompared':'whichever rank-local sample stream extends beyond its common prefix',
            'gpu_training':'NOT_TESTED','mfu':'NOT_MEASURED','training_authorization':False}


def main():
    p=argparse.ArgumentParser()
    for name in ('base-root','candidate-root','target-root'):
        p.add_argument('--'+name,type=Path,required=True)
    for name in ('base-source-sha256','candidate-source-sha256','base-node0-sha256','base-node1-sha256',
                 'ga1-node0-sha256','ga1-node1-sha256','ga2-node0-sha256','ga2-node1-sha256',
                 'audit-session','audit-not-before-utc'):
        p.add_argument('--'+name,required=True)
    a=p.parse_args()
    result=check(a.base_root,a.candidate_root,a.target_root,a.base_source_sha256,a.candidate_source_sha256,
                 [a.base_node0_sha256,a.base_node1_sha256],
                 {'ga1':[a.ga1_node0_sha256,a.ga1_node1_sha256],
                  'ga2':[a.ga2_node0_sha256,a.ga2_node1_sha256]},
                 session=a.audit_session,not_before=a.audit_not_before_utc)
    print(json.dumps(result,sort_keys=True))


if __name__=='__main__':main()
