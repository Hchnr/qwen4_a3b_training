"""Offline analysis of two captured tiny QSA inputs; never a training switch."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from flash_qsa_teacher_candidate import qsa_kl_loss as shared_loss
from flash_qsa_precast_candidate import qsa_kl_loss as precast_loss


def bitwise(a,b):
    return (a.dtype==b.dtype and a.shape==b.shape and
            torch.equal(a.contiguous().reshape(-1).view(torch.uint8),b.contiguous().reshape(-1).view(torch.uint8)))


def captures_equal(a,b):
    fields=('segment_lengths','valid_lengths','block_size','budget_blocks','query_chunk','mtp','attention_scale','dense_implicit')
    info={key:a[key]==b[key] for key in fields}
    for key in ('index_q','teacher_q','teacher_k'):
        info[key]=bitwise(a[key],b[key])
    info['index_keys']=(len(a['index_keys'])==len(b['index_keys']) and
                        all(bitwise(x,y) for x,y in zip(a['index_keys'],b['index_keys'],strict=True)))
    return info


def tensor_diff(a,b):
    difference=(a.float()-b.float()).abs()
    return {'bitwise_equal':bitwise(a,b),'different_elements':int((difference!=0).sum()),
            'max_abs':float(difference.max()) if difference.numel() else 0.0,
            'relative_l2':float(difference.double().norm())/max(float(a.double().norm()),1e-12)}


def reproduce(data,device,mode):
    q=data['index_q'].to(device).detach().requires_grad_(True)
    keys=[x.to(device).detach().requires_grad_(True) for x in data['index_keys']]
    tq=data['teacher_q'].to(device);tk=data['teacher_k'].to(device)
    kwargs={k:data[k] for k in ('valid_lengths','block_size','budget_blocks','query_chunk','mtp','attention_scale','dense_implicit')}
    if mode=='precast': result=precast_loss(q,keys,tq,tk,data['segment_lengths'],precast_teacher=True,**kwargs)
    else: result=shared_loss(q,keys,tq,tk,data['segment_lengths'],teacher_shared_keys=mode=='shared',**kwargs)
    gradients=torch.autograd.grad(result.loss_sum,(q,*keys))
    return result.loss_sum.detach(),tuple(g.detach() for g in gradients)


def trace_teacher(data,device):
    tq=data['teacher_q'].to(device).detach();tk=data['teacher_k'].to(device).detach()
    heads,dim=tq.shape[1:];kv=tk.shape[1];bs=data['block_size'];chunk=data['query_chunk']
    scale=data['attention_scale'] if data['attention_scale'] is not None else dim**-0.5
    counts={'chunks':0,'raw_logits_diff_elements':0,'valid_logits_diff_elements':0,
            'target_diff_elements':0,'max_valid_logit_abs':0.0,'max_target_abs':0.0}
    example=None;offset=0
    for document,(physical,real) in enumerate(zip(data['segment_lengths'],data['valid_lengths'],strict=True)):
        end=max(0,real-int(data['mtp']))
        for start in range(bs-1,end,chunk):
            stop=min(end,start+chunk);positions=torch.arange(start,stop,device=device)
            candidates=(positions+1)//bs;max_candidates=stop//bs;n_select=min(data['budget_blocks'],max_candidates)
            selected=torch.arange(n_select,device=device).expand(stop-start,-1)
            selected_valid=selected<candidates.unsqueeze(1)
            blocks=torch.arange(bs,device=device)
            tokens=(selected.unsqueeze(-1)*bs+blocks).reshape(stop-start,-1)
            block_mask=selected_valid.unsqueeze(-1).expand(-1,-1,bs).reshape(stop-start,-1)
            tail_offsets=torch.arange(bs-1,device=device)
            tail=candidates.unsqueeze(1)*bs+tail_offsets;tail_mask=tail<=positions.unsqueeze(1)
            token_ids=torch.cat((tokens,tail),dim=1).clamp(max=max(real-1,0))
            mask=torch.cat((block_mask,tail_mask),dim=1)
            q=tq[offset+start:offset+stop].float().reshape(stop-start,kv,heads//kv,dim)
            old_k=tk[offset+token_ids].float()
            old=torch.einsum('cghd,ctgd->cght',q,old_k).reshape(stop-start,heads,-1)
            count=min(real,stop+bs-1)
            new_k=tk[offset:offset+count].float()
            shared=torch.einsum('cghd,tgd->cght',q,new_k).reshape(stop-start,heads,count)
            new=shared.gather(2,token_ids.unsqueeze(1).expand(-1,heads,-1))
            diff=(old-new).abs();valid=mask.unsqueeze(1).expand_as(diff)
            counts['raw_logits_diff_elements']+=int((diff!=0).sum())
            counts['valid_logits_diff_elements']+=int(((diff!=0)&valid).sum())
            if valid.any():counts['max_valid_logit_abs']=max(counts['max_valid_logit_abs'],float(diff[valid].max()))
            if example is None and ((diff!=0)&valid).any():
                i,h,j=map(int,torch.nonzero((diff!=0)&valid)[0].tolist())
                group=h//(heads//kv);head=h%(heads//kv);key_id=int(token_ids[i,j])
                exact=float((q[i,group,head].double()*tk[offset+key_id,group].double()).sum())
                example={'document':document,'offset':offset,'query_position':start+i,
                         'head':h,'key_position':key_id,'reference_fp64':exact,
                         'baseline_fp32':float(old[i,h,j]),'shared_fp32':float(new[i,h,j])}
            def target(logits):
                probs=(logits*scale).masked_fill(~mask.unsqueeze(1),-torch.inf).softmax(-1).mean(1)
                pool=probs[:,:n_select*bs].reshape(stop-start,n_select,bs).amax(-1)
                return pool/pool.sum(-1,keepdim=True)
            a,b=target(old),target(new);delta=(a-b).abs()
            counts['target_diff_elements']+=int((delta!=0).sum())
            if delta.numel():counts['max_target_abs']=max(counts['max_target_abs'],float(delta.max()))
            counts['chunks']+=1
        offset+=physical
    return {'summary':counts,'first_valid_difference':example}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path);parser.add_argument('candidate',type=Path)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--baseline-report',type=Path);parser.add_argument('--candidate-report',type=Path)
    parser.add_argument('--qsa-index',type=int)
    parser.add_argument('--benchmark-precast',action='store_true',
                        help='after strict replay passes, time synthetic captured-input A/precast only')
    args=parser.parse_args()
    if any(x is not None for x in (args.baseline_report,args.candidate_report,args.qsa_index)) and not all(
            x is not None for x in (args.baseline_report,args.candidate_report,args.qsa_index)):
        parser.error('both original reports and a QSA index are required together')
    if args.device=='cuda' and not torch.cuda.is_available():raise SystemExit('CUDA required')
    if args.benchmark_precast and args.device!='cuda':parser.error('precast benchmark requires CUDA')
    a=torch.load(args.baseline,map_location='cpu',weights_only=True)
    b=torch.load(args.candidate,map_location='cpu',weights_only=True)
    same=captures_equal(a,b)
    if not all(same.values()):
        print(json.dumps({'status':'CAPTURE_INPUT_MISMATCH','capture_equality':same},sort_keys=True))
        raise SystemExit(1)
    results={name:reproduce(a,args.device,name) for name in ('baseline','shared','precast')}
    repeated={name:reproduce(a,args.device,name) for name in ('baseline','shared','precast')}
    repeat_exact={name:bitwise(results[name][0],repeated[name][0]) and
                  all(bitwise(x,y) for x,y in zip(results[name][1],repeated[name][1],strict=True))
                  for name in results}
    report={'status':'DIAGNOSTIC_ONLY','device':args.device,'capture_equality':same,
            'tf32':torch.backends.cuda.matmul.allow_tf32 if args.device=='cuda' else None,
            'repeat_exact':repeat_exact,'baseline_loss':float(results['baseline'][0]),
            'shared_loss':float(results['shared'][0]),'precast_loss':float(results['precast'][0]),
            'loss_diff_shared':tensor_diff(results['baseline'][0],results['shared'][0]),
            'loss_diff_precast':tensor_diff(results['baseline'][0],results['precast'][0]),
            'grad_diff_shared':[tensor_diff(x,y) for x,y in zip(results['baseline'][1],results['shared'][1],strict=True)],
            'grad_diff_precast':[tensor_diff(x,y) for x,y in zip(results['baseline'][1],results['precast'][1],strict=True)],
            'teacher_trace':trace_teacher(a,args.device)}
    if args.qsa_index is not None:
        if not 0<=args.qsa_index<13:parser.error('QSA index must be in 0..12')
        reference=json.loads(args.baseline_report.read_text())['loss']['qsa_sums'][args.qsa_index]
        changed=json.loads(args.candidate_report.read_text())['loss']['qsa_sums'][args.qsa_index]
        report['previous_full_run']={'qsa_index':args.qsa_index,'baseline':reference,'shared':changed,
            'baseline_reproduced_bitwise':bitwise(torch.tensor(reference,dtype=torch.float32),results['baseline'][0].cpu()),
            'shared_reproduced_bitwise':bitwise(torch.tensor(changed,dtype=torch.float32),results['shared'][0].cpu())}
    if args.benchmark_precast:
        exact=(bitwise(results['baseline'][0],results['precast'][0]) and
               all(bitwise(x,y) for x,y in zip(results['baseline'][1],results['precast'][1],strict=True)))
        prior=report.get('previous_full_run')
        if not exact or not all(repeat_exact.values()) or (prior is not None and not prior['baseline_reproduced_bitwise']):
            report['precast_benchmark']={'status':'NOT_RUN_STRICT_OR_REPLAY_GATE_FAILED'}
        else:
            staged=dict(a)
            for key in ('index_q','teacher_q','teacher_k'):staged[key]=a[key].to(args.device)
            staged['index_keys']=[x.to(args.device) for x in a['index_keys']]
            del results,repeated
            torch.cuda.synchronize()
            timings={'baseline':[],'precast':[]};event_spans={'baseline':[],'precast':[]};peaks={'baseline':[],'precast':[]}
            for iteration in range(13):
                order=('baseline','precast') if iteration%2==0 else ('precast','baseline')
                for name in order:
                    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                    begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                    started=time.perf_counter();begin.record();value=reproduce(staged,args.device,name);end.record()
                    torch.cuda.synchronize();elapsed=time.perf_counter()-started
                    peak=torch.cuda.max_memory_allocated();span=begin.elapsed_time(end)/1000
                    del value
                    if iteration>=3:timings[name].append(elapsed);event_spans[name].append(span);peaks[name].append(peak)
            report['precast_benchmark']={'status':'SYNTHETIC_CAPTURED_INPUT_ONLY','warmups':3,'repeats':10,
                'wall_seconds':timings,'cuda_event_span_seconds':event_spans,'peak_allocated_bytes':peaks,
                'median_wall_seconds':{k:statistics.median(v) for k,v in timings.items()}}
    print(json.dumps(report,sort_keys=True,allow_nan=False))
    if not all(repeat_exact.values()):raise SystemExit(1)


if __name__=='__main__':main()
