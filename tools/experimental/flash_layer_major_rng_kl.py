"""CPU/Gloo 13-KL normalization and dropout replay scheduling contract.

Synthetic logits, not the production QSA kernel. Deterministic RNG reservation
covers only the toy CPU dropout calls; real CUDA/TE RNG trackers are not covered.
"""
from __future__ import annotations
import json
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
import torch.nn.functional as F

HEADS=13
TRUNK=12
BLOCK=4
DROP=.25


def query_mask(seq,segments,*,device):
    """Mock packed geometry: 12 trunk heads, one shifted MTP head."""
    if type(seq) is not int or seq<=0 or not segments or any(type(n) is not int or n<=0 for n in segments) or sum(segments)>seq:
        raise ValueError('invalid packed segments or padding')
    mask=torch.zeros(seq,HEADS,dtype=torch.bool,device=device)
    cursor=0
    for length in segments:
        end=cursor+length
        if length>=BLOCK:
            mask[cursor+BLOCK-1:end,:TRUNK]=True
        if length>BLOCK:
            mask[cursor+BLOCK:end,TRUNK]=True
        cursor=end
    return mask


def mock_kl_sums(hidden,teacher,weight,segments):
    """Return 13 independent KL numerators and query counts.

    The teacher is explicitly detached and float precision follows the model;
    production QSA block selection/teacher construction is intentionally absent.
    """
    seq,width=hidden.shape
    if teacher.ndim!=3 or teacher.shape[:2]!=(seq,HEADS) or weight.ndim!=3 or weight.shape[:2]!=(HEADS,width) or teacher.shape[2]!=weight.shape[2]:
        raise ValueError('QSA mock expects hidden[S,H], teacher[S,13,C], weight[13,H,C]')
    valid=query_mask(seq,segments,device=hidden.device)
    student=torch.einsum('si,hic->shc',hidden,weight)
    terms=F.kl_div(F.log_softmax(student,dim=-1),F.softmax(teacher.detach(),dim=-1),reduction='none').sum(dim=-1)
    return (terms*valid).sum(dim=0),valid.sum(dim=0)


def reserve_states(inputs,depth):
    """Reserve the sample-major CPU dropout sequence without advancing caller RNG."""
    states=[]
    with torch.random.fork_rng(devices=[]):
        for x in inputs:
            row=[]
            for _ in range(depth):
                row.append(torch.random.get_rng_state().clone())
                F.dropout(torch.ones_like(x),p=DROP,training=True)
            states.append(row)
        end=torch.random.get_rng_state().clone()
    return states,end


def replay_dropout(x,state):
    with torch.random.fork_rng(devices=[]):
        torch.random.set_rng_state(state)
        return F.dropout(x,p=DROP,training=True)


class SeededLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx,states,n,*args):
        xs,weight=args[:n],args[-1]
        if len(args)!=n+1 or len(states)!=n:raise ValueError('invalid RNG replay arity')
        ctx.n=n;ctx.states=[s.clone() for s in states]
        ctx.save_for_backward(*xs,weight)
        return tuple(torch.tanh(replay_dropout(x,state)@weight) for x,state in zip(xs,states,strict=True))

    @staticmethod
    def backward(ctx,*grad_outputs):
        xs,weight=ctx.saved_tensors[:-1],ctx.saved_tensors[-1]
        input_grads=[];weight_grad=None
        for x,state,dy in zip(xs,ctx.states,grad_outputs,strict=True):
            xv=x.detach().requires_grad_(True);wv=weight.detach().requires_grad_(True)
            with torch.enable_grad():
                y=torch.tanh(replay_dropout(xv,state)@wv)
                gx,gw=torch.autograd.grad(y,(xv,wv),dy)
            input_grads.append(gx)
            weight_grad=gw if weight_grad is None else weight_grad+gw
        return (None,None,*input_grads,weight_grad)


class TinyKL(nn.Module):
    def __init__(self,*,dtype):
        super().__init__()
        self.layers=nn.ParameterList(nn.Parameter(torch.randn(8,8,dtype=dtype)*.1) for _ in range(3))
        self.indexer=nn.Parameter(torch.randn(HEADS,8,5,dtype=dtype)*.1)


def data(rank,dtype):
    generator=torch.Generator().manual_seed(1127+rank)
    patterns=(((6,), (2,5), (3,3), (1,7)) if rank==0 else ((5,), (4,3), (1,6), (7,)))
    samples=[]
    for segments in patterns:
        x=torch.randn(8,8,dtype=dtype,generator=generator)
        teacher=torch.randn(8,HEADS,5,dtype=dtype,generator=generator).requires_grad_(True)
        samples.append((x,teacher,segments))
    return samples


def run_update(model,opt,samples,*,grouped,states):
    counts=torch.zeros(HEADS,dtype=torch.int64)
    for x,_,segments in samples:counts+=query_mask(x.shape[0],segments,device=x.device).sum(dim=0)
    dist.all_reduce(counts)
    if counts.shape!=(HEADS,) or bool((counts<=0).any()):raise ValueError('invalid global QSA count')
    model.zero_grad(set_to_none=True)
    losses=torch.zeros(HEADS,dtype=torch.float64)
    if grouped:
        xs=[sample[0] for sample in samples]
        for layer,weight in enumerate(model.layers):
            xs=list(SeededLayer.apply([row[layer] for row in states],len(xs),*xs,weight))
        terms=[]
        for hidden,(_,teacher,segments) in zip(xs,samples,strict=True):
            numerator,_=mock_kl_sums(hidden,teacher,model.indexer,segments)
            losses+=numerator.detach().to(torch.float64)/counts
            terms.append((numerator/counts).sum())
        sum(terms).backward()
    else:
        for x,teacher,segments in samples:
            for weight in model.layers:
                x=torch.tanh(F.dropout(x,p=DROP,training=True)@weight)
            numerator,_=mock_kl_sums(x,teacher,model.indexer,segments)
            losses+=numerator.detach().to(torch.float64)/counts
            (numerator/counts).sum().backward()
    for p in model.parameters():dist.all_reduce(p.grad)
    dist.all_reduce(losses)
    grads={name:p.grad.detach().clone() for name,p in model.named_parameters()}
    for h in range(HEADS):
        if not bool(torch.isfinite(grads['indexer'][h]).all()) or not bool(grads['indexer'][h].abs().sum()>0):
            raise AssertionError(f'indexer {h} lacks finite nonzero gradient')
    if any(t.grad is not None for _,t,_ in samples):raise AssertionError('teacher not detached')
    opt.step()
    states={n:{k:v.detach().clone() for k,v in opt.state[p].items()} for n,p in model.named_parameters()}
    return losses,grads,states,counts


def worker(rank,world_size,init_file,result_dir):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file://'+init_file,rank=rank,world_size=world_size)
    try:
        dtype=torch.float32
        torch.manual_seed(703);ref=TinyKL(dtype=dtype)
        torch.manual_seed(703);grouped=TinyKL(dtype=dtype)
        oa=torch.optim.AdamW(ref.parameters(),lr=1e-3,weight_decay=.1)
        ob=torch.optim.AdamW(grouped.parameters(),lr=1e-3,weight_decay=.1)
        samples=data(rank,dtype)
        torch.manual_seed(2903+rank)
        max_difference=0.0
        for step in range(1,3):
            before=torch.random.get_rng_state().clone()
            states,expected_end=reserve_states([x for x,_,_ in samples],len(ref.layers))
            if not torch.equal(before,torch.random.get_rng_state()):raise AssertionError('RNG reservation advanced RNG')
            a,ga,sa,counts=run_update(ref,oa,samples,grouped=False,states=states)
            if not torch.equal(expected_end,torch.random.get_rng_state()):raise AssertionError('reference RNG state mismatch')
            b,gb,sb,counts2=run_update(grouped,ob,samples,grouped=True,states=states)
            if not torch.equal(expected_end,torch.random.get_rng_state()):raise AssertionError('replay advanced RNG')
            torch.testing.assert_close(counts,counts2,rtol=0,atol=0)
            torch.testing.assert_close(a,b,rtol=2e-4,atol=2e-5)
            for (name,pa),(name2,pb) in zip(ref.named_parameters(),grouped.named_parameters(),strict=True):
                assert name==name2
                max_difference=max(max_difference,float((ga[name]-gb[name]).abs().max()))
                torch.testing.assert_close(ga[name],gb[name],rtol=2e-4,atol=2e-5)
                torch.testing.assert_close(pa,pb,rtol=2e-4,atol=2e-5)
                for k in ('step','exp_avg','exp_avg_sq'):
                    torch.testing.assert_close(sa[name][k],sb[name][k],rtol=2e-4,atol=2e-5)
        result={'rank':rank,'updates':2,'global_qsa_counts':counts.tolist(),
                'all_13_indexer_grads_nonzero':True,'teacher_detached':True,
                'dropout_replay_preserved_rng':True,'max_grad_abs_difference':max_difference,
                'scope':'synthetic CPU Gloo WORLD2, CPU dropout, mock KL; no actual QSA, TE, CUDA or MFU'}
        Path(result_dir,f'rank-{rank}.json').write_text(json.dumps(result,indent=2))
    finally:dist.destroy_process_group()


if __name__=='__main__':
    with tempfile.TemporaryDirectory(prefix='flash-layer-rng-kl-') as tmp:
        mp.spawn(worker,args=(2,str(Path(tmp)/'init'),tmp),nprocs=2,join=True)
        print(json.dumps([json.loads(Path(tmp,f'rank-{r}.json').read_text()) for r in range(2)],indent=2))
