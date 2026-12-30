"""Two-rank CPU/Gloo experiment for grouped-layer scheduling.

Uses actual Gloo all-gather and full-gradient all-reduce + local slice, but is
NOT Megatron FSDP, NCCL, EP, a FlashNext model, or a GPU performance test.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
import torch.nn.functional as F

from flash_layer_major_tiny import TinyModel, _layer, make_batches


class Counts:
    def __init__(self):
        self.gathers=0
        self.reductions=0


class FP32MasterAdamW:
    """BF16 compute weights with FP32 CPU master, m and v; diagnostic only."""
    def __init__(self, named_parameters, *, fp32_shard_proxy=False, fp32_all_proxy=False):
        named=list(named_parameters)
        self.params=[p for _,p in named]
        self.proxy_shards={p for name,p in named if fp32_all_proxy or (fp32_shard_proxy and name.startswith('shards.'))}
        self.masters={p:nn.Parameter(p.detach().to(device='cpu',dtype=torch.float32).clone()) for p in self.params}
        self.optimizer=torch.optim.AdamW(list(self.masters.values()),lr=1e-3,weight_decay=.1,fused=True)

    def step(self):
        with torch.no_grad():
            for p in self.params:
                self.masters[p].grad=None if p.grad is None else p.grad.detach().to(device='cpu',dtype=torch.float32).clone()
            self.optimizer.step()
            for p in self.params:
                target=self.masters[p].to(device=p.device,dtype=p.dtype)
                if p in self.proxy_shards:
                    # FP32 autograd proxy, but the next compute sees the same
                    # BF16 rounding as a BF16 model shard copied from master.
                    target=target.to(torch.bfloat16).to(p.dtype)
                p.copy_(target)

    def state_for(self,p):
        master=self.masters[p]
        return {'master':master.detach().clone(),**{k:v.detach().clone() for k,v in self.optimizer.state[master].items()}}


def _materialize(shard, counts):
    gathered=[torch.empty_like(shard) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered,shard)
    counts.gathers+=1
    return torch.cat(gathered)


def _views(flat, shapes):
    result=[]; cursor=0
    for shape in shapes:
        count=1
        for s in shape: count*=s
        result.append(flat[cursor:cursor+count].view(shape))
        cursor+=count
    if cursor != flat.numel(): raise RuntimeError('inexact full-shard shape')
    return result


class ShardedLayer(torch.autograd.Function):
    """One layer's grouped microbatches; GPU/FSDP hooks are not involved."""
    @staticmethod
    def forward(ctx, n, shapes, counts, *args):
        xs,masks,shard=args[:n],args[n:2*n],args[-1]
        if len(args)!=2*n+1: raise ValueError('invalid grouped inputs')
        ctx.n,ctx.shapes,ctx.counts=n,shapes,counts
        ctx.save_for_backward(*xs,*masks,shard)
        full=_materialize(shard.to(dtype=xs[0].dtype),counts)
        params=_views(full,shapes)
        pairs=[_layer(x,mask,*params) for x,mask in zip(xs,masks,strict=True)]
        return (*[y for y,_ in pairs],*[a for _,a in pairs])

    @staticmethod
    def backward(ctx,*output_grads):
        n=ctx.n
        xs,masks,shard=ctx.saved_tensors[:n],ctx.saved_tensors[n:2*n],ctx.saved_tensors[-1]
        full=_materialize(shard.to(dtype=xs[0].dtype),ctx.counts)
        total_grad=torch.zeros_like(full,dtype=shard.dtype)
        input_grads=[]
        for x,mask,dy,da in zip(xs,masks,output_grads[:n],output_grads[n:],strict=True):
            xv=x.detach().requires_grad_(True)
            pv=full.detach().requires_grad_(True)
            with torch.enable_grad():
                y,a=_layer(xv,mask,*_views(pv,ctx.shapes))
                gx,gp=torch.autograd.grad((y,a),(xv,pv),(dy,da))
            input_grads.append(gx);total_grad+=gp.to(dtype=total_grad.dtype)
        # Correct but intentionally bandwidth-inefficient Gloo mock: real code
        # must reduce-scatter the full partial gradient and respect FSDP streams.
        dist.all_reduce(total_grad)
        ctx.counts.reductions+=1
        rank=dist.get_rank();size=dist.get_world_size()
        local_grad=total_grad.chunk(size)[rank].contiguous()
        return (None,None,None,*input_grads,*((None,)*n),local_grad)


class ShardedBlock(torch.autograd.Function):
    @staticmethod
    def forward(ctx,n,shapes,counts,*args):
        depth=len(shapes)
        xs,masks,shards=args[:n],args[n:2*n],args[2*n:]
        if depth<1 or len(shards)!=depth: raise ValueError('invalid block')
        ctx.n,ctx.shapes,ctx.counts=n,shapes,counts
        ctx.save_for_backward(*xs,*masks,*shards)
        xs=list(xs);aux=[x.new_zeros(()) for x in xs]
        for i,(shard,shape) in enumerate(zip(shards,shapes,strict=True)):
            params=_views(_materialize(shard.to(dtype=xs[0].dtype),counts[i]),shape)
            pairs=[_layer(x,mask,*params) for x,mask in zip(xs,masks,strict=True)]
            xs=[y for y,_ in pairs]
            aux=[old+a for old,(_,a) in zip(aux,pairs,strict=True)]
        return (*xs,*aux)

    @staticmethod
    def backward(ctx,*output_grads):
        n=ctx.n
        xs=ctx.saved_tensors[:n];masks=ctx.saved_tensors[n:2*n];shards=ctx.saved_tensors[2*n:]
        xvars=[x.detach().requires_grad_(True) for x in xs]
        svars=[s.detach().requires_grad_(True) for s in shards]
        with torch.enable_grad():
            ys=xvars;aux=[x.new_zeros(()) for x in ys]
            for i,shard in enumerate(svars):
                result=ShardedLayer.apply(n,ctx.shapes[i],ctx.counts[i],*ys,*masks,shard)
                ys=list(result[:n]);aux=[old+a for old,a in zip(aux,result[n:],strict=True)]
            gradients=torch.autograd.grad((*ys,*aux),(*xvars,*svars),output_grads)
        return (None,None,None,*gradients[:n],*((None,)*n),*gradients[n:])


class ShardedTiny(nn.Module):
    def __init__(self,dtype,*,fp32_shard_proxy=False,fp32_all_proxy=False):
        super().__init__()
        base=TinyModel(dtype=dtype)
        if fp32_all_proxy:base=base.float()
        self.compute_dtype=dtype
        self.fp32_all_proxy=fp32_all_proxy
        self.embedding,self.vision,self.head,self.mtp=base.embedding,base.vision,base.head,base.mtp
        self.shapes=[];self.shards=nn.ParameterList();self.counts=[]
        for layer in base.layers:
            pieces=[layer.dense,layer.experts,layer.router,layer.indexer]
            self.shapes.append(tuple(tuple(x.shape) for x in pieces))
            full=torch.cat([p.detach().reshape(-1) for p in pieces])
            if full.numel()%dist.get_world_size(): raise ValueError('test requires even shards')
            shard=full.chunk(dist.get_world_size())[dist.get_rank()].clone()
            self.shards.append(nn.Parameter(shard.float() if (fp32_shard_proxy or fp32_all_proxy) else shard))
            self.counts.append(Counts())

    def forward_group(self,batches,block_size):
        masks=[b['mask'] for b in batches]
        if self.fp32_all_proxy:
            xs=[F.embedding(b['ids'],self.embedding.weight.to(self.compute_dtype))
                + F.linear(b['pixels'],self.vision.weight.to(self.compute_dtype)) for b in batches]
        else:
            xs=[self.embedding(b['ids'])+self.vision(b['pixels']) for b in batches]
        if any(x.dtype!=self.compute_dtype for x in xs):
            raise RuntimeError('compute activations lost the requested dtype')
        aux=[x.new_zeros(()) for x in xs]
        if block_size:
            for i in range(0,len(self.shards),block_size):
                j=min(i+block_size,len(self.shards))
                out=ShardedBlock.apply(len(xs),self.shapes[i:j],self.counts[i:j],*xs,*masks,*list(self.shards[i:j]))
                xs=list(out[:len(xs)]);aux=[old+v for old,v in zip(aux,out[len(xs):],strict=True)]
        else:
            for i,shard in enumerate(self.shards):
                out=ShardedLayer.apply(len(xs),self.shapes[i],self.counts[i],*xs,*masks,shard)
                xs=list(out[:len(xs)]);aux=[old+v for old,v in zip(aux,out[len(xs):],strict=True)]
        if self.fp32_all_proxy:
            return [(F.linear(x,self.head.weight.to(self.compute_dtype)),
                     F.linear(x,self.mtp.weight.to(self.compute_dtype)),a)
                    for x,a in zip(xs,aux,strict=True)]
        return [(self.head(x),self.mtp(x),a) for x,a in zip(xs,aux,strict=True)]


def _update(model,optimizer,batches,grouped):
    local=torch.tensor([sum(float(b['supervised'].sum()) for b in batches),
                        sum(float(b['mtp_mask'].sum()) for b in batches),
                        sum(float(b['mask'].sum()) for b in batches)*len(model.shards)],dtype=torch.float64,device=model.shards[0].device)
    dist.all_reduce(local)
    model.zero_grad(set_to_none=True)
    total=0.0
    for chunk in ([batches] if grouped else [[b] for b in batches]):
        loss=None
        for b,(head,mtp,aux) in zip(chunk,model.forward_group(chunk,2 if grouped else 0),strict=True):
            ce=(F.cross_entropy(head,b['labels'],reduction='none')*b['supervised']).sum()/local[0]
            next_loss=(F.cross_entropy(mtp,torch.roll(b['labels'],-1),reduction='none')*b['mtp_mask']).sum()/local[1]
            value=ce+next_loss+aux/local[2]
            loss=value if loss is None else loss+value
        total+=float(loss.detach())
        loss.backward()
    # Ordinary replica parameters are summed once here. Sharded params already
    # reduced in ShardedLayer.backward; this is not a real FSDP API.
    for name,p in model.named_parameters():
        if not name.startswith('shards.'):
            dist.all_reduce(p.grad)
    # Replicated weights count only once; each local shard contributes once.
    norm_squared=torch.zeros((),dtype=torch.float64,device=model.shards[0].device)
    for name,p in model.named_parameters():
        if name.startswith('shards.') or dist.get_rank()==0:
            norm_squared+=(p.grad.to(torch.float64).square()).sum()
    dist.all_reduce(norm_squared)
    clip_factor=min(1.0,.05/(float(norm_squared.sqrt())+1e-6))
    for p in model.parameters():
        p.grad.mul_(clip_factor)
    grads={n:p.grad.detach().clone() for n,p in model.named_parameters()}
    optimizer.step()
    states={n:(optimizer.state_for(p) if isinstance(optimizer,FP32MasterAdamW)
               else {k:v.detach().clone() for k,v in optimizer.state[p].items()})
            for n,p in model.named_parameters()}
    return total,grads,states,clip_factor


def validate_backend(backend,dtype_name):
    """Pure CPU argument gate; it does not allocate CUDA or prove availability."""
    if backend not in ('gloo','nccl'):
        raise ValueError('unsupported backend')
    if backend=='nccl' and dtype_name!='bfloat16':
        raise ValueError('NCCL diagnostic requires explicit BF16')


def worker(rank,world_size,init_file,result_dir):
    os.environ['OMP_NUM_THREADS']='1'
    torch.set_num_threads(1)
    backend=os.environ.get('FLASH_TINY_BACKEND','gloo')
    validate_backend(backend,os.environ.get('FLASH_TINY_DTYPE'))
    if backend=='nccl':
        torch.cuda.set_device(rank)
    device=torch.device('cuda',rank) if backend=='nccl' else torch.device('cpu')
    dist.init_process_group(backend,init_method='file://'+init_file,rank=rank,world_size=world_size)
    try:
        dtype={'bfloat16':torch.bfloat16,'float32':torch.float32,'float64':torch.float64}[os.environ.get('FLASH_TINY_DTYPE','float64')]
        shard_flag=os.environ.get('FLASH_TINY_FP32_SHARD_PROXY','0')
        all_flag=os.environ.get('FLASH_TINY_FP32_ALL_PROXY','0')
        if (shard_flag not in ('0','1') or all_flag not in ('0','1')
                or (shard_flag=='1' and all_flag=='1')
                or ((shard_flag=='1' or all_flag=='1') and dtype!=torch.bfloat16)):
            raise ValueError('FP32 proxy requires explicit BF16 and one 0/1 flag')
        fp32_shard_proxy=shard_flag=='1'
        fp32_all_proxy=all_flag=='1'
        atol,rtol=(1e-11,1e-10) if dtype==torch.float64 else (2e-5,2e-4)
        comparison=os.environ.get('FLASH_TINY_COMPARISON','ab')
        if comparison not in ('ab','baseline_aa','grouped_aa'):
            raise ValueError('unsupported comparison')
        a_grouped=comparison=='grouped_aa'
        b_grouped=comparison!='baseline_aa'
        torch.manual_seed(2026);a=ShardedTiny(dtype,fp32_shard_proxy=fp32_shard_proxy,fp32_all_proxy=fp32_all_proxy).to(device)
        torch.manual_seed(2026);b=ShardedTiny(dtype,fp32_shard_proxy=fp32_shard_proxy,fp32_all_proxy=fp32_all_proxy).to(device)
        oa=FP32MasterAdamW(a.named_parameters(),fp32_shard_proxy=fp32_shard_proxy,fp32_all_proxy=fp32_all_proxy) if dtype==torch.bfloat16 else torch.optim.AdamW(a.parameters(),lr=1e-3,weight_decay=.1)
        ob=FP32MasterAdamW(b.named_parameters(),fp32_shard_proxy=fp32_shard_proxy,fp32_all_proxy=fp32_all_proxy) if dtype==torch.bfloat16 else torch.optim.AdamW(b.parameters(),lr=1e-3,weight_decay=.1)
        batches=make_batches(dtype=dtype)
        for sample in batches:
            sample['ids']=(sample['ids']+rank)%19
            sample['labels']=(sample['labels']+rank)%19
            sample['pixels']=sample['pixels']+rank*.1
            for key in sample:sample[key]=sample[key].to(device)
        max_abs=0.0;failures=[];unequal_fields=[]
        def check(name,x,y,step):
            if not torch.equal(x.detach(),y.detach()):unequal_fields.append({'step':step,'name':name})
            x=x.detach().to(torch.float64);y=y.detach().to(torch.float64)
            diff=(x-y).abs()
            if not bool(torch.isfinite(x).all() and torch.isfinite(y).all()) or not bool((diff<=atol+rtol*x.abs()).all()):
                failures.append({'step':step,'name':name,'max_abs':float(diff.max()),'rtol':rtol,'atol':atol})
        for step in range(1,3):
            la,ga,sa,ca=_update(a,oa,batches,a_grouped)
            lb,gb,sb,cb=_update(b,ob,batches,b_grouped)
            if ca>=1 or cb>=1: raise AssertionError('clipping scenario not exercised')
            check('loss',torch.tensor(la,dtype=torch.float64),torch.tensor(lb,dtype=torch.float64),step)
            check('clip',torch.tensor(ca,dtype=torch.float64),torch.tensor(cb,dtype=torch.float64),step)
            for (name,pa),(name2,pb) in zip(a.named_parameters(),b.named_parameters(),strict=True):
                assert name==name2
                max_abs=max(max_abs,float((ga[name]-gb[name]).abs().max()))
                check('grad:'+name,ga[name],gb[name],step)
                check('weight:'+name,pa,pb,step)
                for k in (('master','step','exp_avg','exp_avg_sq') if dtype==torch.bfloat16 else ('step','exp_avg','exp_avg_sq')):
                    check(k+':'+name,sa[name][k],sb[name][k],step)
        state_dtypes=sorted({str(t.dtype) for state in sa.values() for t in state.values()})
        if dtype==torch.bfloat16 and state_dtypes!=['torch.float32']:
            raise AssertionError(f'Adam master/state is not FP32: {state_dtypes}')
        gradient_dtypes=sorted({str(t.dtype) for t in ga.values()})
        if fp32_all_proxy:
            if gradient_dtypes!=['torch.float32']:
                raise AssertionError(f'FP32 gradient proxy has wrong dtype: {gradient_dtypes}')
            for p in (*a.parameters(),*b.parameters()):
                if p.dtype!=torch.float32 or not torch.equal(p,p.to(torch.bfloat16).to(torch.float32)):
                    raise AssertionError('FP32 proxy is not exactly BF16-quantized after the update')
        result={'rank':rank,'backend':backend,'dtype':str(dtype),'comparison':comparison,'fp32_shard_proxy':fp32_shard_proxy,'fp32_all_proxy':fp32_all_proxy,'optimizer_state_dtypes':state_dtypes,'updates':2,'max_grad_abs_difference':max_abs,'clip_factor':ca,
                'gradient_dtypes':gradient_dtypes,'all_proxy_weights_bf16_quantized':fp32_all_proxy,
                'unequal_field_count':len(unequal_fields),'unequal_fields':unequal_fields,
                'status':'PASS' if not failures else 'FAIL','failure_count':len(failures),'failures':failures,
                'baseline':vars(a.counts[0]),'grouped_block':vars(b.counts[0]),
                'scope':'WORLD2 synthetic top10; no FSDP/EP/real model or MFU'}
        Path(result_dir,f'rank-{rank}.json').write_text(json.dumps(result,indent=2))
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    with tempfile.TemporaryDirectory(prefix='flash-layer-major-gloo-') as tmp:
        path=str(Path(tmp)/'init')
        mp.spawn(worker,args=(2,path,tmp),nprocs=2,join=True)
        results=[json.loads(Path(tmp,f'rank-{r}.json').read_text()) for r in range(2)]
        print(json.dumps(results,indent=2))
        if any(row['status']!='PASS' for row in results): sys.exit(2)
