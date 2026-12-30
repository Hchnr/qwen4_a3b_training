"""CPU-only grouped-microbatch scheduling experiment, not a Flash model.

The hypothetical gather counters are callbacks, not actual collectives or a
GPU performance metric. Each grouped layer checkpoint materializes parameters
once in forward and once in backward, then recomputes each sample separately.
No production FSDP parameters are modified or accessed by this experiment.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import json

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class Counter:
    forward: int = 0
    backward: int = 0


def _layer(x, mask, dense, experts, router, indexer):
    # Twelve trainable experts and true top-10 selection, no expert dropping.
    scores = x @ router
    values, selection = torch.topk(scores, 10, dim=-1, sorted=True)
    weights = values.softmax(dim=-1)
    all_outputs = torch.einsum('sh,ehd->sed', x, experts)
    chosen = all_outputs.gather(1, selection.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
    out = torch.tanh(x @ dense + (chosen * weights.unsqueeze(-1)).sum(dim=1))
    # An independently trainable indexer objective, masked on real tokens.
    index_loss = ((x @ indexer).square() * mask).sum()
    return out, index_loss


class GroupedLayer(torch.autograd.Function):
    """Checkpoint one layer for N independent sequences, recompute as a group."""

    @staticmethod
    def forward(ctx, counter, n, *args):
        xs, masks, params = args[:n], args[n:2*n], args[2*n:]
        if n < 1 or len(params) != 4:
            raise ValueError('invalid grouped layer arity')
        ctx.n = n
        ctx.counter = counter
        ctx.save_for_backward(*xs, *masks, *params)
        counter.forward += 1
        pairs = [_layer(x, mask, *params) for x, mask in zip(xs, masks, strict=True)]
        return tuple(y for y, _ in pairs) + tuple(aux for _, aux in pairs)

    @staticmethod
    def backward(ctx, *output_gradients):
        n = ctx.n
        saved = ctx.saved_tensors
        xs, masks, params = saved[:n], saved[n:2*n], saved[2*n:]
        output_grads, aux_grads = output_gradients[:n], output_gradients[n:]
        ctx.counter.backward += 1
        input_grads = []
        param_grads = [None] * len(params)
        # Preserve independent-sequence execution; no mixing across documents.
        for x, mask, dy, da in zip(xs, masks, output_grads, aux_grads, strict=True):
            x_var = x.detach().requires_grad_(True)
            p_vars = [p.detach().requires_grad_(True) for p in params]
            with torch.enable_grad():
                y, aux = _layer(x_var, mask, *p_vars)
                grads = torch.autograd.grad((y, aux), (x_var, *p_vars), (dy, da))
            input_grads.append(grads[0])
            for index, grad in enumerate(grads[1:]):
                param_grads[index] = grad if param_grads[index] is None else param_grads[index] + grad
        return (None, None, *input_grads, *((None,) * n), *param_grads)


class GroupedBlock(torch.autograd.Function):
    """Save only a block boundary, then replay its grouped layers in backward.

    The replay's GroupedLayer checkpoints retain one input per sequence per
    active layer and materialize its weights a second time in backward. This
    is a CPU scheduling model, not an implementation of real FSDP unsharding.
    """
    @staticmethod
    def forward(ctx, counters, n, depth, *args):
        xs, masks, params = args[:n], args[n:2*n], args[2*n:]
        if depth < 1 or len(counters) != depth or len(params) != depth*4:
            raise ValueError('invalid block arity')
        ctx.n, ctx.depth, ctx.counters = n, depth, counters
        ctx.save_for_backward(*xs, *masks, *params)
        xs=list(xs)
        aux=[x.new_zeros(()) for x in xs]
        for i in range(depth):
            counters[i].forward += 1
            pairs=[_layer(x,mask,*params[4*i:4*i+4])
                   for x,mask in zip(xs,masks,strict=True)]
            xs=[y for y,_ in pairs]
            aux=[old+item for old,(_,item) in zip(aux,pairs,strict=True)]
        return (*xs,*aux)

    @staticmethod
    def backward(ctx, *output_grads):
        n=ctx.n
        saved=ctx.saved_tensors
        xs, masks, params=saved[:n],saved[n:2*n],saved[2*n:]
        x_vars=[x.detach().requires_grad_(True) for x in xs]
        p_vars=[p.detach().requires_grad_(True) for p in params]
        with torch.enable_grad():
            ys=x_vars
            aux=[x.new_zeros(()) for x in ys]
            for i in range(ctx.depth):
                result=GroupedLayer.apply(ctx.counters[i],n,*ys,*masks,*p_vars[4*i:4*i+4])
                ys=list(result[:n])
                aux=[old+value for old,value in zip(aux,result[n:],strict=True)]
            grads=torch.autograd.grad((*ys,*aux),(*x_vars,*p_vars),output_grads)
        return (None,None,None,*grads[:n],*((None,)*n),*grads[n:])


class TinyLayer(nn.Module):
    def __init__(self, hidden, experts, dtype):
        super().__init__()
        if experts < 10:
            raise ValueError('top-10 requires at least 10 experts')
        self.dense = nn.Parameter(torch.randn(hidden, hidden, dtype=dtype) / hidden ** .5)
        self.experts = nn.Parameter(torch.randn(experts, hidden, hidden, dtype=dtype) / hidden ** .5)
        self.router = nn.Parameter(torch.randn(hidden, experts, dtype=dtype) / hidden ** .5)
        self.indexer = nn.Parameter(torch.randn(hidden, dtype=dtype) / hidden ** .5)
        self.counter = Counter()

    def forward_group(self, xs, masks):
        n = len(xs)
        outputs = GroupedLayer.apply(self.counter, n, *xs, *masks,
                                     self.dense, self.experts, self.router, self.indexer)
        return list(outputs[:n]), list(outputs[n:])


class TinyModel(nn.Module):
    def __init__(self, *, depth=3, hidden=8, vocab=19, dtype=torch.float64):
        super().__init__()
        self.embedding = nn.Embedding(vocab, hidden, dtype=dtype)
        self.vision = nn.Linear(hidden, hidden, bias=False, dtype=dtype)
        self.layers = nn.ModuleList(TinyLayer(hidden, 12, dtype) for _ in range(depth))
        self.head = nn.Linear(hidden, vocab, bias=False, dtype=dtype)
        self.mtp = nn.Linear(hidden, vocab, bias=False, dtype=dtype)

    def forward_group(self, batches, *, block_size=0):
        masks = [batch['mask'] for batch in batches]
        xs = [self.embedding(batch['ids']) + self.vision(batch['pixels']) for batch in batches]
        index_losses = [[] for _ in batches]
        blocks = [self.layers[i:i+block_size] for i in range(0,len(self.layers),block_size)] if block_size else [[x] for x in self.layers]
        for block in blocks:
            if block_size:
                params=[p for layer in block for p in (layer.dense,layer.experts,layer.router,layer.indexer)]
                outputs=GroupedBlock.apply([layer.counter for layer in block],len(xs),len(block),*xs,*masks,*params)
                xs, aux = list(outputs[:len(xs)]), list(outputs[len(xs):])
            else:
                xs, aux = block[0].forward_group(xs, masks)
            for losses, loss in zip(index_losses, aux, strict=True):
                losses.append(loss)
        return [(self.head(x), self.mtp(x), losses) for x, losses in zip(xs, index_losses, strict=True)]


def make_batches(*, count=4, seq=8, hidden=8, vocab=19, dtype=torch.float64):
    generator = torch.Generator().manual_seed(410)
    result=[]
    for i in range(count):
        ids=torch.randint(vocab, (seq,), generator=generator)
        labels=torch.randint(vocab, (seq,), generator=generator)
        pixels=torch.randn(seq, hidden, generator=generator, dtype=dtype)
        # Two padded positions and alternating prompt/assistant supervision.
        mask=torch.ones(seq, dtype=dtype); mask[-2:]=0
        supervised=mask.clone(); supervised[(i % 2)::3]=0
        mtp_mask=supervised.clone(); mtp_mask[-1]=0
        result.append({'ids':ids, 'labels':labels, 'pixels':pixels, 'mask':mask,
                       'supervised':supervised, 'mtp_mask':mtp_mask})
    return result


def update(model, batches, *, grouped, optim, block_size=0):
    ce_count=sum(b['supervised'].sum() for b in batches)
    mtp_count=sum(b['mtp_mask'].sum() for b in batches)
    index_count=sum(b['mask'].sum() for b in batches)*len(model.layers)
    model.zero_grad(set_to_none=True)
    totals=[]
    chunks=[batches] if grouped else [[b] for b in batches]
    for chunk in chunks:
        outputs=model.forward_group(chunk,block_size=block_size)
        total=None
        for b, (logits, mtp, aux) in zip(chunk, outputs, strict=True):
            ce=(F.cross_entropy(logits, b['labels'], reduction='none')*b['supervised']).sum()/ce_count
            shifted=torch.roll(b['labels'], shifts=-1)
            next_loss=(F.cross_entropy(mtp, shifted, reduction='none')*b['mtp_mask']).sum()/mtp_count
            loss=ce+next_loss+sum(aux)/index_count
            total=loss if total is None else total+loss
        totals.append(float(total.detach()))
        total.backward()
    grads={name:p.grad.detach().clone() for name,p in model.named_parameters()}
    optim.step()
    states={name:{key:(value.detach().clone() if isinstance(value,torch.Tensor) else value)
                  for key,value in optim.state[p].items()} for name,p in model.named_parameters()}
    return sum(totals), grads, states


def compare(*, dtype=torch.float64, block_size=0):
    torch.manual_seed(2026)
    baseline=TinyModel(dtype=dtype)
    grouped=copy.deepcopy(baseline)
    batches=make_batches(dtype=dtype)
    optim_a=torch.optim.AdamW(baseline.parameters(),lr=1e-3,weight_decay=.1)
    optim_b=torch.optim.AdamW(grouped.parameters(),lr=1e-3,weight_decay=.1)
    # Compare every gradient, BF/math parameter and moment, not just a digest.
    atol=1e-11 if dtype==torch.float64 else 2e-5
    rtol=1e-10 if dtype==torch.float64 else 2e-4
    for _ in range(2):
        a, ga, sa=update(baseline,batches,grouped=False,optim=optim_a)
        b, gb, sb=update(grouped,batches,grouped=True,optim=optim_b,block_size=block_size)
        torch.testing.assert_close(torch.tensor(a,dtype=torch.float64),torch.tensor(b,dtype=torch.float64),atol=atol,rtol=rtol)
        for (name,p),(name2,p2) in zip(baseline.named_parameters(),grouped.named_parameters(),strict=True):
            assert name==name2
            torch.testing.assert_close(ga[name],gb[name],atol=atol,rtol=rtol)
            torch.testing.assert_close(p,p2,atol=atol,rtol=rtol)
            for key in ('step','exp_avg','exp_avg_sq'):
                torch.testing.assert_close(sa[name][key],sb[name][key],atol=atol,rtol=rtol)
    return {'dtype':str(dtype),'microbatches':len(batches),'num_layers':len(baseline.layers),
            'loss':a,'parameters_checked':len(ga),'updates':2,'block_size':block_size,
            'logical_materializations_per_layer':{'baseline':vars(baseline.layers[0].counter),
                                                   'grouped':vars(grouped.layers[0].counter)},
            'scope':'CPU tiny synthetic top-10, no FSDP/NCCL/GPU/MFU; logical counts only'}


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps([compare(dtype=dtype,block_size=size)
                      for dtype in (torch.float64,torch.float32) for size in (0,2)],indent=2))
