"""CPU-only RNG/scheduling counterexamples, not TE, MFSDP or a performance test.

The fake zero-dropout attention deliberately advances an explicit CPU generator
once per invocation to model the observed *shape* of the issue, not CUDA's
Philox offset. Gather counters are callbacks only; no FSDP or network occurs.
"""
from __future__ import annotations

import torch


def _zero_dropout_native(x,generator,*,events):
    # Simulated native call's state advancement: it is not an implementation
    # of Transformer Engine or a recommendation to insert random draws.
    torch.rand((),generator=generator)
    events.append(('attention',tuple(x.shape)))
    return x


def _stochastic(x,generator,*,events):
    mask=(torch.rand(x.shape,generator=generator,dtype=x.dtype)>=0.5).to(x.dtype)
    events.append(('stochastic',tuple(x.shape)))
    return x*mask


def _inputs():
    xs=[torch.tensor([[1.+j,2.],[3.,4.+j]],dtype=torch.float64) for j in range(4)]
    masks=[torch.tensor([[1.],[float(j%2)]],dtype=torch.float64) for j in range(4)]
    return xs,masks


def run(mode,*,seed=481,stochastic=False):
    if mode not in ('baseline','retain','longpack','reordered'):
        raise ValueError('unknown schedule')
    generator=torch.Generator(device='cpu').manual_seed(seed)
    weight=torch.tensor([[0.5,-0.25],[0.125,0.75]],dtype=torch.float64,requires_grad=True)
    xs,masks=_inputs();events=[];gathers=0
    def gather():
        nonlocal gathers
        gathers+=1
        return weight
    if mode=='baseline':
        outputs=[]
        for x in xs:
            y=_zero_dropout_native(x@gather(),generator,events=events)
            outputs.append(_stochastic(y,generator,events=events) if stochastic else y)
    elif mode=='retain':
        # Exact original microbatch ordering and identical primitive shapes;
        # one pretend materialization is retained across the four calls.
        held=gather();outputs=[]
        for x in xs:
            y=_zero_dropout_native(x@held,generator,events=events)
            outputs.append(_stochastic(y,generator,events=events) if stochastic else y)
    elif mode=='longpack':
        if stochastic:raise ValueError('use reordered for the stochastic counterexample')
        packed=_zero_dropout_native(torch.cat(xs)@gather(),generator,events=events)
        outputs=list(packed.split([len(x) for x in xs]))
    else:
        if not stochastic:raise ValueError('reordered fixture requires stochastic=True')
        held=gather()
        # Counterexample: layer-major execution uses the same number of random
        # draws, but changes their assignment to the following stochastic op.
        stage=[_zero_dropout_native(x@held,generator,events=events) for x in xs]
        outputs=[_stochastic(y,generator,events=events) for y in stage]
    denominator=sum(int(mask.sum()) for mask in masks)
    loss=sum((y.square()*mask).sum() for y,mask in zip(outputs,masks,strict=True))/denominator
    loss.backward()
    final_rng=generator.get_state().clone()
    # Probe the next caller's stochastic draw without modifying saved state.
    next_value=float(torch.rand((),generator=generator))
    return {'outputs':[x.detach().clone() for x in outputs], 'loss':loss.detach().clone(),
            'gradient':weight.grad.detach().clone(), 'rng_after':final_rng,'next_value':next_value,
            'simulated_gathers':gathers,'events':events}


def adam_first_update(parameter,gradient,*,lr=0.001,eps=1e-8):
    """Actual CPU FP32 AdamW first step for a tiny scalar diagnostic."""
    p=torch.tensor([parameter],dtype=torch.float32,requires_grad=True)
    opt=torch.optim.AdamW([p],lr=lr,weight_decay=0.,betas=(.9,.95),eps=eps)
    p.grad=torch.tensor([gradient],dtype=torch.float32);opt.step()
    return float(p.detach()[0])
