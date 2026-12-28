#!/usr/bin/env python3
"""Independent CPU review of 4271c88; fake vision only, no model-quality claim."""
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
import json
import os

if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
    raise RuntimeError('Set CUDA_VISIBLE_DEVICES empty before running this CPU review')

import torch
from torch import nn
from qwen_sft.megatron.vision_dedup_validation import build_plan, transfer_for_validation, validation_forward

torch.set_num_threads(1)

class Vision(nn.Module):
    def __init__(self):
        super().__init__()
        self.config=SimpleNamespace(hidden_dropout=0.,attention_dropout=0.,
                                    context_parallel_size=1,deepstack_visual_indexes=[])
        self.spatial_merge_size=2
        self.w=nn.Parameter(torch.tensor([[1.]],dtype=torch.bfloat16))

    def forward(self,hidden_states,grid_thw):
        # Independently averaged 2x2 patch groups, then one BF16 matrix multiply.
        # Grid is consumed by the enclosing plan, and shape/ordering mirrors its merged outputs.
        return hidden_states.reshape(-1,4,1).mean(1) @ self.w, []

def make_input():
    # A has four patches, repeated twice. B has eight identical pixel rows but
    # different THW and must remain distinct: four merged tokens in total.
    return torch.ones(16,1,dtype=torch.float32),torch.tensor([[1,2,2],[1,2,2],[1,4,2]])

def require_error(f, needle):
    try:
        f()
    except RuntimeError as exc:
        if needle not in str(exc):
            raise AssertionError(f'wrong error: {exc}') from exc
    else:
        raise AssertionError(f'Expected guard {needle!r}')

def main():
    p,g=make_input(); plan=build_plan(p,g); bind=transfer_for_validation(plan,'cpu')
    try:
        plan.expand_indices=(1,)+plan.expand_indices[1:]
    except FrozenInstanceError:
        pass
    else:
        raise AssertionError('Plan accepted normal attribute replacement')
    object.__setattr__(plan,'expand_indices',(1,)+plan.expand_indices[1:])
    require_error(lambda:validation_forward(Vision().train(),bind,validation_only=True), 'canonical mapping changed')

    p,g=make_input();plan=build_plan(p,g)
    p.data=p.data.view(torch.int32)
    require_error(lambda:transfer_for_validation(plan,'cpu'),'source changed')

    p,g=make_input();plan=build_plan(p,g);bind=transfer_for_validation(plan,'cpu')
    bind.pixels.data=bind.pixels.data.view(torch.float16)
    require_error(lambda:validation_forward(Vision().train(),bind,validation_only=True),'device inputs changed')

    p,g=make_input();plan=build_plan(p,g);bind=transfer_for_validation(plan,'cpu')
    ref=Vision().train();candidate=Vision().train()
    baseline,_=ref(bind.pixels,bind.grid)
    output,_=validation_forward(candidate,bind,validation_only=True)
    assert torch.equal(baseline,output)
    upstream=torch.tensor([[256],[1],[-256],[0]],dtype=torch.bfloat16)
    baseline.backward(upstream);output.backward(upstream)
    b=float(ref.w.grad.item());c=float(candidate.w.grad.item())
    assert (b,c)==(1.,0.), f'BF16 results changed on this PyTorch/backend: native={b}, candidate={c}'
    print(json.dumps({'torch':torch.__version__,'device':'cpu','reviewed_commit':'4271c88',
        'mapping_and_source_device_metadata_guards':'PASS', 'forward_equal':True,
        'upstream_bf16':upstream.flatten().float().tolist(),
        'baseline_weight_grad':b,'dedup_weight_grad':c,
        'limitation':'Synthetic construction: demonstrates no universal BF16 gradient equivalence; does not establish error or convergence behavior on actual Action58 training.'},indent=2))

if __name__=='__main__':main()
