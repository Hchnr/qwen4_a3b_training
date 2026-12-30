from copy import deepcopy
from types import ModuleType,SimpleNamespace
import sys
import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from qwen_sft.megatron.flash_next import recompute as candidate
from qwen_sft.megatron.flash_next import qsa_stack as stack

class Layer(nn.Module):
    def __init__(self,qsa=False,ple=False):
        super().__init__();self.weight=nn.Parameter(torch.tensor(.99));self.qsa=qsa
        self.per_layer_embedding=nn.Identity() if ple else None
        self.calls=[]
    def forward(self,x,**kw):
        self.calls.append(torch.is_grad_enabled())
        out=x*self.weight*(torch.rand_like(x)*.1+.95)
        return (out,(out-.2).square().mean()) if self.qsa else (out,None)

@pytest.fixture(autouse=True)
def stub_megatron(monkeypatch):
    names=['megatron','megatron.core','megatron.core.transformer','megatron.core.transformer.transformer_layer']
    for name in names:monkeypatch.setitem(sys.modules,name,ModuleType(name))
    sys.modules[names[-1]].TransformerLayer=Layer
    monkeypatch.setattr(candidate,'_megatron_checkpoint',lambda *a:lambda fn,x:checkpoint(fn,x,use_reentrant=True,preserve_rng_state=True))

def model():
    layers=nn.ModuleList([Layer(qsa=i%4==3,ple=i==1) for i in range(48)])
    cfg=SimpleNamespace(pipeline_model_parallel_size=1,context_parallel_size=1,tensor_model_parallel_size=1,overlap_moe_expert_parallel_comm=False)
    language=SimpleNamespace(decoder=SimpleNamespace(layers=layers,config=SimpleNamespace(recompute_granularity=None)),config=cfg,pg_collection=SimpleNamespace(tp=object()),flash_qsa_layer_indices=tuple(range(3,48,4)))
    m=SimpleNamespace(language_model=language,mtp=SimpleNamespace(decoder=SimpleNamespace(qsa_auxiliary=True,layers=nn.ModuleList([Layer(qsa=True)]),flash_checkpoint_fn=None)),vision_model=SimpleNamespace(decoder=SimpleNamespace(config=SimpleNamespace(recompute_granularity=None))))
    return m

def forward(m,x):
    lang=m.language_model
    y,losses=stack.run_layers_with_qsa(lang.decoder.layers,x,qsa_layer_indices=lang.flash_qsa_layer_indices,attention_mask=None,rotary_pos_emb=None,packed_seq_params=object(),segment_lengths=(4,),checkpoint_indices=getattr(lang,'flash_checkpoint_indices',()),checkpoint_fn=getattr(lang,'flash_checkpoint_fn',None),non_recomputable_indices=getattr(lang,'flash_non_recomputable_indices',(1,)))
    mtp=m.mtp.decoder.layers[0]
    if m.mtp.decoder.flash_checkpoint_fn: z,kl=m.mtp.decoder.flash_checkpoint_fn(lambda h:mtp(h),y)
    else:z,kl=mtp(y)
    return y,losses,z,kl

@pytest.mark.parametrize('eager', [(),(0,),(3,)])
def test_layout_rng_grad_and_13_kl(eager):
    base=model();test=deepcopy(base)
    candidate.enable_flash_next_recompute([test],eager_layer_indices=eager)
    lang=test.language_model
    expected=tuple(i for i in range(48) if i!=1 and i not in eager)
    assert lang.flash_checkpoint_indices==expected and lang.flash_non_recomputable_indices==(1,)
    assert lang.decoder.config.recompute_granularity=='full' and test.vision_model.decoder.config.recompute_granularity=='full'
    assert test.mtp.decoder.flash_checkpoint_fn is not None
    grads=[];values=[]
    for m in (base,test):
        torch.manual_seed(501);x=torch.randn(4,1,4,requires_grad=True);torch.manual_seed(555)
        y,kl,z,mtpkl=forward(m,x);assert len(kl)==12
        total=y.square().sum()+sum(kl)+z.square().sum()+mtpkl
        values.append([t.detach().clone() for t in (y,*kl,z,mtpkl)])
        total.backward();grads.append([x.grad.clone()]+[l.weight.grad.clone() for l in m.language_model.decoder.layers]+[m.mtp.decoder.layers[0].weight.grad.clone()])
    for a,b in zip(values[0],values[1],strict=True):torch.testing.assert_close(a,b)
    for a,b in zip(grads[0],grads[1],strict=True):torch.testing.assert_close(a,b)
    for i,l in enumerate(lang.decoder.layers):assert l.calls==([False,True] if i in expected else [True])

@pytest.mark.parametrize('bad',[None,0,True,'0',(True,),(-1,),(48,),(1,),(0,3),(0,0),(0.0,)])
def test_invalid_preflight_does_not_mutate(bad):
    m=model();d=m.language_model.decoder.config;v=m.vision_model.decoder.config
    with pytest.raises(ValueError,match='single eager layer'):
        candidate.enable_flash_next_recompute([m],eager_layer_indices=bad)
    assert m.language_model.decoder.config is d and m.vision_model.decoder.config is v
    assert not hasattr(m.language_model,'flash_checkpoint_indices') and m.mtp.decoder.flash_checkpoint_fn is None
