"""Standalone BF16 LM-head microbenchmark, not a Flash-Next training run."""
import json,statistics,time
import torch
import torch.nn.functional as F

torch.manual_seed(1234)
torch.set_num_threads(4)
assert torch.cuda.is_available()
device='cuda'; seq=2048; dim=2560; vocab=248320; supervised=600; slots=1024
layer=torch.nn.Linear(dim,vocab,bias=False,device=device,dtype=torch.bfloat16)
hidden=torch.randn(seq,dim,device=device,dtype=torch.bfloat16,requires_grad=True)
labels=torch.randint(vocab,(seq,),device=device)
idx=torch.randperm(seq,device=device)[:supervised].sort().values
mask=torch.zeros(seq,device=device,dtype=torch.bool);mask[idx]=True
indices=torch.cat([idx,torch.zeros(slots-supervised,device=device,dtype=torch.long)])

def step(variant):
 layer.zero_grad(set_to_none=True);hidden.grad=None
 if variant=='dense':
  scores=layer(hidden).float()
  losses=F.cross_entropy(scores,labels,reduction='none')
  loss=losses.masked_fill(~mask,0).sum()/supervised
 else:
  scores=layer(hidden.index_select(0,indices)).float()
  losses=F.cross_entropy(scores,labels.index_select(0,indices),reduction='none')
  loss=losses[:supervised].sum()/supervised
 loss.backward()
 return loss

checks={}
for name in ('dense','slots'):
 loss=step(name);torch.cuda.synchronize()
 checks[name]={'loss':float(loss.detach()),'hgrad':hidden.grad.detach().float().cpu(),
               'wgrad_sample':layer.weight.grad.detach().view(-1)[:2_000_000].float().cpu()}
torch.testing.assert_close(torch.tensor(checks['dense']['loss']),torch.tensor(checks['slots']['loss']),rtol=1e-3,atol=1e-3)
torch.testing.assert_close(checks['dense']['hgrad'],checks['slots']['hgrad'],rtol=3e-2,atol=3e-3)
torch.testing.assert_close(checks['dense']['wgrad_sample'],checks['slots']['wgrad_sample'],rtol=3e-2,atol=3e-3)
result={'type':'isolated single-head BF16 forward/backward microbenchmark, not end-to-end training',
        'device':torch.cuda.get_device_name(0),'shape':{'sequence':seq,'hidden':dim,'vocab':vocab,'supervised':supervised,'slots':slots},
        'notes':'dense computes all CE rows; slots use identical supervised indices and 424 dummy rows. No optimizer/FSDP/communication; gradients sample weight first 2M values.',
        'loss':{name:checks[name]['loss'] for name in checks},'times_ms':{}}
for name in ('dense','slots'):
 for _ in range(2):step(name)
 torch.cuda.synchronize();times=[]
 for _ in range(6):
  start=time.perf_counter();step(name);torch.cuda.synchronize();times.append((time.perf_counter()-start)*1000)
 result['times_ms'][name]={'raw':times,'median':statistics.median(times)}
result['peak_allocated_gib']=torch.cuda.max_memory_allocated()/1024**3
print(json.dumps(result,indent=2))
