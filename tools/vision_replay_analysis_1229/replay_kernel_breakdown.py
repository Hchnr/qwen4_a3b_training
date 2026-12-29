"""Read-only Nsight analysis of pinned attn8 rank0/6 visual replay, steps 5 and 6.

27 repeated 2-LayerNorm segments with 4 GEMMs and 1 attention fprop per
microbatch are inferred from the existing vision-backward partial windows;
this is not an end-to-end latency benchmark or a proof of removability.
"""
import sqlite3,json,pathlib,collections

def outside(start,end,others):
 xs=sorted((max(start,a),min(end,b)) for a,b in others if a<end and b>start); merged=[]
 for a,b in xs:
  if merged and a<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],b)
  else:merged.append([a,b])
 return end-start-sum(b-a for a,b in merged)
for rank in (0,6):
 root=pathlib.Path(f'/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/master-profile-16128-core24-attn8-headag-rank06-1229a-rank{rank}-analysis');d=json.loads((root/'intervals.json').read_text());c=sqlite3.connect('file:'+str(root/'profile.sqlite')+'?mode=ro',uri=True)
 bystep=collections.defaultdict(lambda:collections.Counter());permb=collections.defaultdict(list); anomalies=0
 for w in [x for x in d['forward_phase_submissions'] if x['name'].startswith('vision_backward_partial')]:
  lo,hi=w['physical_window']['start'],w['physical_window']['end']; es=c.execute('select k.start,k.end,k.streamId,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName where k.start>=? and k.start<? order by k.start',(lo,hi)).fetchall(); f=[(i,e) for i,e in enumerate(es) if e[3]=='ln_fwd_general_kernel']; nccl=c.execute("select k.start,k.end from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName where k.start<? and k.end>? and s.value like 'ncclDevKernel%'",(hi,lo)).fetchall(); assert len(f)==54
  acc=collections.Counter()
  for j in range(0,len(f),2):
   (i,a),(k,b)=f[j:j+2]; limit=f[j+2][0] if j+2<len(f) else len(es);end=next(e[0] for e in es[k+1:limit] if 'triton_red_fused_sum_0' in e[3]); z=[e for e in es[i:limit] if a[0]<=e[0]<end and e[2]==a[2]]
   g=[e for e in z if 'nvjet' in e[3]]; attn=[e for e in z if 'flash_fprop' in e[3]]
   if len(g)!=4 or len(attn)!=1:anomalies+=1;continue
   for label,e in zip(('qkv_projection','attention_output_projection','mlp_fc1','mlp_fc2'),g):
    acc[label]+=(e[1]-e[0]);acc[label+'_non_nccl']+=outside(e[0],e[1],nccl)
   e=attn[0];acc['attention_core']+=e[1]-e[0];acc['attention_core_non_nccl']+=outside(e[0],e[1],nccl)
   for e in z:
    name=e[3]
    if 'fused_add_gelu_0' in name:acc['gelu']+=e[1]-e[0];acc['gelu_non_nccl']+=outside(e[0],e[1],nccl)
   acc['all_gpu']+=sum(e[1]-e[0] for e in z);acc['all_non_nccl']+=sum(outside(e[0],e[1],nccl) for e in z)
  bystep[w['step']].update(acc);permb[w['step']].append(acc)
 print('RANK',rank,'unexpected',anomalies)
 for step,items in bystep.items():
  print('step',step,'total_ms', {k:round(v/1e6,3) for k,v in items.items() if not k.endswith('_non_nccl')})
  print('step',step,'heavy_last_mb_ms', {k:round(v/1e6,3) for k,v in permb[step][-1].items() if not k.endswith('_non_nccl')})
  print('step',step,'nonoverlap_ms', {k:round(v/1e6,3) for k,v in items.items() if k.endswith('_non_nccl')})
