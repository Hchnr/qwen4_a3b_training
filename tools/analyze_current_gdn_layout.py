import sqlite3, collections,json,sys
rank=int(sys.argv[1]);root=f'/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/master-profile-16128-core24-attn8-headag-rank06-1229a-rank{rank}-analysis/'
x=json.load(open(root+'intervals.json'));c=sqlite3.connect('file:'+root+'profile.sqlite?mode=ro',uri=True)
for start,end,step,tid in x['markers']:
 rows=c.execute('select k.start,k.end,k.streamId,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName where k.start>=? and k.end<=? order by k.start',(start,end)).fetchall()
 nc=[]
 for a,b,_,name in rows:
  if name.startswith('ncclDevKernel'):
   if nc and a<=nc[-1][1]:nc[-1]=(nc[-1][0],max(b,nc[-1][1]))
   else:nc.append((a,b))
 def uncovered(a,b):return b-a-sum(max(0,min(b,d)-max(a,c)) for c,d in nc if c<b and d>a)
 groups=collections.defaultdict(lambda:[0,0,0]);streams=collections.defaultdict(list)
 for x in rows:streams[x[2]].append(x)
 for stream,arr in streams.items():
  for i,x in enumerate(arr):
   if 'l2norm_fwd_kernel' not in x[3]:continue
   cand=[('pre_qk',arr[i-1])]
   for y in arr[i+1:i+12]:
    if 'tilelang_chunk_local_cumsum' in y[3]:break
    if 'triton_poi_fused_clone_split_' in y[3]:cand.append(('split_qk',y))
    elif 'triton_poi_fused_clone_view_' in y[3]:cand.append(('value_clone',y))
    elif 'triton_poi_fused_clone_' in y[3]:cand.append(('gate_clone',y))
   for typ,(a,b,_,name) in cand:
    if 'clone' not in name:continue
    groups[typ][0]+=1;groups[typ][1]+=b-a;groups[typ][2]+=uncovered(a,b)
 print('rank',rank,'step',step)
 for k,(cnt,tot,un) in groups.items():print(k,cnt,round(tot/1e6,2),round(un/1e6,2))
