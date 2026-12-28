import glob,json,heapq,collections,math
p='/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/results/master-16128-core24-headag-attn8-validate24-1229a/trace/dp_rank_*.jsonl'
rows=[]
def depth(lens):
 heap=[0]*132
 for length in lens:
  for _ in range(32):
   t=heapq.heappop(heap);heapq.heappush(heap,t+(length+63)//64)
 return max(heap)
for f in glob.glob(p):
 for l in open(f):
  row=json.loads(l)
  if 5<=row['iteration']<=24:
   a=row['segment_lengths']; b=sorted(a,reverse=True);c=sorted(a)
   rows.append((row['iteration'],row['execution_rank'],row['execution_microbatch'],depth(a),depth(b),depth(c),len(a),max(a)))
print('packs',len(rows));print('saved waves desc sum%:',round(100*(1-sum(x[4] for x in rows)/sum(x[3] for x in rows)),2))
for step in (5,6):
 for rank in (0,6):
  xs=sorted(x for x in rows if x[0]==step and x[1]==rank)
  print('step',step,'rank',rank,[(x[2],x[3],x[4],x[6],x[7]) for x in xs])
print('min', min((x[3]-x[4])/x[3] for x in rows),'max',max((x[3]-x[4])/x[3] for x in rows))
