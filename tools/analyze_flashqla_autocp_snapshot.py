import sys, types, importlib.util, json, glob, statistics
from pathlib import Path
base=Path('/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/flashqla-source/flash_qla/ops/gated_delta_rule/chunk/cp/autocp')
for name in ('flash_qla', 'flash_qla.utils', 'q35autocp'):
    x=types.ModuleType(name); x.__path__=[]; sys.modules[name]=x
x=types.ModuleType('flash_qla.utils.copy'); x.copy_to_host=lambda x:x.cpu(); sys.modules[x.__name__]=x
for name in ('launch','utils','decision'):
    full='q35autocp.'+name
    spec=importlib.util.spec_from_file_location(full, base/(name+'.py'))
    m=importlib.util.module_from_spec(spec); sys.modules[full]=m; spec.loader.exec_module(m)
import ast
import q35autocp.launch as launch
f=base.parent.parent / "hopper/cp_fwd.py"
tree=ast.parse(f.read_text())
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="select_correction_config")
ns={}
exec(compile(ast.Module(body=[node], type_ignores=[]),str(f),'exec'),ns)
launch._correction_selector=lambda backend:ns['select_correction_config']
from q35autocp.decision import decide
p='/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/results/master-16128-core24-headag-attn8-validate24-1229a/trace/dp_rank_*.jsonl'
rows=[]
for name in sorted(glob.glob(p)):
    for line in open(name):
        r=json.loads(line)
        if 5<=r['iteration']<=24:
            pred=decide(seq_lens=r['segment_lengths'],num_v_heads=32,arch='sm90',is_train=True,debug=True)
            rows.append((r['iteration'],r['execution_rank'],r['execution_microbatch'],len(r['segment_lengths']),max(r['segment_lengths']),pred))
print('rows',len(rows),'unique',len({x[:3] for x in rows}),'enabled',sum(r[-1]['use_cp'] for r in rows))
print('docs min/max',min(r[3] for r in rows),max(r[3] for r in rows),'max doc max',max(r[4] for r in rows))
print('example',rows[0])
print('positive count',sum(r[-1]['best_cp_ms'] < r[-1]['nocp_pred_ms'] for r in rows))
