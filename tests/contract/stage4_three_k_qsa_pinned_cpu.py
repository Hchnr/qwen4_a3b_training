"""Pinned QSA shape/selection CPU contract; no actual model or GPU."""
import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import torch

ROOT=Path('/tmp/qwen4-kickoff-megatron/megatron/bridge/models/qwen/qwen4_exp/modeling')
PIN={'qsa.py':'b99ef4b07bc97232bbd4dd2cd5bcd99fb8b62c29f1227a3076f4f2c2ef406fab',
     'qsa_selection.py':'feee4565be41db074f6f099c10d915344dc4391479e82392dc3b37b9649bdb74'}


def extract(filename,name,classname=None):
    data=(ROOT/filename).read_bytes()
    assert hashlib.sha256(data).hexdigest()==PIN[filename]
    tree=ast.parse(data)
    if classname:
        tree=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name==classname)
    fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)
    fn.returns=None
    for arg in [*fn.args.posonlyargs,*fn.args.args,*fn.args.kwonlyargs]:arg.annotation=None
    if fn.args.vararg:fn.args.vararg.annotation=None
    if fn.args.kwarg:fn.args.kwarg.annotation=None
    module=ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]))
    env={'torch':torch,'math':math,'get_pg_size':lambda _:1,'resolve_cp_group':lambda cp,params:cp}
    exec(compile(module,str(ROOT/filename),'exec'),env)
    return env[name]


def main():
    skip=extract('qsa.py','_can_skip_indexer','QwenSparseSelfAttention')
    model=SimpleNamespace(config=SimpleNamespace(qsa_force_sparse=False,sequence_parallel=False),
        indexer=SimpleNamespace(block_topk=512,compress_ratio=4),pg_collection=SimpleNamespace(cp=None,tp=None))
    for length,expected in ((2048,True),(2051,True),(2052,False),(3072,False)):
        assert skip(model,torch.empty((length,1,1)),None) is expected
    model.config.qsa_force_sparse=True
    assert skip(model,torch.empty((2048,1,1)),None) is False
    select=extract('qsa_selection.py','select_document_blocks')
    lengths=(1100,980,992);positions=torch.cat([torch.arange(n) for n in lengths])
    ids=torch.cat([torch.full((n,),i,dtype=torch.long) for i,n in enumerate(lengths)])
    blocks=max(lengths)//4
    mask=torch.stack([torch.arange(blocks)<n//4 for n in lengths])
    bits,all_selected=select(torch.zeros((3072,1,1)),torch.zeros((3,blocks,1)),mask,ids,positions,
                             compress_ratio=4,block_topk=512)
    assert all_selected and bits.shape[0]==3072
    actual=((bits.unsqueeze(-1).to(torch.int16)>>torch.arange(8))&1).sum((1,2))
    expected=(positions+1)//4
    assert torch.equal(actual,expected)
    print(json.dumps({'status':'PASS','scope':'pinned CPU QSA shape shortcut and 3K all-selected synthetic mask'}))

if __name__=='__main__':main()
