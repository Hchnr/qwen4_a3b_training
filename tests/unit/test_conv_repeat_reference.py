import torch

from tools.conv_repeat.reference import deterministic_reference


def test_reference_matches_autograd_and_packed_boundary():
    torch.manual_seed(11)
    x=torch.randn(1,7,3,dtype=torch.float64,requires_grad=True)
    w=torch.randn(3,4,dtype=torch.float64,requires_grad=True)
    dy=torch.randn_like(x)
    ids=torch.tensor([[0,0,0,1,1,1,1]])
    y,dx,dw=deterministic_reference(x.detach(),w.detach(),dy,ids)
    terms=[]
    for t in range(7):
        z=torch.zeros(3,dtype=torch.float64)
        for lag in range(4):
            if t>=lag and ids[0,t]==ids[0,t-lag]:z=z+x[0,t-lag]*w[:,3-lag]
        terms.append(torch.nn.functional.silu(z))
    truth=torch.stack(terms).unsqueeze(0)
    tx,tw=torch.autograd.grad(truth,(x,w),dy)
    torch.testing.assert_close(y,truth,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(dx,tx,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(dw,tw,rtol=1e-12,atol=1e-12)
    dsecond=torch.zeros_like(dy);dsecond[:,3:]=dy[:,3:]
    _,dx_second,_=deterministic_reference(x.detach(),w.detach(),dsecond,ids)
    assert dx_second[:,:3].count_nonzero()==0


def test_capture_layout_routes_all_execution_ranks_not_shard_owners(tmp_path):
    import json
    from tools.conv_repeat.run import real_layouts
    (tmp_path/'exit').write_text('0\n');(tmp_path/'integrity.json').write_text('{"status":"PASS"}')
    trace=tmp_path/'run'/'trace';trace.mkdir(parents=True)
    for owner in range(8):
        rows=[]
        for slot in range(4):
            rows.append({'iteration':1,'execution_rank':(owner+slot)%8,'execution_microbatch':slot,
                         'rank':owner,'global_id':slot,'segment_lengths':[100,16028],
                         'input_ids_hash':f'input-{owner}-{slot}','pixels_hash':f'pixels-{owner}-{slot}'})
        (trace/f'dp_rank_{owner:05d}.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
    layouts=real_layouts(tmp_path)
    assert len(layouts)==32
    rank1slot1=next(x for x in layouts if x['execution_rank']==1 and x['execution_slot']==1)
    assert rank1slot1['owner_rank']==0
    assert sum(rank1slot1['segment_lengths'])==16128
    path=trace/'dp_rank_00000.jsonl';rows=[json.loads(x) for x in path.read_text().splitlines()]
    rows[0]['segment_lengths']=[10,20]
    path.write_text(''.join(json.dumps(x)+'\n' for x in rows))
    import pytest
    with pytest.raises(ValueError,match='boundaries'):real_layouts(tmp_path)


def test_weight_reconstruction_checks_every_shard(tmp_path):
    import hashlib,json
    from tools.conv_repeat.run import WEIGHT_NAME, real_weight
    for rank in range(8):
        d=tmp_path/'parity'/f'rank-{rank:05d}';d.mkdir(parents=True)
        (d/'complete.json').write_text('{}')
        raw=bytes([rank+1])*8192
        (d/'initial-weights.bin').write_bytes(raw)
        row={'name':WEIGHT_NAME,'dtype':'torch.bfloat16','global_shape':[8192,1,4],
             'shape':[1024,1,4],'global_offset':[rank*1024,0,0],'offset':0,'nbytes':8192,
             'sha256':hashlib.sha256(raw).hexdigest()}
        (d/'initial-weights.json').write_text(json.dumps({'binary':'initial-weights.bin','entries':[row]}))
    weight,digest=real_weight(tmp_path)
    assert weight.shape==(8192,4) and len(digest)==64
    (tmp_path/'parity'/'rank-00001'/'initial-weights.bin').write_bytes(bytes(8192))
    import pytest
    with pytest.raises(ValueError,match='corrupt'):real_weight(tmp_path)


def test_script_import_works_when_megatron_tools_shadows_ours(tmp_path):
    import os
    from pathlib import Path
    import subprocess
    import sys
    fake=tmp_path/'tools';fake.mkdir();(fake/'__init__.py').write_text('# unrelated Megatron tools package\n')
    repo=Path(__file__).resolve().parents[2]
    env=os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',PYTHONPATH=f'{tmp_path}:{repo / "src"}:{repo}')
    result=subprocess.run([sys.executable,str(repo/'tools/conv_repeat/run.py'),'--help'],env=env,
                          text=True,capture_output=True,timeout=30)
    assert result.returncode==0, result.stderr
    assert '--attempt' in result.stdout and '--out' in result.stdout
