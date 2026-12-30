import copy
import importlib.util
import json
from pathlib import Path

import pytest
import torch

ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'tests/experimental/analyze_flash_next_expert_residency_raw.py'
spec=importlib.util.spec_from_file_location('residency_raw',P)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)


def create(path,mode,delta=0.):
    path.mkdir()
    for rank in range(2):
        history=[]
        for step in (1,2):
            grad=torch.tensor([1.+delta,2.],dtype=torch.float32)
            weight=torch.tensor([1.,2.],dtype=torch.bfloat16)
            states={'master_param':torch.tensor([1.,2.]),'exp_avg':torch.tensor([.1,.2]),
                    'exp_avg_sq':torch.tensor([.01,.04]),'step':torch.tensor(step)}
            raw={'grads':{'w':grad},'weights':{'w':weight},'optimizer':{'w':states}}
            torch.save(raw,path/f'raw-rank{rank}-step{step}.pt')
            history.append({'grads':{'w':mod.digest(grad)},'weights':{'w':mod.digest(weight)},
                            'optimizer':{'w':{name:mod.digest(value) for name,value in states.items()}}})
        report={'rank':rank,'mode':mode,'prefetch':'recorded','history':history,
                'input_identity':[{'sample':'fixed'}]*4,'router_hash':[{'layer':'x'}]}
        (path/f'expert-retention-rank-{rank}.json').write_text(json.dumps(report))


def test_raw_analysis_quantifies_without_claiming_pass(tmp_path):
    a,b=tmp_path/'a',tmp_path/'b';create(a,'observe');create(b,'hold',.25)
    result=mod.analyze(a,b)
    assert 'not a numeric pass' in result['scope']
    assert result['summary']['grads']['different_tensors']==4
    assert result['summary']['grads']['different_elements']==4
    assert result['summary']['grads']['max_abs']==.25
    assert result['summary']['weights']['different_tensors']==0


def test_raw_must_match_recorded_digest(tmp_path):
    a,b=tmp_path/'a',tmp_path/'b';create(a,'observe');create(b,'hold')
    path=b/'raw-rank0-step1.pt';raw=torch.load(path,weights_only=True);raw['grads']['w'][0]=5.;torch.save(raw,path)
    with pytest.raises(ValueError,match='raw tensor digest mismatch'):mod.analyze(a,b)


def test_different_input_cannot_be_attributed(tmp_path):
    a,b=tmp_path/'a',tmp_path/'b';create(a,'observe');create(b,'hold')
    path=b/'expert-retention-rank-1.json';report=json.loads(path.read_text());report['input_identity'][0]['sample']='other';path.write_text(json.dumps(report))
    with pytest.raises(ValueError,match='input identity'):mod.analyze(a,b)
