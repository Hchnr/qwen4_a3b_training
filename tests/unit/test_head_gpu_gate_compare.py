import importlib.util
from pathlib import Path
import pytest
import torch


def gate():
    path=Path(__file__).resolve().parents[2]/'tools/head_residency_gate/gpu_gate.py'
    spec=importlib.util.spec_from_file_location('head_resident_gpu_gate',path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


def test_full_coordinate_comparator_and_negative_controls():
    compare=gate().compare
    x=torch.tensor([1.,2.,3.])
    assert compare(x,x)['pass']
    assert not compare(torch.zeros_like(x),x)['pass']
    m=compare(x+1,x)
    assert m['max_abs']==1 and m['relative_l2']==pytest.approx((3/14)**.5)
    assert not compare(torch.tensor([float('nan'),2.,3.]),x)['pass']
    with pytest.raises(ValueError,match='shape/dtype'):compare(x[:1],x)
    with pytest.raises(ValueError,match='shape/dtype'):compare(x.double(),x)


def test_initial_and_microbatch_rng_mismatch_are_classified_before_candidate():
    g=gate()
    calls=[]
    def execute(resident, updates, **kw):
        calls.append(resident)
        if len(calls)==2:
            g.check_lane_value('rng',{'cuda':'a'},{'cuda':'b'}, {'step':1,'slot':2},bool)
        return {'0/1/head_shard_grad':torch.ones(3)}, {'initial_sha256':'init','rng':{}}
    result=g.evaluate_lanes({'rank':0},execute,bool)
    assert calls==[False,False]
    assert result['status']=='INCONCLUSIVE_BASELINE'
    assert result['hard_mismatch']['kind']=='rng'
    assert result['hard_mismatch']['coordinate']=={'step':1,'slot':2}
    def initial_mismatch(resident,updates,**kw):
        g.check_lane_value('initial_rank_agreement','a','b',None,bool)
    result=g.evaluate_lanes({'rank':0},initial_mismatch,bool)
    assert result['status']=='INCONCLUSIVE_BASELINE'
    assert result['hard_mismatch']['kind']=='initial_rank_agreement'


def test_candidate_mismatch_and_real_shard_corruption_are_fail_closed():
    g=gate();calls=[]
    def good_or_corrupt(resident,updates,**kw):
        calls.append((resident,updates,kw.get('corrupt',False)))
        value=torch.zeros(3) if kw.get('corrupt') else torch.ones(3)
        return {'0/1/head_shard_grad':value},{'initial_sha256':'init','rng':{}}
    result=g.evaluate_lanes({'rank':0},good_or_corrupt,bool)
    assert result['status']=='PASS_LOCAL'
    assert not result['negative_control']['pass']
    assert calls==[(False,3,False),(False,3,False),(True,3,False),(True,1,True)]
    def wrong_candidate(resident,updates,**kw):
        if resident:g.check_lane_value('rng','a','b',{'step':0,'slot':1},bool)
        return {'0/1/head_shard_grad':torch.ones(3)},{'initial_sha256':'init','rng':{}}
    result=g.evaluate_lanes({'rank':0},wrong_candidate,bool)
    assert result['status']=='FAIL_CANDIDATE_HARD_ERROR'
    assert result['hard_mismatch']['coordinate']=={'step':0,'slot':1}


def test_unexpected_baseline_exception_is_recorded_and_no_candidate_runs():
    g=gate();calls=[]
    def execute(resident,updates,**kw):
        calls.append(resident)
        raise RuntimeError('CUDA out of memory while running baseline')
    result=g.evaluate_lanes({'rank':1},execute,bool)
    assert result['status']=='HARD_ERROR_BASELINE'
    assert result['error_type']=='RuntimeError'
    assert 'out of memory' in result['error'] and 'RuntimeError' in result['traceback']
    assert calls==[False]


def test_checkpoint_copy_comparison_catches_negative_zero():
    same_bytes=gate().same_bytes
    positive=torch.tensor([0.,1.],dtype=torch.bfloat16)
    negative=torch.tensor([-0.,1.],dtype=torch.bfloat16)
    assert torch.equal(positive,negative)
    assert same_bytes(positive,positive.clone())
    assert not same_bytes(positive,negative)


def test_direct_gather_counter_accepts_native_keyword_call():
    g=gate();counts={'direct_head_ag':0};calls=[]
    def native(comm,output_tensor,input_tensor,group,async_op=False):
        calls.append((comm,output_tensor,input_tensor,group,async_op));return 'work'
    direct=g.make_direct_counter(native,counts,head_numel=6)
    out=torch.zeros(6);inp=torch.ones(3)
    assert direct('comm',output_tensor=out,input_tensor=inp,group='group',async_op=True)=='work'
    assert counts['direct_head_ag']==1 and calls[0][1] is out and calls[0][-1] is True
    assert direct('comm',torch.zeros(2),inp,'group')=='work'
    assert counts['direct_head_ag']==1
