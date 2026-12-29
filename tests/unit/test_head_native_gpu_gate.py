import importlib.util
from pathlib import Path
import pytest
import torch


def gate():
    path=Path(__file__).resolve().parents[2]/'tools/head_residency_gate/gpu_native_optimizer_gate.py'
    spec=importlib.util.spec_from_file_location('head_native_gpu_gate',path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


def test_reconstruct_te_remainders_bit_exact():
    reconstruct=gate().reconstruct
    high=torch.tensor([0x3f80,0x3f81,-16512,-16511],dtype=torch.int32)[:,None]
    low=torch.tensor([0,1,0x7fff,0x8000,0xffff],dtype=torch.int32)[None,:]
    bits=(high<<16)|low
    stored=(high+(low>>15)).to(torch.int16).view(torch.bfloat16)
    assert torch.equal(reconstruct(stored,low.expand_as(bits).to(torch.int16)).view(torch.int32),bits)
    with pytest.raises(ValueError,match='invalid TE remainder'):
        reconstruct(stored.float(),low.expand_as(bits).to(torch.int16))


def test_sequence_requires_native_shard_and_guard_negative_controls():
    g=gate();calls=[]
    def execute(resident,updates,**kw):
        calls.append((resident,updates,kw))
        if mode:=kw.get('negative_mode'):
            return {},{'guard_detected':True,'mode':mode}
        value=torch.zeros(3) if kw.get('corrupt') else torch.ones(3)
        return {'0/1/head_shard_grad':value},{'initial_sha256':'init','rng':{}}
    result=g.evaluate_lanes({'rank':0},execute,bool)
    assert result['status']=='PASS_LOCAL'
    assert not result['negative_control']['pass']
    assert set(result['guard_negative_controls'])=={'early_zero','skipped_step'}
    assert len(calls)==6
    def broken_negative(resident,updates,**kw):
        if kw.get('negative_mode'):return {},{'guard_detected':False}
        value=torch.zeros(3) if kw.get('corrupt') else torch.ones(3)
        return {'0/1/head_shard_grad':value},{'initial_sha256':'init','rng':{}}
    result=g.evaluate_lanes({'rank':0},broken_negative,bool)
    assert result['status']=='HARD_ERROR_NEGATIVE_CONTROL'
