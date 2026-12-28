import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

POLICY_PATH = Path(__file__).resolve().parents[2] / 'tools/full_model_parity_policy/policy.py'
spec = importlib.util.spec_from_file_location('q35_policy', POLICY_PATH)
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def piece(tmp_path, name, array, dtype, *, start=0, total=None):
    path=tmp_path/name; arr=np.asarray(array)
    path.write_bytes(arr.tobytes()); total=total or len(arr)
    return [{'entry': {'name':name,'dtype':dtype,'offset':0,'global_shape':[total]},
             'path':path,'start':start,'end':start+len(arr)}]


def test_fp32_metrics_and_update_with_shard_reordering(tmp_path):
    a=piece(tmp_path,'a',np.array([1,2,3,4],dtype='<f4'),'torch.float32')
    b1=piece(tmp_path,'b1',np.array([1,2],dtype='<f4'),'torch.float32',total=4)
    b2=piece(tmp_path,'b2',np.array([3,4.25],dtype='<f4'),'torch.float32',start=2,total=4)
    initial=piece(tmp_path,'init',np.array([1,2,3,3],dtype='<f4'),'torch.float32')
    m=p.tensor_metrics(a,b1+b2,initial=initial)
    assert m['reference_rms']==pytest.approx(np.sqrt(7.5))
    assert m['difference_rms']==pytest.approx(0.125)
    assert m['max_abs']==pytest.approx(0.25)
    assert m['reference_update_rms']==pytest.approx(0.5)


def test_master_signed_remainders(tmp_path):
    # high BF16 rounded high word 0x3f81; negative signed low word reconstructs 0x3f808000.
    hi=piece(tmp_path,'hi',np.array([0x3f81],dtype='<u2'),'torch.bfloat16')
    low=piece(tmp_path,'lo',np.array([-32768],dtype='<i2'),'torch.int16')
    m=p.tensor_metrics(low,low,aw=hi,bw=hi,initial=low,initial_weight=hi)
    expect=np.array([0x3f808000],dtype='<u4').view('<f4')[0]
    assert m['reference_rms']==expect
    assert m['difference_rms']==m['reference_update_rms']==0
    assert m['reconstructed_fp32_master']


def test_nonfinite_and_shape_mismatch_rejected(tmp_path):
    a=piece(tmp_path,'a',np.array([1],dtype='<f4'),'torch.float32')
    b=piece(tmp_path,'b',np.array([np.nan],dtype='<f4'),'torch.float32')
    with pytest.raises(ValueError,match='Nonfinite'): p.tensor_metrics(a,b)
    b[0]['entry']['global_shape']=[2]
    with pytest.raises(ValueError,match='Shape'): p.tensor_metrics(a,b)


def metric(**kwargs):
    d=dict(reference_rms=1.0,difference_rms=0.00001,max_abs=0.0001,numel=1,
           dtype='torch.float32',shape=[1],reconstructed_fp32_master=False)
    d.update(kwargs); return d


def test_threshold_independent_caps_and_near_zero():
    m=metric(reference_rms=1.0,difference_rms=2.0,max_abs=5.0)
    t=p.threshold(m,'step-002-grad')
    assert t['rms']==pytest.approx(0.01+2**-16)
    assert t['max_abs']==pytest.approx(0.1+8*2**-16)
    assert p.check_metric(m,t)==['rms','max_abs']
    z=metric(reference_rms=0,difference_rms=0,max_abs=0)
    zt=p.threshold(z,'step-002-grad')
    assert zt['floor']==1e-12 and zt['rms']<1.02e-12
    bad=metric(reference_rms=0,difference_rms=1e-9,max_abs=1e-9)
    assert p.check_metric(bad,zt)


def test_bf16_floor_is_scale_based_not_claimed_as_element_ulp():
    t=p.threshold(metric(dtype='torch.bfloat16'), 'step-002-weights')
    assert t['floor']==2**-8
    assert t['rms']<=0.01+2**-8


def test_step1_exact_and_update_cap():
    m=metric(dtype='torch.bfloat16',difference_rms=0,max_abs=0)
    assert p.threshold(m,'step-001-weights')['max_abs']==0
    m=metric(reference_update_rms=0.01,difference_rms=0.00011,max_abs=0.00011)
    t=p.threshold(m,'step-002-weights')
    assert t['update_rms']==pytest.approx(0.0001)
    assert 'update_rms' in p.check_metric(m,t)


def test_scalar_calibrate_frozen_and_coverage():
    r=[dict(rank=0,slot=0,field='loss',reference=1.,absolute_difference=0.0001)]
    thresholds=p.scalar_thresholds(r)
    assert thresholds['0:0:loss']==pytest.approx(.000201)
    assert p.check_scalars(r,thresholds)==[]
    r[0]['absolute_difference']=.0003
    assert p.check_scalars(r,thresholds)==['0:0:loss']
    with pytest.raises(ValueError,match='Incomplete'): p.check_scalars([],thresholds)


def test_frozen_policy_edits_and_exclusive_write(tmp_path):
    path=tmp_path/'cal.json'; doc=p.seal(dict(kind='calibration',policy=p.POLICY,status='INCONCLUSIVE'))
    p.write_new(path,doc)
    assert p.verified(path,'calibration')['status']=='INCONCLUSIVE'
    with pytest.raises(FileExistsError): p.write_new(path,doc)
    doc['status']='CALIBRATED'; path.write_text(json.dumps(doc))
    with pytest.raises(ValueError,match='edited'): p.verified(path,'calibration')


def test_fail_closed_coverage_and_dtype():
    with pytest.raises(ValueError,match='dtype'): p.threshold(metric(dtype='torch.int64'),'step-002-grad')
    with pytest.raises(ValueError,match='identity'): p.check_metric(metric(shape=[2]),p.threshold(metric(),'step-002-grad'))


def test_full_pair_streaming_coverage_and_frozen_policy(tmp_path, monkeypatch):
    import hashlib
    def make_snapshot(root, grad_change=0., omit=False):
        for rank in range(8):
            d=root/f'rank-{rank:05d}'; d.mkdir(parents=True)
            (d/'complete.json').write_text(json.dumps(dict(version=1,rank=rank,steps=3)))
            for stage in ['initial-weights']+[f'step-{i:03d}-{s}' for i in range(1,4) for s in ('grad','weights','optimizer')]:
                step=0 if stage=='initial-weights' else int(stage.split('-')[1])
                weight=1. if step<=1 else 1+(step-1)/128
                if stage.endswith('weights'):
                    data=[('w','torch.bfloat16',np.array([weight],dtype='<f4').view('<u4').__rshift__(16).astype('<u2'))]
                elif stage.endswith('grad'):
                    data=[('w','torch.float32',np.array([1+grad_change],dtype='<f4'))]
                else:
                    data=[('w::exp_avg','torch.float32',np.array([1.],dtype='<f4')),
                          ('w::exp_avg_sq','torch.float32',np.array([1.],dtype='<f4')),
                          ('w::master_param','torch.int16',np.array([0],dtype='<i2'))]
                    if omit:data=data[1:]
                entries=[]; raw=b''
                for name,dtype,arr in data:
                    chunk=arr.tobytes()
                    entries.append(dict(name=name,dtype=dtype,offset=len(raw),numel=1,nbytes=len(chunk),shape=[1],
                                        global_shape=[8],global_offset=[rank],placements=['S(0)'],mesh_ranks=list(range(8)),
                                        sha256=hashlib.sha256(chunk).hexdigest()))
                    raw+=chunk
                (d/(stage+'.bin')).write_bytes(raw)
                (d/(stage+'.json')).write_text(json.dumps(dict(version=1,rank=rank,step=step,stage=stage,
                    binary=stage+'.bin',entries=entries,metadata={})))
    a,b,c,bad=[tmp_path/x for x in ('a','b','c','bad')]
    make_snapshot(a); make_snapshot(b,grad_change=1e-6); make_snapshot(c,grad_change=2e-6)
    make_snapshot(bad,omit=True)
    runs=[]
    for name in ('run-a','run-b','run-c','run-bad'):
        run=tmp_path/name; run.mkdir(); runs.append(run)
        (run/'run_config.json').write_text(json.dumps(dict(gradient_accumulation=4,settings={
            'train':{'global_batch_size':32,'micro_batch_size':1,'decoder_retain_mlp_layers':4},
            'sft':{'pack_token_budget':16128}})))
    ra,rb,rc,rd=runs
    monkeypatch.setattr(p.cmp,'compare_run_configs',lambda *args,**kwargs: {'status':'PASS'})
    monkeypatch.setattr(p.cmp,'compare_traces',lambda *args,**kwargs: {'values': []})
    monkeypatch.setattr(p,'_residency_groups',lambda *args,**kwargs: 1)
    monkeypatch.setattr(p,'compare_original_packs',lambda *args,**kwargs: {})
    monkeypatch.setattr(p,'_lr_zero',lambda *_:None)
    metrics,_,info=p.evaluate_pair(a,b,ra,rb,'repeat')
    assert info['tensors']==16
    limits={k:p.threshold(m,*k.split('\0',1)) for k,m in metrics.items()}
    assert all(not p.check_metric(m,limits[k]) for k,m in metrics.items())
    _,fail,_=p.evaluate_pair(a,c,ra,rc,'repeat',limits)
    assert fail==[]
    with pytest.raises(ValueError,match='Tensor or optimizer metadata mismatch'):
        p.evaluate_pair(a,bad,ra,rd,'repeat')
    with pytest.raises(ValueError,match='Incomplete or extra optimizer'):
        p.evaluate_pair(bad,bad,rd,rd,'repeat')
    # A valid manifest with corrupted payload must fail closed.
    target=c/'rank-00000'/'step-002-grad.bin'; raw=bytearray(target.read_bytes()); raw[0]^=1; target.write_bytes(raw)
    with pytest.raises(ValueError,match='checksum mismatch'):
        p.evaluate_pair(a,c,ra,rc,'repeat',limits)


def test_inconclusive_calibration_bars_holdout_and_candidate(tmp_path, monkeypatch):
    from types import SimpleNamespace
    source=p.source_identity()
    cal=p.seal(dict(kind='calibration',policy=p.POLICY,status='INCONCLUSIVE',source=source))
    cal_path=tmp_path/'cal.json'; p.write_new(cal_path,cal)
    held=p.seal(dict(kind='holdout',policy=p.POLICY,status='INCONCLUSIVE',calibration_sha256=cal['sha256']))
    held_path=tmp_path/'held.json'; p.write_new(held_path,held)
    monkeypatch.setattr(p,'identity',lambda *_: pytest.fail('Must not inspect snapshots after inconclusive'))
    with pytest.raises(ValueError,match='candidate is barred'):
        p.holdout(SimpleNamespace(calibration=str(cal_path),holdout='unread',holdout_run='unread',out=str(tmp_path/'x')))
    with pytest.raises(ValueError,match='Candidate barred'):
        p.candidate(SimpleNamespace(calibration=str(cal_path),holdout=str(held_path),candidate='unread',
                                    candidate_run='unread',out=str(tmp_path/'y')))


def test_float32_master_step1_also_requires_exact():
    t=p.threshold(metric(dtype='torch.float32'),'step-001-optimizer','w::master_param')
    assert t['rms']==t['max_abs']==0


def test_original_slots_ga4_vs_paired_physical_ga2_and_guards(tmp_path):
    import torch
    def make(root, calls):
        for rank in range(2):
            d=root/f'pack-rank-{rank:05d}';d.mkdir(parents=True)
            (d/'complete.txt').write_text(f'steps=3 original_slots=4 physical_calls={calls}\n')
            for step in range(1,4):
                for slot in range(4):
                    record=dict(input_ids=torch.full((1,8),rank*100+slot,dtype=torch.int64),
                                labels=torch.arange(8).reshape(1,8),loss_mask=torch.ones(1,8),
                                positions=torch.zeros(3,1,8,dtype=torch.int64),image_grid=torch.tensor([[1,2,2]]),
                                segment_lengths=(3,5),logical_segment_lengths=(3,4),ce_rows=torch.ones(1,8),
                                vision=[torch.ones((1,2),dtype=torch.bfloat16)])
                    torch.save(record,d/f'step-{step:03d}-slot-{slot:02d}.pt')
    a,b=tmp_path/'a',tmp_path/'b';make(a,12);make(b,6)
    result=p.compare_original_packs(a,b,comparison='paired',world_size=2,pack_length=8)
    assert len(result)==48 and all(m['difference_rms']==0 for m in result.values())
    path=b/'pack-rank-00001'/'step-002-slot-01.pt'
    record=torch.load(path,weights_only=True);record['positions'][0,0,0]=1;torch.save(record,path)
    with pytest.raises(ValueError,match='Original pack input mismatch'):
        p.compare_original_packs(a,b,comparison='paired',world_size=2,pack_length=8)
    record['positions'][0,0,0]=0;record['segment_lengths']=(4,4);torch.save(record,path)
    with pytest.raises(ValueError,match='boundary mismatch'):
        p.compare_original_packs(a,b,comparison='paired',world_size=2,pack_length=8)
    record['segment_lengths']=(3,5);record['ce_rows'][0,0]=float('nan');torch.save(record,path)
    with pytest.raises(ValueError,match='Nonfinite pack output'):
        p.compare_original_packs(a,b,comparison='paired',world_size=2,pack_length=8)
    record['ce_rows'][0,0]=1;record['vision'][0]=torch.ones((2,2),dtype=torch.bfloat16);torch.save(record,path)
    with pytest.raises(ValueError,match='Vision outputs do not cover'):
        p.compare_original_packs(a,b,comparison='paired',world_size=2,pack_length=8)
    (b/'pack-rank-00000'/'complete.txt').write_text('steps=3 original_slots=4 physical_calls=12\n')
    with pytest.raises(ValueError,match='call/slot metadata'):
        p.compare_original_packs(a,b,comparison='paired',world_size=2,pack_length=8)


def test_residency_checks_every_rank_and_physical_call(tmp_path):
    for rank in range(8):
        lines=[]
        for i in range(12):
            final=i%4==3
            lines.append(json.dumps(dict(call=i+1,microbatches=4,final=final,
                                         reduce_grads=[final],reshard_after_backward=[final])))
        (tmp_path/f'residency-rank-{rank:05d}.jsonl').write_text('\n'.join(lines))
    assert p._residency_groups(tmp_path,4)==1
    target=tmp_path/'residency-rank-00007.jsonl'
    rows=[json.loads(x) for x in target.read_text().splitlines()]
    rows[-1]['reduce_grads']=[False]
    target.write_text('\n'.join(json.dumps(x) for x in rows))
    with pytest.raises(ValueError,match='wrong resident FSDP synchronization flags'):
        p._residency_groups(tmp_path,4)


def test_cli_preserves_inconclusive_without_overwriting(tmp_path, monkeypatch):
    output=tmp_path/'out.json'
    monkeypatch.setattr(p,'calibration',lambda _: (_ for _ in ()).throw(ValueError('bad baseline')))
    argv=['policy.py','calibrate','--reference','no-a','--reference-run','no-ar',
          '--baseline','no-b','--baseline-run','no-br','--out',str(output)]
    monkeypatch.setattr(sys,'argv',argv)
    with pytest.raises(ValueError,match='bad baseline'): p.main()
    first=output.read_bytes(); result=json.loads(first)
    assert result['status']=='INCONCLUSIVE' and result['error_type']=='ValueError'
    with pytest.raises(ValueError,match='bad baseline'): p.main()
    assert output.read_bytes()==first
