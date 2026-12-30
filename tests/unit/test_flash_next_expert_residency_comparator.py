import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'tests/experimental/compare_flash_next_expert_residency_tiny.py'
spec=importlib.util.spec_from_file_location('residency_tiny_compare',P)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)


def write(path,rank,payload):
    (path/f'expert-retention-rank-{rank}.json').write_text(json.dumps(payload))


def fixture(tmp_path,*,same_mode=False):
    a=tmp_path/'a';b=tmp_path/'b';a.mkdir();b.mkdir()
    routers=[{'layer':name,'digest':{'sha256':'r'}} for name in
             [*(f'trunk.{i}' for i in range(48)),'mtp.0'] for _ in range(8)]
    common={'event_complete_after_sync':True,'stream':1,'allgather_stream':2}
    trace=[{**common,'label':'unshard_enter'},
           {**common,'label':'unshard_exit','full_binding':True,'storage_allocated':True,
            'unshard_events':['BACKWARD','FORWARD']},
           {**common,'label':'forward_pre','full_binding':True,'storage_allocated':True,
            'unshard_events':['BACKWARD','FORWARD']},
           {**common,'label':'backward_pre'}, {**common,'label':'reshard_enter'},
           {**common,'label':'reshard_exit','shard_binding':True,'storage_allocated':False,
            'unshard_events':[]}]
    history={'losses':['loss']*4,'component_digests':[['x']*15]*4,
             'grads':{'w':'g'},'weights':{'w':'p'},'optimizer':{'w':'m'},
             'selected_gathers':8,'selected_reduces':4,'lifecycle_trace':trace}
    for rank in range(2):
        data={'rank':rank,'mode':'observe','prefetch':'recorded','history':[history,history],
              'router_hash':routers,'input_identity':[{'sample':'x'}]*4,
              'frozen_before':{'sha256':'a'},'frozen_after':{'sha256':'a'}}
        write(a,rank,data)
        data=copy.deepcopy(data);data['mode']='observe' if same_mode else 'hold'
        for item in data['history']:item['selected_gathers']=8 if same_mode else 1
        write(b,rank,data)
    return a,b


def test_compare_pass_and_reject_wrong_state(tmp_path):
    a,b=fixture(tmp_path)
    assert mod.compare(a,b)['result']=='EXACT_DIGEST_MATCH'
    p=b/'expert-retention-rank-1.json';d=json.loads(p.read_text());d['history'][1]['optimizer']['w']='corrupt';p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='optimizer differs'):mod.compare(a,b)


def test_compare_requires_router_and_frozen_coverage(tmp_path):
    a,b=fixture(tmp_path)
    p=b/'expert-retention-rank-0.json';d=json.loads(p.read_text());d['frozen_after']={'sha256':'changed'};p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='frozen'):mod.compare(a,b)


def test_aa_requires_equal_gather_counts(tmp_path):
    a,b=fixture(tmp_path,same_mode=True)
    assert mod.compare(a,b,same_mode=True)['same_mode'] is True
    p=b/'expert-retention-rank-0.json';d=json.loads(p.read_text());d['history'][0]['selected_gathers']=1;p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='gather counter'):mod.compare(a,b,same_mode=True)


def test_incomplete_cuda_event_is_not_accepted(tmp_path):
    a,b=fixture(tmp_path)
    p=b/'expert-retention-rank-0.json';d=json.loads(p.read_text())
    d['history'][0]['lifecycle_trace'][0]['event_complete_after_sync']=False;p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='event incomplete'):mod.compare(a,b)
