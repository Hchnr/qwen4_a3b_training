"""Synthetic 16-rank acceptance records: no GPU, no real MFU calculation."""
import json
from pathlib import Path
import sys

import pytest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/flash_native4k'))
from flash_next_ga2_acceptance import check


def fixture(tmp):
    training=[];activities=[];exits=[];subreapers=[]
    for node in (0,1):
        base=tmp/f'node{node}';train=base/'training';activity=base/'activity'
        (train/'trace').mkdir(parents=True);activity.mkdir()
        for name,content in {'gpu-observer.exit':'0','gpu-observer.stop':'requested',
                             'memory-observer.exit':'0','memory-observer.stop':'requested',
                             'progress-observer.exit':'0','progress.jsonl':'{"status":"TARGET_EXITED"}',
                             'supervisor.jsonl':'{"status":"torchrun-exited"}',
                             'supervisor.exit':'0','torchrun-wrapper.exit':'0'}.items():
            (activity/name).write_text(content+'\n')
        exit_path=base/'exit';exit_path.write_text('0\n')
        sub=base/'subreaper.json';sub.write_text(json.dumps({'exit_code':0,'tree_empty_echild':True,
                      'adopted_children_signalled':0,'timed_out':False,'interrupted':False}))
        training.append(train);activities.append(activity);exits.append(exit_path);subreapers.append(sub)
        for rank in range(node*8,node*8+8):
            rows=[{'rank':rank,'iteration':i//2+1,'optimizer_step':i//2+1,'global_id':i,
                   'loss':1.0,'grad_norm':1.0,'physical_sequence_length':4096,'sequence_length':3000,
                   'supervised_tokens':500,'mtp_loss_tokens':499,'segment_lengths':[3000,1096],
                   'grid':[[1,2,2]]} for i in range(120)]
            (train/'trace'/f'dp_rank_{rank:05d}.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
            for step in range(10,60):
                directory=train/'flash_mfu_runtime'/f'iter_{step:07d}';directory.mkdir(parents=True,exist_ok=True)
                row={'schema_version':1,'status':'INCOMPLETE','rank':rank,'world_size':16,'dp_rank':rank,
                     'dp_size':16,'iteration':step,'gradient_accumulation':2,'elapsed_seconds':1.0,
                     'microbatches':[{'global_id':2*(step-1)+micro,'physical_tokens':4096,
                                      'nonpadding_tokens':3000,'supervised_tokens':500,
                                      'mtp_supervised_tokens':499,'segment_lengths':[3000,1096],
                                      'image_grid_thw':[[1,2,2]]} for micro in (0,1)], 'router':{}}
                (directory/f'rank_{rank:05d}_123.json').write_text(json.dumps(row))
    candidate=training[0]/'flash_mfu_window'/'window-session-1234567890'/'candidate.json';candidate.parent.mkdir(parents=True)
    candidate.write_text(json.dumps({'status':'PROVISIONAL_REQUIRES_ZERO_LAUNCHER_EXIT_AND_16_RANK_TRACES',
        'timing_scope':'coordinator_monotonic_encloses_all_ranks_and_updates','first_iteration':10,
        'last_iteration':59,'world_size':16,'completed_updates_per_rank':50,'session':'window-session-1234567890',
        'coordinator_start_ns':100,'coordinator_end_ns':200}))
    return {'session':'window-session-1234567890','training':training,'activities':activities,'launcher_exits':exits,
            'subreapers':subreapers},candidate


def test_all_ranks_must_have_complete_window_and_clean_exits(tmp_path):
    kw,candidate=fixture(tmp_path)
    result=check(**kw)
    assert result['status']=='READY_FOR_CONDITIONAL_MFU_AUDIT' and result['runtime_records']==800
    assert result['mfu']=='NOT_COMPUTED' and result['verified_updates_per_rank']==60
    assert result['observed_nonpadding_tokens']==4_800_000
    exit_path=kw['launcher_exits'][1];exit_path.write_text('143\n')
    with pytest.raises(ValueError,match='terminal evidence incomplete'):check(**kw)
    exit_path.write_text('0\n')
    runtime=kw['training'][1]/'flash_mfu_runtime/iter_0000042/rank_00011_123.json'
    raw=runtime.read_text();runtime.unlink()
    with pytest.raises(ValueError,match='missing or duplicate runtime'):check(**kw)
    runtime.write_text(raw)
    row=json.loads(raw);row['microbatches'][1]['global_id']-=1;runtime.write_text(json.dumps(row))
    with pytest.raises(ValueError,match='invalid runtime record'):check(**kw)
    runtime.write_text(raw)
    row=json.loads(raw);row['microbatches'][1]['nonpadding_tokens']-=1;runtime.write_text(json.dumps(row))
    with pytest.raises(ValueError,match='runtime/trace token geometry differs'):check(**kw)
    runtime.write_text(raw)
    row=json.loads(candidate.read_text());row['completed_updates_per_rank']=49;candidate.write_text(json.dumps(row))
    with pytest.raises(ValueError,match='window differs'):check(**kw)
