"""CPU-only contracts for GA2 timing, trace geometry and completion."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.flash_native4k.flash_next_ga2_window import check_mode,check_candidate
from tools.flash_native4k.flash_next_perf_probe import invoke_and_validate,validate_completed_run
from tools.flash_native4k.flash_next_teardown_guard import check_trace,run_and_mark


def candidate(session='window-session-1234567890'):
    return {'status':'PROVISIONAL_REQUIRES_ZERO_LAUNCHER_EXIT_AND_16_RANK_TRACES',
            'timing_scope':'coordinator_monotonic_encloses_all_ranks_and_updates',
            'first_iteration':10,'last_iteration':59,'world_size':16,
            'completed_updates_per_rank':50,'session':session,
            'coordinator_start_ns':100,'coordinator_end_ns':200}


def test_explicit_horizon_and_session_window():
    assert check_mode(12,{},'window-session-1234567890') is None
    assert check_mode(60,{'QWEN_FLASH_MFU_WINDOW':'10:59','QWEN_FLASH_MFU_SESSION':'window-session-1234567890'},'window-session-1234567890')=='10:59'
    for steps,env,session in [(12,{'QWEN_FLASH_MFU_WINDOW':'10:59'},'window-session-1234567890'),
                              (60,{},'window-session-1234567890'),(60,{'QWEN_FLASH_MFU_WINDOW':'9:58',
                              'QWEN_FLASH_MFU_SESSION':'window-session-1234567890'},'window-session-1234567890'),
                              (60,{'QWEN_FLASH_MFU_WINDOW':'10:59',
                              'QWEN_FLASH_MFU_SESSION':'other'},'window-session-1234567890'),(59,{},'window-session-1234567890'),(60,{},'../bad')]:
        with pytest.raises(ValueError):check_mode(steps,env,session)


@pytest.mark.parametrize('field,value', [('first_iteration',9),('last_iteration',60),
    ('world_size',8),('completed_updates_per_rank',49),('session','other'),
    ('coordinator_end_ns',100),('status','PASS')])
def test_candidate_rejects_window_or_result_tampering(tmp_path,field,value):
    p=tmp_path/'candidate.json';row=candidate();p.write_text(json.dumps(row))
    assert check_candidate(p,'window-session-1234567890')==row
    row[field]=value;p.write_text(json.dumps(row))
    with pytest.raises(ValueError):check_candidate(p,'window-session-1234567890')


@pytest.mark.parametrize('steps',[12,60])
def test_ga2_trace_requires_two_ordered_microbatches_and_step_ids(tmp_path,steps):
    p=tmp_path/'trace.jsonl';rows=[]
    for i in range(steps*2):
        rows.append({'rank':3,'iteration':i//2+1,'optimizer_step':i//2+1,'global_id':i,'loss':1.0,'grad_norm':1.0})
    def write():p.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    write();assert len(check_trace(p,3,steps))==64
    rows.pop();write()
    with pytest.raises(ValueError,match='exactly two'):check_trace(p,3,steps)
    rows.append({'rank':3,'iteration':steps,'optimizer_step':steps,'global_id':steps*2-1,'loss':1.0,'grad_norm':1.0})
    rows[1]['global_id']=0;write()
    with pytest.raises(ValueError,match='global ID'):check_trace(p,3,steps)
    rows[1]['global_id']=1;rows[1]['loss']=float('nan');write()
    with pytest.raises(ValueError,match='nonfinite'):check_trace(p,3,steps)
    rows[1]['loss']=1.0;rows[1]['global_id']=True;write()
    with pytest.raises(ValueError,match='global ID'):check_trace(p,3,steps)


def test_systemexit_zero_still_checks_all_steps_and_candidate(tmp_path):
    output=tmp_path/'training';p=output/'flash_mfu_window'/'window-session-1234567890'/'candidate.json'
    p.parent.mkdir(parents=True);p.write_text(json.dumps(candidate()))
    def exit_zero():raise SystemExit(0)
    b=SimpleNamespace(steps=59)
    def validate():validate_completed_run(b,60,output,0,'window-session-1234567890',check_candidate)
    with pytest.raises(RuntimeError,match='boundary call count'):
        invoke_and_validate(exit_zero,validate)
    b.steps=60
    with pytest.raises(SystemExit) as caught:invoke_and_validate(exit_zero,validate)
    assert caught.value.code==0
    p.unlink()
    with pytest.raises(ValueError,match='missing provisional'):
        invoke_and_validate(exit_zero,validate)
