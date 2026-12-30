"""The b759 GA2 trace has two microbatches per update, not one."""
import json
import pytest
from tools.flash_native4k.flash_next_teardown_guard import check_trace


def test_ga2_12_step_trace_and_tampering(tmp_path):
    path=tmp_path/'trace.jsonl'
    rows=[{'rank':3,'iteration':i//2+1,'optimizer_step':i//2+1,'global_id':i,
           'loss':1.0,'grad_norm':1.0} for i in range(24)]
    def write():path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    write();assert len(check_trace(path,3,12))==64
    rows.pop();write()
    with pytest.raises(ValueError,match='exactly two'):check_trace(path,3,12)
    rows.append({'rank':3,'iteration':12,'optimizer_step':12,'global_id':23,'loss':1.0,'grad_norm':1.0})
    rows[1]['global_id']=0;write()
    with pytest.raises(ValueError,match='global ID'):check_trace(path,3,12)
    rows[1]['global_id']=1;rows[1]['loss']=float('nan');write()
    with pytest.raises(ValueError,match='nonfinite'):check_trace(path,3,12)
