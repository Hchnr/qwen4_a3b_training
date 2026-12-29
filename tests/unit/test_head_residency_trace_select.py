import importlib.util
import json
from pathlib import Path
import pytest


def module():
    path=Path(__file__).resolve().parents[2]/'tools/head_residency_gate/trace_select.py'
    spec=importlib.util.spec_from_file_location('head_trace_select',path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


def test_selects_execution_rank_from_all_owner_files_and_rejects_duplicates(tmp_path):
    records={owner:[] for owner in range(8)}
    for rank in range(8):
        for slot in range(4):
            owner=(rank+slot)%8
            records[owner].append({'rank':owner,'iteration':5,'execution_rank':rank,'execution_microbatch':slot})
    for owner,rows in records.items():
        (tmp_path/f'dp_rank_{owner:05d}.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    result=module().select_training_rows(tmp_path,5)
    assert len(result)==32
    assert result[(0,3)][0].name=='dp_rank_00003.jsonl'
    path=tmp_path/'dp_rank_00000.jsonl'
    with path.open('a') as f:f.write(json.dumps(records[0][0])+'\n')
    with pytest.raises(ValueError,match='duplicate'):
        module().select_training_rows(tmp_path,5)


def test_rejects_forged_owner_in_trace(tmp_path):
    for owner in range(8):
        rows=[{'rank': owner, 'iteration':5, 'execution_rank':owner, 'execution_microbatch':slot} for slot in range(4)]
        if owner==3: rows[0]['rank']=2
        (tmp_path/f'dp_rank_{owner:05d}.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    with pytest.raises(ValueError,match='owner mismatch'):
        module().select_training_rows(tmp_path,5)
