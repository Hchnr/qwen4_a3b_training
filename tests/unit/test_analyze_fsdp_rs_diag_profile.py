import importlib.util
import json
from pathlib import Path
import sqlite3

import pytest

spec = importlib.util.spec_from_file_location('diag_analyzer', Path(__file__).resolve().parents[2] / 'tools/analyze_fsdp_rs_diag_profile.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_correlates_marker_runtime_and_kernel(tmp_path):
    path = tmp_path / 'events.sqlite'
    with sqlite3.connect(path) as c:
        c.executescript('''CREATE TABLE StringIds(id INTEGER,value TEXT);
          CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,globalTid INTEGER,text TEXT,textId INTEGER);
          CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,end INTEGER,globalTid INTEGER,correlationId INTEGER,nameId INTEGER);
          CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(correlationId INTEGER,start INTEGER,end INTEGER,demangledName INTEGER);''')
        meta = {'v':1, 'single_tensor_layout_candidate_only':True, 'group_size':1}
        c.execute('INSERT INTO NVTX_EVENTS VALUES(10,30,7,?,NULL)',(mod.PREFIX + json.dumps(meta),))
        c.execute('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(15,20,7,44,1)')
        c.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(44,50,1050,2)')
        c.execute('INSERT INTO StringIds VALUES(2,?)',('chunk_cat_cuda_kernel',))
    result = mod.analyze(path)
    assert result['markers'] == 1 and result['markers_without_correlated_kernel'] == 0
    assert result['ambiguous_kernel_correlations'] == 0
    assert result['groups']['candidate/group_size=1']['chunk_cat_sum_ms'] == pytest.approx(.001)
