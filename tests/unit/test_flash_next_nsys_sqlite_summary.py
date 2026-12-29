import importlib.util
from pathlib import Path
import sqlite3

import pytest


spec = importlib.util.spec_from_file_location('nsys_summary',
    Path(__file__).resolve().parents[2] / 'tools/flash_next_nsys_sqlite_summary.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.fixture
def database(tmp_path):
    path = tmp_path / 'test.sqlite'
    con = sqlite3.connect(path)
    con.execute('CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)')
    con.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL '
                '(start INTEGER, end INTEGER, deviceId INTEGER, demangledName INTEGER, globalPid INTEGER)')
    con.executemany('INSERT INTO StringIds VALUES (?, ?)', [(1, 'ncclDevKernel_AllReduce'),
        (2, 'vectorized_elementwise_kernel'), (3, 'ampere_gemm')])
    con.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?)', [
        (10, 50, 0, 1, 100), (40, 70, 0, 1, 100), (20, 30, 0, 2, 100),
        (55, 90, 0, 3, 100), (0, 10, 1, 3, 200)])
    con.commit(); con.close()
    return path


def test_union_intersection_and_capture_clipping(database):
    results = module.read_sqlite(database)['devices']
    assert [x['device_id'] for x in results] == [0, 1]
    first = results[0]
    assert first['kernel_active_union_ns'] == 80
    assert first['name_matched_comm_union_ns'] == 60
    assert first['other_kernel_union_ns'] == 45
    assert first['comm_other_overlap_ns'] == 25
    assert first['name_matched_elementwise_union_ns'] == 10
    assert first['global_pids'] == [100]
    assert results[1]['comm_overlap_fraction'] is None
    clipped = module.read_sqlite(database, start=30, end=60)['devices'][0]
    assert clipped['name_matched_comm_union_ns'] == 30
    assert clipped['other_kernel_union_ns'] == 5
    assert clipped['comm_other_overlap_ns'] == 5


def test_invalid_or_empty_capture_is_rejected(database, tmp_path):
    with pytest.raises(ValueError, match='from/to'):
        module.read_sqlite(database, start=5)
    with pytest.raises(ValueError, match='no CUDA'):
        module.read_sqlite(database, start=1000, end=1100)
    empty = tmp_path / 'missing.sqlite'
    sqlite3.connect(empty).close()
    with pytest.raises(ValueError, match='table missing'):
        module.read_sqlite(empty)
