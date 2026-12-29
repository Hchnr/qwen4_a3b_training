import importlib.util
from pathlib import Path
import sqlite3

import pytest


spec = importlib.util.spec_from_file_location('nsys_summary',
    Path(__file__).resolve().parents[2] / 'tools/flash_next_nsys_sqlite_summary.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_names_are_only_heuristics():
    assert module.POINTWISE.search('triton_poi_fused_add_mul_4')
    assert module.MATMUL.search('ampere_sgemm_128')
    assert module.COMM.search('ncclDevKernel_AllReduce')
    # Opaque or compiler-fused names can contain pointwise work without a match.
    assert module.POINTWISE.search('opaque_fused_operation') is None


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
    assert first['name_matched_matmul_union_ns'] == 35
    assert first['comm_matmul_overlap_ns'] == 15
    assert first['memcpy']['available'] is False and first['memcpy']['union_ns'] is None
    assert first['global_pids'] == [100]
    assert results[1]['comm_overlap_fraction'] is None
    clipped = module.read_sqlite(database, start=30, end=60)['devices'][0]
    assert clipped['name_matched_comm_union_ns'] == 30
    assert clipped['other_kernel_union_ns'] == 5
    assert clipped['comm_other_overlap_ns'] == 5


def test_memcpy_intervals_and_clipped_bytes_are_separate(database):
    con = sqlite3.connect(database)
    con.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY '
                '(start INTEGER, end INTEGER, deviceId INTEGER, copyKind INTEGER, bytes INTEGER)')
    con.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?, ?, ?)', [
        (15, 25, 0, 1, 100), (65, 85, 0, 2, 200), (0, 5, 2, 3, 30)])
    con.commit(); con.close()
    full = module.read_sqlite(database)
    x = full['devices'][0]['memcpy']
    assert x['available'] is True and x['union_ns'] == 30
    assert x['overlap_with_kernel_union_ns'] == 30
    assert x['whole_event_bytes_by_raw_kind'] == {'1': 100, '2': 200}
    assert full['memcpy_only_devices'] == [2]
    clipped = module.read_sqlite(database, start=20, end=70)['devices'][0]['memcpy']
    assert clipped['boundary_clipped_events'] == 2
    assert clipped['whole_event_bytes_by_raw_kind'] == {}
    assert clipped['union_ns'] == 10


def test_invalid_or_empty_capture_is_rejected(database, tmp_path):
    with pytest.raises(ValueError, match='from/to'):
        module.read_sqlite(database, start=5)
    with pytest.raises(ValueError, match='no CUDA'):
        module.read_sqlite(database, start=1000, end=1100)
    empty = tmp_path / 'missing.sqlite'
    sqlite3.connect(empty).close()
    with pytest.raises(ValueError, match='table missing'):
        module.read_sqlite(empty)
