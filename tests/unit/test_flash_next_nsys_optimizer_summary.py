import sqlite3
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from flash_next_nsys_optimizer_summary import summary


def make(path):
    c=sqlite3.connect(path)
    c.execute('create table NVTX_EVENTS(start integer,end integer,globalTid integer,text text,textId integer)')
    c.execute('create table CUPTI_ACTIVITY_KIND_RUNTIME(start integer,globalTid integer,correlationId integer)')
    c.execute('create table CUPTI_ACTIVITY_KIND_MEMCPY(start integer,end integer,correlationId integer,copyKind integer,bytes integer)')
    c.executemany('insert into NVTX_EVENTS values(?,?,?,?,?)',[
        (100,200,42,'flash.adamw.d2h_enqueue group=0 bucket=0',None),
        (200,300,42,'flash.adamw.d2h_wait group=0 bucket=0',None),
        (300,450,42,'flash.adamw.cpu_adam group=0 bucket=0',None)])
    c.executemany('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?)',[(120,42,1),(130,42,2),(310,42,2)])
    c.executemany('insert into CUPTI_ACTIVITY_KIND_MEMCPY values(?,?,?,?,?)',[(150,170,1,2,64),(220,230,2,2,128),(300,310,3,1,256)])
    c.commit();c.close()


def test_unique_links_only_and_host_range_summaries(tmp_path):
    path=tmp_path/'profile.sqlite';make(path)
    out=summary(path);p=out['phases']
    assert p['d2h_enqueue']['host_duration_sum_ns']==100
    assert p['cpu_adam']['host_duration_median_ns']==150
    assert p['d2h_enqueue']['linked_gpu_memcpy_union_ns']==20
    assert p['d2h_enqueue']['linked_memcpy_bytes_by_raw_kind']=={'2':64}
    assert out['linkage_stats']['unique_memcpy_links']==1
    assert out['linkage_stats']['ambiguous_correlation_ids']==1
    assert out['linkage_stats']['unlinked_memcpy_events']==1


def test_rejects_overlapping_scopes_in_same_thread(tmp_path):
    path=tmp_path/'profile.sqlite';make(path)
    c=sqlite3.connect(path);c.execute("insert into NVTX_EVENTS values(150,250,42,'flash.adamw.cpu_adam',null)");c.commit();c.close()
    with pytest.raises(ValueError,match='overlapping'):
        summary(path)


def test_without_optimizer_ranges_cannot_claim_profile(tmp_path):
    path=tmp_path/'profile.sqlite';make(path)
    c=sqlite3.connect(path);c.execute('delete from NVTX_EVENTS');c.commit();c.close()
    with pytest.raises(ValueError,match='no optimizer'):
        summary(path)
