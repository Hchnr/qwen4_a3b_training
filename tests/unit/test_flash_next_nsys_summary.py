import importlib.util
from pathlib import Path
import sqlite3
import sys


spec = importlib.util.spec_from_file_location(
    'flash_next_nsys_summary', Path(__file__).resolve().parents[2] / 'tools/flash_next_nsys_summary.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_union_and_intersection_handle_nested_and_overlapping_intervals():
    left = [(0, 10), (2, 4), (10, 12), (20, 25)]
    right = [(5, 8), (9, 23), (30, 30)]
    assert module.merge(left) == [(0, 12), (20, 25)]
    assert module.intersection(left, right) == [(5, 8), (9, 12), (20, 23)]
    assert module.duration(module.intersection(left, right)) == 9


def test_kernel_name_categories_are_labels_not_graph_attribution():
    assert module.name_tags('nvjet_sm90_tst_TNT') == ['gemm_name_or_nvjet']
    assert module.name_tags('flash_attn_fwd') == ['attention_qsa_name']
    assert module.name_tags('_unpermute_kernel') == ['moe_or_reordering_name']
    assert module.name_tags('kernel_kernel') == []


def test_nccl_runtime_to_thread_scope_and_time_window(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
    corr_spec = importlib.util.spec_from_file_location(
        'flash_next_nsys_fsdp_correlation',
        Path(__file__).resolve().parents[2] / 'tools/flash_next_nsys_fsdp_correlation.py')
    corr = importlib.util.module_from_spec(corr_spec)
    corr_spec.loader.exec_module(corr)
    path = tmp_path / 'test.sqlite'
    c = sqlite3.connect(path)
    c.executescript('create table StringIds(id integer,value text);'
                    'create table NVTX_EVENTS(globalTid integer,start integer,end integer,text text,textId integer);'
                    'create table CUPTI_ACTIVITY_KIND_KERNEL(correlationId integer,start integer,end integer,'
                    'deviceId integer,demangledName integer);'
                    'create table CUPTI_ACTIVITY_KIND_RUNTIME(correlationId integer,globalTid integer,start integer,end integer);')
    c.executemany('insert into StringIds values (?,?)', [(1, 'ncclAllGather'), (2, 'ncclReduceScatter')])
    c.executemany('insert into NVTX_EVENTS values (?,?,?,?,?)', [
        (1, 0, 100, 'flash.train_step', None), (1, 0, 50, 'flash.forward', None),
        (1, 11, 29, 'MFSDP module.language_model.layer.0.mlp.experts unshard', None),
        (1, 50, 100, 'flash.backward', None), (1, 10, 30, 'flash.fsdp_unshard_dispatch', None),
        (2, 55, 75, 'flash.fsdp_inner_reduce_dispatch', None)])
    c.executemany('insert into CUPTI_ACTIVITY_KIND_KERNEL values (?,?,?,?,?)', [
        (42, 20, 25, 0, 1), (43, 61, 65, 0, 2), (44, 110, 120, 0, 1)])
    c.executemany('insert into CUPTI_ACTIVITY_KIND_RUNTIME values (?,?,?,?)', [
        (42, 1, 14, 15), (43, 2, 60, 61), (44, 1, 105, 106)])
    c.commit(); c.close()
    result = corr.summarize(path)
    assert result['nccl_kernels'] == result['uniquely_correlated_runtime_launches'] == 2
    assert result['kinds']['allgather']['matched_scopes']['flash.fsdp_unshard_dispatch'] == 1
    assert result['allgather_by_narrowest_unshard_module_scope']['expert_parameter_unshard']['kernels'] == 1
    assert result['kinds']['reducescatter']['matched_scopes']['flash.fsdp_inner_reduce_dispatch'] == 1
    assert result['fsdp_launches_with_global_phase_overlap']['flash.fsdp_inner_reduce_dispatch:reducescatter']['flash.backward'] == 1
