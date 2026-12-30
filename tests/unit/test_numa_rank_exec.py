import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT=Path(__file__).resolve().parents[2]/'tools'/'numa_rank_exec.py'
SPEC=importlib.util.spec_from_file_location('numa_rank_exec',SCRIPT)
module=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def records():
    # Eight physical cores per node with two hardware threads each.
    return [(node,core,node,(node*100+core,node*100+core+32))
            for node in (0,1) for core in range(8)]


def test_disjoint_physical_cores_within_each_gpu_numa_group():
    mapping=[0,0,1,1]
    allocated=[module.allocate_rank(records(),mapping,rank,4) for rank in range(4)]
    cpus=[x[1] for x in allocated]
    cores=[set(x[2]) for x in allocated]
    for left in range(4):
        assert len(cpus[left])==4
        for right in range(left+1,4):
            assert cpus[left].isdisjoint(cpus[right])
            assert cores[left].isdisjoint(cores[right])
    assert [x[0] for x in allocated]==mapping


def test_fails_when_one_numa_node_has_insufficient_allowed_cores():
    with pytest.raises(ValueError,match='lacks enough'):
        module.allocate_rank(records(),[0,0,1,1],0,5)
    with pytest.raises(ValueError,match='NUMA node'):
        module.allocate_rank(records(),[0,-1],0,1)


@pytest.mark.parametrize('text',['','2-1','-1','0,,2','0,x'])
def test_invalid_cpu_lists_rejected(text):
    with pytest.raises(ValueError):module.parse_cpu_list(text)


def test_cpu_list_ranges_and_visible_gpu_mapping():
    assert module.parse_cpu_list('0-2,4,6-7')=={0,1,2,4,6,7}
    inventory=module.parse_gpu_inventory('0, 00000000:19:00.0\n1, 00000000:3B:00.0\n')
    assert inventory=={0:'0000:19:00.0',1:'0000:3b:00.0'}
    assert module.visible_gpu_indices(inventory,'1,0')==[1,0]
    with pytest.raises(ValueError):module.visible_gpu_indices(inventory,'GPU-uuid')
    with pytest.raises(ValueError):module.visible_gpu_indices(inventory,'1,1')


def test_policy_read_is_nonmutating_and_reports_unavailable_architecture(monkeypatch):
    before=set(os.sched_getaffinity(0))
    original=module.memory_policy()
    assert original['status'] in ('available','unavailable')
    monkeypatch.setattr(module.platform,'machine',lambda:'not-supported')
    assert module.memory_policy()['status']=='unavailable'
    assert set(os.sched_getaffinity(0))==before


def test_sysfs_topology_honors_restricted_cpuset(tmp_path):
    root=tmp_path/'sys'
    for cpu,core,node in [(0,0,0),(1,1,0),(8,0,0),(9,1,0),(2,0,1),(10,0,1)]:
        base=root/'devices/system/cpu'/f'cpu{cpu}'
        (base/'topology').mkdir(parents=True)
        (base/'topology'/'physical_package_id').write_text(str(node))
        (base/'topology'/'core_id').write_text(str(core))
        (base/f'node{node}').mkdir()
    result=module.read_topology(root,{1,8,9,10})
    assert result==[(0,0,0,(8,)),(0,1,0,(1,9)),(1,0,1,(10,))]


def test_mismatched_parent_mask_fails_before_exec_and_no_default_binding(tmp_path):
    marker=tmp_path/'executed'
    current=set(os.sched_getaffinity(0))
    outsider=max(current)+100000
    proc=subprocess.run([sys.executable,str(SCRIPT),'--expected-cpus',str(outsider),'--',
                         sys.executable,'-c',f'open({str(marker)!r},"w").close()'],
                        capture_output=True,text=True)
    assert proc.returncode!=0 and 'differs' in proc.stderr
    assert not marker.exists()
    proc=subprocess.run([sys.executable,str(SCRIPT)],capture_output=True,text=True)
    assert proc.returncode!=0
    assert set(os.sched_getaffinity(0))==current
