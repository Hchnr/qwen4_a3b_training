from pathlib import Path

import pytest

from qwen_sft.megatron.flash_next.conversion_preflight import (
    GIB, MIN_NODE_HEADROOM, host_memory_preflight, validate_group_locality, validate_launch_environment,
    validate_node_inventory,
)


def test_node_memory_credits_only_half_inactive_cache(tmp_path: Path):
    (tmp_path / 'memory.max').write_text(str(1800 * GIB))
    (tmp_path / 'memory.current').write_text(str(1700 * GIB))
    (tmp_path / 'memory.stat').write_text(f'inactive_file {900 * GIB}\n')
    meminfo = tmp_path / 'meminfo'
    meminfo.write_text(f'MemAvailable: {1000 * GIB // 1024} kB\n')
    report = host_memory_preflight(cgroup=tmp_path, meminfo=meminfo)
    assert report['conservative_available_bytes'] == 550 * GIB
    assert report['required_bytes'] == MIN_NODE_HEADROOM
    (tmp_path / 'memory.stat').write_text(f'inactive_file {800 * GIB}\n')
    with pytest.raises(ValueError, match='512 GiB'):
        host_memory_preflight(cgroup=tmp_path, meminfo=meminfo)
    (tmp_path / 'memory.max').write_text('max')
    with pytest.raises(ValueError, match='finite'):
        host_memory_preflight(cgroup=tmp_path, meminfo=meminfo)


def test_launch_and_world_inventory_reject_unsafe_placements():
    launch = validate_launch_environment({'WORLD_SIZE': '16', 'LOCAL_WORLD_SIZE': '8', 'RANK': '9', 'LOCAL_RANK': '1'})
    assert launch['rank'] == 9 and launch['local_rank'] == 1
    with pytest.raises(ValueError, match='WORLD16'):
        validate_launch_environment({'WORLD_SIZE': '8', 'LOCAL_WORLD_SIZE': '8', 'RANK': '0', 'LOCAL_RANK': '0'})
    reports = [{'rank': rank, 'local_rank': rank % 8, 'hostname': f'host{rank // 8}',
                'gpu_uuid': f'gpu{rank}'} for rank in range(16)]
    validate_node_inventory(reports)
    validate_group_locality({'ep': tuple(range(8)), 'expt_dp': (0, 8)}, reports)
    with pytest.raises(ValueError, match='node-local EP8'):
        validate_group_locality({'ep': tuple(range(8)), 'expt_dp': (0, 1)}, reports)
    reports[3]['gpu_uuid'] = reports[2]['gpu_uuid']
    with pytest.raises(ValueError, match='unique GPU UUIDs'):
        validate_node_inventory(reports)
    reports[3]['gpu_uuid'] = 'gpu3'
    reports[3]['hostname'], reports[9]['hostname'] = reports[9]['hostname'], reports[3]['hostname']
    with pytest.raises(ValueError, match='local ranks|within one host'):
        validate_node_inventory(reports)
