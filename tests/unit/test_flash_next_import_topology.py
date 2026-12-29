"""WORLD16/EP8/EDP2 import topology rejects malformed local groups."""

from types import SimpleNamespace

import pytest
import torch.distributed as dist

from qwen_sft.megatron.flash_next.topology import validate_flash_next_import_topology


class Group:
    def __init__(self, members):
        self.members = tuple(members)


@pytest.fixture
def topology(monkeypatch):
    monkeypatch.setattr(dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(dist, 'get_world_size', lambda: 16)
    monkeypatch.setattr(dist, 'get_rank', lambda: 2)
    monkeypatch.setattr(dist, 'get_process_group_ranks', lambda group: list(group.members))
    return SimpleNamespace(tp=Group([2]), pp=Group([2]), cp=Group([2]), expt_tp=Group([2]),
                           ep=Group(range(8)), expt_dp=Group([2, 10]), dp=Group(range(16)))


def test_expected_world16_ep8_edp2(topology):
    result = validate_flash_next_import_topology(topology)
    assert result['ep'] == tuple(range(8)) and result['expt_dp'] == (2, 10)


@pytest.mark.parametrize('bad', ['world', 'tp', 'ep_size', 'edp_overlap', 'dp', 'missing'])
def test_rejects_incompatible_rank_groups(topology, monkeypatch, bad):
    if bad == 'world':
        monkeypatch.setattr(dist, 'get_world_size', lambda: 8)
    elif bad == 'tp':
        topology.tp = Group([2, 3])
    elif bad == 'ep_size':
        topology.ep = Group([2, 3])
    elif bad == 'edp_overlap':
        topology.expt_dp = Group([2, 3])
    elif bad == 'dp':
        topology.dp = Group([2] + list(range(16)))
    else:
        topology.expt_tp = None
    with pytest.raises(ValueError):
        validate_flash_next_import_topology(topology)
