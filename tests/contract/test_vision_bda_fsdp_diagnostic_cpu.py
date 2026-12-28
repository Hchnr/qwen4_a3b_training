"""CPU/Gloo integration of the diagnostic's real FSDP2 GA gradient readers.

This is not the CUDA/TE correctness gate; it validates the instrumentation's
parameter lookup and resident/reduced gradient stages over three updates.
"""

from datetime import timedelta
from pathlib import Path

import pytest


def _worker(rank, directory):
    import copy
    import importlib.util
    import sys

    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.fsdp import fully_shard

    gate_dir = Path(__file__).resolve().parents[2] / "tools/vision_bda_graph_gate"
    sys.path.insert(0, str(gate_dir))
    spec = importlib.util.spec_from_file_location("fsdp_diagnostic_cpu", gate_dir / "fsdp_adam_metrics.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    dist.init_process_group("gloo", init_method=(Path(directory) / "pg").as_uri(), rank=rank,
                            world_size=2, timeout=timedelta(seconds=120))
    try:
        torch.manual_seed(41)
        template = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.GELU(), torch.nn.Linear(4, 4))
        mesh = DeviceMesh.from_group(dist.group.WORLD, "cpu")
        models = {lane: fully_shard(copy.deepcopy(template), mesh=mesh, reshard_after_forward=False)
                  for lane in gate.LANES}
        group_entries = {lane: gate._fsdp_entries(model) for lane, model in models.items()}
        opts = {lane: torch.optim.SGD(model.parameters(), lr=0.01) for lane, model in models.items()}
        for step in range(3):
            for opt in opts.values():
                opt.zero_grad()
            for slot in range(4):
                snapshots = {}
                for lane, model in models.items():
                    final = slot == 3
                    model.set_requires_gradient_sync(final, recurse=False)
                    model.set_reshard_after_backward(final, recurse=False)
                    x = torch.full((2, 4), rank + step + slot / 8, requires_grad=True)
                    model(x).square().sum().backward()
                    group, entries = group_entries[lane]
                    assert group.is_unsharded == (not final)
                    snapshots[lane] = {name: gate.read_fsdp_gradient(fp, final_microbatch=final)[0].clone()
                                       for name, fp in entries.items()}
                for lane in gate.LANES[1:]:
                    assert snapshots[lane].keys() == snapshots["baseline_a"].keys()
                    for name in snapshots[lane]:
                        torch.testing.assert_close(snapshots[lane][name], snapshots["baseline_a"][name], rtol=0, atol=0)
            for opt in opts.values():
                opt.step()
    finally:
        dist.destroy_process_group()


def test_three_lanes_three_updates_real_fsdp2_ga4_cpu(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_gloo_available():
        pytest.skip("CPU FSDP2 integration needs Gloo")
    torch.multiprocessing.spawn(_worker, args=(str(tmp_path),), nprocs=2)
