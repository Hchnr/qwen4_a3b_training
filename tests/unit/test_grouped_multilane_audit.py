"""CPU validation of diagnostic record completeness, not numerical acceptance."""

import copy
import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def audit():
    path = Path(__file__).resolve().parents[2] / "tools/vision_forward_graph_p0/audit_multilane.py"
    spec = importlib.util.spec_from_file_location("grouped_multi_audit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _complete_rows(module, rank, seed):
    rows = []
    def add(event, **values):
        rows.append({"event": event, "rank": rank, **values})
    add("configuration", seed=seed, lanes=module.LANES, numerical_pass=None,
        graph_scope="one_three_layer_no_grad_forward")
    grid = [(s, m) for s in range(3) for m in range(4)]
    for s, m in grid:
        add("lane_order", step=s, slot=m, lanes=module.SCHEDULE[(s + m) % 4])
        for lane in module.LANES:
            candidate = lane in module.LANES[2:]
            add("microbatch", step=s, slot=m, lane=lane,
                intended_logical_group_replays=int(candidate), actual_group_replays=5 if candidate else 0)
            add("checkpoint_outer_rng", step=s, slot=m, lane=lane, restored=True)
            for layer in range(3):
                add("checkpoint_layer_rng", step=s, slot=m, lane=lane, layer=layer, matches_forward=True)
                for frame in range(3):
                    add("frame_perturbation", step=s, slot=m, lane=lane, layer=layer, frame=frame,
                        other_frames_bitwise_equal=True, perturbed_frame_changed=True, same_rng_transition=True)
        for trial, reference in module.PAIRS:
            for layer in range(3):
                for phase in ("logical_forward", "checkpoint_recompute"):
                    add("rng_comparison", step=s, slot=m, lane=trial, reference=reference,
                        layer=layer, phase=phase, matches_baseline=True)
    for step in range(3):
        add("stale_graph_rejected", step=step, graph_handles=8, before_and_after_update=True,
            cuda_replay_launched=False)
    names = [f"layer.parameter_{i:02d}" for i in range(36)]
    positions = ([('initial_weight', -1, None, name) for name in names]
                 + [('activations', s, m, n) for s, m in grid for n in ('input', 'output', 'input_grad', 'upstream')]
                 + [('parameter_gradient', s, m, name) for s, m in grid for name in names]
                 + [('adam_state', s, None, f'{kind}/{name}') for s in range(3) for name in names
                    for kind in ('master_fp32', 'exp_avg_fp32', 'exp_avg_sq_fp32', 'weight_bf16')])
    finite = {'nan': 0, 'posinf': 0, 'neginf': 0}
    for trial, reference in module.PAIRS:
        for category, step, slot, name in positions:
            add("tensor_metrics", trial=trial, reference=reference, category=category, step=step, slot=slot, name=name,
                metrics={"max_abs": 0, "reference_nonfinite": finite.copy(), "actual_nonfinite": finite.copy()})
    add("memory", peak_allocated_bytes=10, peak_reserved_bytes=12, num_alloc_retries=0, num_ooms=0)
    add("complete_metrics_only", updates_completed=3, numerical_pass=None)
    return rows


def test_audit_requires_complete_four_lane_records_without_declaring_equivalence(audit):
    rows = _complete_rows(audit, rank=0, seed=132)
    assert audit.audit_rank(rows, 0, 132)["peak_allocated_bytes"] == 10
    damaged = copy.deepcopy(rows)
    target = next(i for i, r in enumerate(damaged) if r["event"] == "frame_perturbation")
    damaged[target]["other_frames_bitwise_equal"] = False
    with pytest.raises(ValueError, match="frame isolation"):
        audit.audit_rank(damaged, 0, 132)
    damaged = copy.deepcopy(rows)
    target = next(i for i, r in enumerate(damaged) if r["event"] == "tensor_metrics")
    damaged[target]["metrics"]["actual_nonfinite"]["nan"] = 1
    with pytest.raises(ValueError, match="nonfinite"):
        audit.audit_rank(damaged, 0, 132)
    damaged = copy.deepcopy(rows)
    target = next(i for i, r in enumerate(damaged) if r["event"] == "lane_order")
    damaged.insert(target, copy.deepcopy(damaged[target]))
    with pytest.raises(ValueError, match="duplicate lane_order"):
        audit.audit_rank(damaged, 0, 132)
