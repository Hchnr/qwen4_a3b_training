"""Exercise the pinned MFSDP v2 budget logic with CPU-only fake units.

No CUDA stream, communicator, real FSDP binding or numerical training is run.
"""
import pytest
import torch

pytest.importorskip('megatron.bridge')
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.execution_order import ExecutionEvent, ExecutionOrder
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.module import FsdpModule
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.phase import Phase
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.schedule_policy import SchedulePolicy


class Unit(torch.nn.Module):
    def __init__(self, name, elements, calls):
        super().__init__()
        self.unit_name, self.num_parameter_elements, self.calls = name, elements, calls

    def unshard(self, phase, *, wait):
        self.calls.append((self.unit_name, phase, wait))


@pytest.mark.parametrize(('budget', 'expected'), [
    (None, ['expert']), (0, []), (1, ['expert']), (128_000_000, ['expert']),
    (350_000_000, ['expert', 'decoder']),
    (400_000_000, ['expert', 'decoder', 'root']),
])
def test_real_scheduler_prefetches_complete_successors_and_can_exceed_budget(budget, expected):
    calls = []
    units = [Unit('expert', 314_572_800, calls), Unit('decoder', 70_884_608, calls),
             Unit('root', 1_271_398_400, calls)]
    kinds = [ExecutionEvent.Kind.PRE_FORWARD, ExecutionEvent.Kind.PRE_BACKWARD,
             ExecutionEvent.Kind.PRE_FORWARD]
    order = ExecutionOrder(ExecutionEvent(unit, kind) for unit, kind in zip(units, kinds, strict=True))
    FsdpModule._prefetch_parameter_groups(None, order, budget)
    assert [name for name, _, _ in calls] == expected
    assert all(not wait for _, _, wait in calls)
    if len(calls) >= 2:
        assert calls[1][1] is Phase.BACKWARD
    assert SchedulePolicy(forward_prefetch_size=budget, backward_prefetch_size=budget).forward_prefetch_size == budget
