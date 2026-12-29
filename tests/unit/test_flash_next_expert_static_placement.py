from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from qwen_sft.megatron.flash_next.expert_static_placement import (
    placement_digest, redistribute_experts, remap_dense_routing, validate_permutation,
)


class _GlooGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, group):
        ctx.group = group
        ctx.rank = dist.get_rank(group)
        outputs = [torch.empty_like(value) for _ in range(dist.get_world_size(group))]
        dist.all_gather(outputs, value, group=group)
        return torch.stack(outputs)

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous()
        dist.all_reduce(grad, group=ctx.group)
        return grad[ctx.rank], None


def test_permutation_validation_and_identity():
    assert validate_permutation([3, 0, 1, 2], ep_size=2) == (3, 0, 1, 2)
    assert placement_digest([3, 0, 1, 2], ep_size=2) == placement_digest((3, 0, 1, 2), ep_size=2)
    assert placement_digest([3, 0, 1, 2], ep_size=2) != placement_digest([0, 1, 2, 3], ep_size=2)
    for perm, ep in (([0, 0], 2), ([0, True], 2), ([1, 2], 2), ([0, 1, 2], 2), ([], 1)):
        with pytest.raises(ValueError):
            validate_permutation(perm, ep_size=ep)


def test_post_topk_mapping_preserves_ties_outputs_and_gradients():
    perm = torch.tensor([7, 0, 6, 1, 5, 2, 4, 3], dtype=torch.long)
    torch.manual_seed(17)
    init_logits = torch.randn(5, 8)
    init_logits[0, :] = 1  # Exact top-k tie is resolved on semantic logits before remapping.
    init_experts = torch.randn(8, 3)
    init_x = torch.randn(5, 3)
    outputs = []
    for moved in (False, True):
        logits = init_logits.clone().requires_grad_()
        experts = init_experts.clone().requires_grad_()
        x = init_x.clone().requires_grad_()
        chosen = logits.topk(3, dim=1).indices
        mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(1, chosen, True)
        probs = torch.softmax(logits.masked_fill(~mask, float('-inf')), dim=1)
        if moved:
            probs, mask = remap_dense_routing(probs, mask, perm)
            expert_values = experts.index_select(0, perm)
            assert torch.equal(mask, torch.zeros_like(mask).scatter_(1, chosen, True).index_select(1, perm))
        else:
            expert_values = experts
        result = ((probs @ expert_values) * x).sum()
        result.backward()
        outputs.append((result.detach(), logits.grad, experts.grad, x.grad))
    for a, b in zip(*outputs, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match='dense'):
        remap_dense_routing(torch.ones(2, 8), torch.ones(2, 8), perm)


def _run_distributed(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', rank=rank, world_size=4,
                            timeout=timedelta(seconds=45))
    try:
        groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        group = groups[rank // 2]
        edp_groups = [dist.new_group([0, 2]), dist.new_group([1, 3])]
        edp = edp_groups[rank % 2]
        local_ep_rank = rank % 2
        params = [[torch.nn.Parameter(torch.full(shape, float(semantic * 100 + offset), dtype=torch.bfloat16))
                   for semantic in range(local_ep_rank * 4, (local_ep_rank + 1) * 4)]
                  for shape, offset in (((2, 3), 0), ((3, 2), 1000))]
        perm = [7, 0, 6, 1, 5, 2, 4, 3]
        def routed_forward(moved):
            # Actual two-rank EP communication and autograd, with a small toy
            # expert operation. This is not the production MoE dispatcher.
            torch.manual_seed(41 + rank)
            logits = torch.randn(5, 8, requires_grad=True)
            x = torch.randn(5, 6, requires_grad=True)
            ids = logits.topk(3, dim=1).indices
            mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(1, ids, True)
            probs = torch.softmax(logits.masked_fill(~mask, float('-inf')), dim=1)
            if moved:
                probs, mask = remap_dense_routing(probs, mask, torch.tensor(perm, dtype=torch.long))
            weights = torch.stack(params[0]).reshape(4, 6).float()
            all_weights = _GlooGather.apply(weights, group).reshape(8, 6)
            y = (probs @ all_weights * x).sum() / 1000
            y.backward()
            for p in params[0]:
                dist.all_reduce(p.grad, group=edp)
            # A WORLD audit lets every rank compare each semantic gradient.
            local = [p.grad.detach().float().tolist() for p in params[0]]
            gathered = [None] * 4
            dist.all_gather_object(gathered, local)
            return y.detach(), logits.grad, x.grad, gathered

        baseline = routed_forward(False)
        for p in params[0]:
            p.grad = None
        result = redistribute_experts('trunk.0', params, perm, ep_group=group)
        assert result['local_experts'] == 4 and result['parameter_groups'] == 2
        for k, offset in ((0, 0), (1, 1000)):
            for i, actual in enumerate(params[k]):
                expected = perm[local_ep_rank * 4 + i] * 100 + offset
                assert torch.equal(actual, torch.full_like(actual, expected))
        placed = routed_forward(True)
        for a, b in zip(baseline[:3], placed[:3], strict=True):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        for physical, semantic in enumerate(perm):
            for replica in range(2):
                old_rank, old_slot = replica * 2 + semantic // 4, semantic % 4
                new_rank, new_slot = replica * 2 + physical // 4, physical % 4
                old_grad = torch.tensor(baseline[3][old_rank][old_slot])
                new_grad = torch.tensor(placed[3][new_rank][new_slot])
                torch.testing.assert_close(old_grad, new_grad, atol=1e-5, rtol=1e-5)
        for p in params[0]:
            p.grad = None
        before = [[t.detach().clone() for t in row] for row in params]
        wrong = [0, 1, 2, 3, 4, 5, 6, 7] if rank == 3 else perm
        with pytest.raises(ValueError, match='metadata differs'):
            redistribute_experts('trunk.1', params, wrong, ep_group=group)
        for p, q in zip([p for row in params for p in row], [p for row in before for p in row], strict=True):
            assert torch.equal(p, q)
        if rank == 1:
            params[0][0].grad = torch.ones_like(params[0][0])
        with pytest.raises(ValueError, match='preflight failed'):
            redistribute_experts('trunk.2', params, perm, ep_group=group)
        for p, q in zip([p for row in params for p in row], [p for row in before for p in row], strict=True):
            assert torch.equal(p, q)
        if rank == 1:
            params[0][0].grad = None
        # Four EP peers, zero-sized splits and a directional cycle ensure the
        # input/output split matrices need not be symmetric rank by rank.
        for permutation in ([0, 1, 2, 3, 4, 5, 6, 7], [2, 3, 4, 5, 6, 7, 0, 1]):
            weights = [[torch.nn.Parameter(torch.tensor([float(2 * rank + i)])) for i in range(2)]]
            redistribute_experts('trunk.3', weights, permutation, ep_group=dist.group.WORLD)
            assert [int(p.item()) for p in weights[0]] == permutation[rank * 2:rank * 2 + 2]
        weights = [[torch.nn.Parameter(torch.tensor([float(2 * rank + i)])) for i in range(2)]]
        old = [p.detach().clone() for p in weights[0]]
        real_stack = torch.stack
        def fail_stack(*_args, **_kwargs):
            raise RuntimeError('injected allocation failure')
        if rank == 1:
            torch.stack = fail_stack
        try:
            with pytest.raises(RuntimeError, match='staging allocation failed'):
                redistribute_experts('trunk.4', weights, list(range(8)), ep_group=dist.group.WORLD)
        finally:
            torch.stack = real_stack
        assert all(torch.equal(a, b) for a, b in zip(weights[0], old, strict=True))
    finally:
        dist.destroy_process_group()


def test_world4_ep2_edp2_migration_and_global_preflight(tmp_path: Path):
    if not dist.is_gloo_available():
        pytest.skip('Gloo unavailable')
    mp.start_processes(_run_distributed, args=(str(tmp_path / 'rendezvous'),), nprocs=4, join=True,
                       start_method='spawn')
