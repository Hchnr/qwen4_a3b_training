"""Two-GPU EP2 NCCL toy expert migration + real Megatron top-10 router + torch FSDP2.

Synthetic data and small expert vectors, not actual Megatron MoELayer, TE grouped
GEMM, Megatron FSDP v2, Action58, checkpoint/restart or a throughput benchmark.
This script must run only on two explicitly free GPUs; it does not own resource
admission or cleanup of other jobs. Its caller controls the timeout/output.
"""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.transformer_config import TransformerConfig
from qwen_sft.megatron.flash_next.expert_static_placement import redistribute_experts
from qwen_sft.megatron.flash_next.expert_diagnostic import _route_hook


class Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        ctx.rank = dist.get_rank()
        all_values = [torch.empty_like(value) for _ in range(2)]
        dist.all_gather(all_values, value)
        return torch.stack(all_values)

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous()
        dist.all_reduce(grad)
        return grad[ctx.rank]


class RouterContainer(torch.nn.Module):
    """Wrap the real router because FSDP2 cannot change TopKRouter's class layout."""
    def __init__(self, router):
        super().__init__()
        self.router = router

    def forward(self, value):
        return self.router(value)


def local(t):
    return t.to_local() if hasattr(t, 'to_local') else t


def main():
    rank, local_rank = int(os.environ['RANK']), int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE']) == 2 and local_rank in (0, 1)
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    torch.set_num_threads(2)
    dist.init_process_group('nccl', device_id=device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.monotonic()
    mesh = init_device_mesh('cuda', (2,))
    cfg = TransformerConfig(num_layers=1, hidden_size=128, num_attention_heads=4,
        num_moe_experts=16, moe_router_topk=10, moe_router_load_balancing_type='none',
        moe_aux_loss_coeff=0, moe_token_dispatcher_type='alltoall', add_bias_linear=False,
        bf16=True, moe_router_dtype='fp32', params_dtype=torch.bfloat16, perform_initialization=False)
    pg = SimpleNamespace(tp=None, expt_tp=None, cp=SimpleNamespace(size=lambda: 1), tp_cp=None, tp_dp_cp=None)
    base = RouterContainer(TopKRouter(cfg, pg_collection=pg))
    moved = RouterContainer(TopKRouter(cfg, pg_collection=pg))
    torch.manual_seed(20261230)
    with torch.no_grad():
        shared = torch.randn(base.router.weight.shape) * .01
        base.router.weight.copy_(shared); moved.router.weight.copy_(shared)
    # Reflect native builder: register an index while router is CPU-resident,
    # then move it with the module before FSDP. The hook reads the live buffer.
    perm = [15,0,14,1,13,2,12,3,11,4,10,5,9,6,8,7]
    moved.router.register_buffer('_qwen_expert_placement', torch.tensor(perm), persistent=False)
    moved.router.register_forward_hook(_route_hook())
    base.to(device=device, dtype=torch.bfloat16); moved.to(device=device, dtype=torch.bfloat16)
    if moved.router._qwen_expert_placement.device != device:
        raise RuntimeError('placement index did not move with the router')
    before = []
    for semantic in range(rank * 8, (rank + 1) * 8):
        g = torch.Generator(device='cpu').manual_seed(1000 + semantic)
        before.append(torch.nn.Parameter(torch.randn(128, generator=g).to(device, torch.bfloat16)))
    after = [torch.nn.Parameter(p.detach().clone()) for p in before]
    torch.cuda.synchronize(); before_migration = torch.cuda.memory_allocated(device)
    t_migrate = time.monotonic()
    audit = redistribute_experts('toy.0', [after], perm, ep_group=dist.group.WORLD)
    migration_s = time.monotonic() - t_migrate
    torch.cuda.synchronize()
    peak_migration = torch.cuda.max_memory_allocated(device)
    # FSDP2 covers the real router only. Expert vectors retain EP ownership;
    # this avoids incorrectly treating distinct EP expert shards as DP replicas.
    fully_shard(base, mesh=mesh); fully_shard(moved, mesh=mesh)
    gen = torch.Generator(device='cpu').manual_seed(5000 + rank)
    initial = torch.randn(12, 1, 128, generator=gen).to(device=device, dtype=torch.bfloat16)
    results = []
    for router, experts in ((base, before), (moved, after)):
        x = initial.clone().requires_grad_()
        probs, mask = router(x)
        if mask.dtype != torch.bool or not bool(mask.sum(-1).eq(10).all()):
            raise RuntimeError('router did not execute real dense top-10')
        local_weights = torch.stack(experts).float()
        all_weights = Gather.apply(local_weights).reshape(16, 128)
        loss = (probs @ all_weights * x[:, 0].float()).sum() / 100
        loss.backward(); torch.cuda.synchronize()
        grads = torch.stack([p.grad.detach().float() for p in experts])
        all_grads = [torch.empty_like(grads) for _ in range(2)]
        dist.all_gather(all_grads, grads)
        semantic_grads = torch.cat(all_grads)
        if router is moved:
            inv = torch.argsort(torch.tensor(perm, device=device))
            semantic_grads = semantic_grads.index_select(0, inv)
        results.append((loss.detach(), x.grad.detach().clone(),
                        local(router.router.weight.grad).detach().clone(), semantic_grads))
    for first, second in zip(results[0], results[1], strict=True):
        torch.testing.assert_close(first, second, rtol=.02, atol=.002)
    opts = [torch.optim.AdamW(group, lr=.001, weight_decay=0, foreach=False)
            for r, p in ((base, before), (moved, after)) for group in (list(r.parameters()), p)]
    for opt in opts: opt.step()
    torch.cuda.synchronize()
    torch.testing.assert_close(local(base.router.weight), local(moved.router.weight), rtol=.02, atol=.002)
    old = torch.stack([p.detach().float() for p in before]); new = torch.stack([p.detach().float() for p in after])
    old_all, new_all = [torch.empty_like(old) for _ in range(2)], [torch.empty_like(new) for _ in range(2)]
    dist.all_gather(old_all, old); dist.all_gather(new_all, new)
    new_semantic = torch.cat(new_all).index_select(0, torch.argsort(torch.tensor(perm, device=device)))
    torch.testing.assert_close(torch.cat(old_all), new_semantic, rtol=.02, atol=.002)
    result = {'rank':rank, 'pass':True, 'loss':float(results[0][0]), 'placement_loss':float(results[1][0]),
              'migration_seconds':migration_s, 'elapsed_seconds':time.monotonic()-t0,
              'allocated_before_migration':before_migration, 'peak_allocated_at_migration':peak_migration,
              'peak_allocated':torch.cuda.max_memory_allocated(device),
              'peak_reserved':torch.cuda.max_memory_reserved(device), 'audit':audit,
              'scope':'real Megatron TopKRouter + torch FSDP2 router, EP2 NCCL toy expert vectors and toy gradients',
              'limitations':'synthetic; no TE experts, Megatron FSDP v2, full model, checkpoint or MFU'}
    (Path(os.environ['FLASH_PLACEMENT_TEST_OUT']) / f'rank{rank}.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result), flush=True)
    dist.barrier(); dist.destroy_process_group()


if __name__ == '__main__':
    main()
