"""Benchmark-only static expert placement, preserving real Top-k routing.

Each layer maps physical expert slots to logical checkpoint IDs. Apply after
Bridge initialization and before FSDP/optimizer construction. Checkpoint I/O is
rejected by the existing Qwen4 FSDP2 benchmark guard.
"""

import torch
import torch.distributed as dist


class _Reorder(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cols, inv):
        ctx.inv = inv
        return x.index_select(1, cols)

    @staticmethod
    def backward(ctx, grad):
        return grad.index_select(1, ctx.inv), None, None


def _route_hook(p, *, device="cuda"):
    cols = torch.tensor(p, device=device, dtype=torch.long)
    inv = cols.argsort()
    lut = torch.cat([inv, inv.new_tensor([-1])])

    def change(module, args, out):
        probs, ids = out
        assert ids.shape[1] == 8 and probs.shape[1] == 256
        return _Reorder.apply(probs, cols, inv), lut[ids.long()].to(ids.dtype)

    return change


@torch.no_grad()
def _arrange(experts, p, group):
    rank = dist.get_rank(group)
    assert (
        len(p) == 256
        and sorted(p) == list(range(256))
        and dist.get_world_size(group) == 8
    )
    dest = [p.index(32 * rank + j) for j in range(32)]
    src = p[rank * 32 : (rank + 1) * 32]
    send = sorted(range(32), key=lambda i: dest[i] // 32)
    recv = sorted(range(32), key=lambda i: src[i])
    ins = [sum(x // 32 == r for x in dest) for r in range(8)]
    outs = [sum(x // 32 == r for x in src) for r in range(8)]
    ids = torch.tensor([rank * 32 + i for i in send], device="cuda")
    got = torch.empty_like(ids)
    dist.all_to_all_single(got, ids, outs, ins, group=group)
    torch._assert_async(
        (got == torch.tensor([src[i] for i in recv], device="cuda")).all(),
        "wrong expert ids",
    )
    assert len(list(experts.parameters())) == 64
    for mod in (experts.linear_fc1, experts.linear_fc2):
        params = [getattr(mod, "weight" + str(i)) for i in range(32)]
        assert params[0].is_cuda and params[0].dtype == torch.bfloat16
        x = torch.stack([params[i] for i in send])
        y = torch.empty_like(x)
        dist.all_to_all_single(y, x, outs, ins, group=group)
        for j, i in enumerate(recv):
            params[i].copy_(y[j])
        # Check the inverse communication reconstructs every original row.
        check = torch.empty_like(x)
        dist.all_to_all_single(
            check, torch.stack([params[i] for i in recv]), ins, outs, group=group
        )
        torch._assert_async((x == check).all(), "expert permutation failed round trip")


@torch.no_grad()
def place_experts(layers, plan, ep_group):
    if len(layers) != len(plan) or dist.get_world_size(ep_group) != 8:
        raise ValueError("Expert placement requires one permutation per layer and EP8")
    for p in plan:
        if (
            len(p) != 256
            or any(type(x) is not int for x in p)
            or sorted(p) != list(range(256))
        ):
            raise ValueError("Invalid expert permutation")
    # The exchange creates NCCL resources which must not stay resident during
    # training. Reusing the long-lived EP group caused allocation retries.
    group = dist.new_group(
        dist.get_process_group_ranks(ep_group),
        backend="nccl",
        use_local_synchronization=True,
    )
    try:
        for layer, p in zip(layers, plan, strict=True):
            _arrange(layer.mlp.experts, p, group)
            layer.mlp.router.register_forward_hook(_route_hook(p))
        torch.cuda.synchronize()
    finally:
        dist.destroy_process_group(group)
    torch.cuda.empty_cache()
    print(
        f"Expert placement active: {len(layers)} layers, temporary group released",
        flush=True,
    )
