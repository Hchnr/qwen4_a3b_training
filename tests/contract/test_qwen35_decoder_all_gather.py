"""Check decoder-only NCCL routing and GA4 optimizer parity."""

from collections import Counter
from datetime import timedelta
import hashlib
import json
import os
from unittest.mock import patch

import pytest
import torch
from torch import distributed as dist, nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.utils.checkpoint import checkpoint

from qwen_sft.megatron.decoder_all_gather import _DecoderAllGather, install_decoder_all_gather


@pytest.mark.parametrize("async_op", [False, True])
def test_decoder_all_gather_passes_native_buffers_and_async_work(async_op):
    shard_group, decoder_group = object(), object()
    comm = _DecoderAllGather(shard_group, decoder_group)
    output = comm.allocate((8,), dtype=torch.bfloat16, device=torch.device("cpu"))
    local = output.narrow(0, 0, 1)
    with patch.object(dist, "all_gather_into_tensor") as gather:
        assert comm(output, local, shard_group, async_op) is gather.return_value
        gather.assert_called_once_with(output, local, group=decoder_group, async_op=async_op)
        with pytest.raises(RuntimeError, match="Unexpected decoder AllGather shard group"):
            comm(output, local, decoder_group, async_op)


class _Model(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.decoder = nn.ModuleList([nn.Linear(width, width), nn.Linear(width, width)])
        self.head = nn.Linear(width, width, bias=False)

    def forward(self, hidden):
        hidden = checkpoint(self.decoder[0], hidden, use_reentrant=True).tanh() + hidden
        hidden = self.decoder[1](hidden).tanh() + hidden
        return self.head(hidden)


def _add_digest(digest, tensors):
    for value in tensors:
        local = value.to_local() if hasattr(value, "to_local") else value
        digest.update(local.detach().contiguous().cpu().view(torch.uint8).numpy())


def _run_lane(device, mesh, max_ctas):
    group = mesh.get_group()
    torch.manual_seed(3203)
    model = _Model(2048).to(device)
    precision = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for unit in (*model.decoder, model.head, model):
        fully_shard(unit, mesh=mesh, mp_policy=precision, reshard_after_forward=True)
    if max_ctas is not None:
        install_decoder_all_gather(model.decoder, group, max_ctas)
        decoder_group = model.decoder[0]._get_fsdp_state()._fsdp_param_groups[0]._all_gather_comm.all_gather_group
    else:
        decoder_group = None
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    gather_calls = Counter()
    scatter_calls = Counter()
    native_gather = dist.all_gather_into_tensor
    native_scatter = dist.reduce_scatter_tensor

    def gather(output_tensor, input_tensor, group=None, async_op=False):
        gather_calls[("decoder" if group is decoder_group else "original", async_op)] += 1
        return native_gather(output_tensor, input_tensor, group=group, async_op=async_op)

    def scatter(output, input, op=dist.ReduceOp.SUM, group=None, async_op=False):
        assert group is mesh.get_group()
        scatter_calls["original"] += 1
        return native_scatter(output, input, op=op, group=group, async_op=async_op)

    rng = torch.Generator(device=device).manual_seed(93702 + dist.get_rank())
    digest = hashlib.sha256()
    with patch.object(dist, "all_gather_into_tensor", gather), patch.object(dist, "reduce_scatter_tensor", scatter):
        # Exercise the public asynchronous unshard path as well as native prefetch.
        model.decoder[0].unshard(async_op=True).wait()
        model.decoder[0].reshard()
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            for _ in range(4):
                hidden = torch.randn((32, 2048), generator=rng, device=device, dtype=torch.bfloat16)
                hidden.requires_grad_(True)
                logits = model(hidden)
                loss = logits.float().square().mean()
                (loss / 4).backward()
                _add_digest(digest, (logits, loss.unsqueeze(0), hidden.grad, *(p.grad for p in model.parameters())))
            optimizer.step()
            _add_digest(digest, model.parameters())
            for state in optimizer.state.values():
                _add_digest(digest, (state["exp_avg"], state["exp_avg_sq"]))
    torch.cuda.synchronize(device)
    return digest.hexdigest(), gather_calls, scatter_calls


def _run_cuda_gate():
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(seconds=90), device_id=device)
    try:
        mesh = init_device_mesh("cuda", (8,))
        reference, native_gather, native_scatter = _run_lane(device, mesh, None)
        for max_ctas in (0, 16):
            digest, gather, scatter = _run_lane(device, mesh, max_ctas)
            assert digest == reference
            assert gather.total() == native_gather.total() and scatter == native_scatter
            assert gather["decoder", True] == native_gather["original", True] == 1
            assert gather["decoder", False] > 0 and gather["original", False] > 0
            print(json.dumps({"rank": dist.get_rank(), "max_ctas": max_ctas, "digest": digest,
                              "gather": {str(k): n for k, n in gather.items()}, "scatter": scatter}), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    _run_cuda_gate()
