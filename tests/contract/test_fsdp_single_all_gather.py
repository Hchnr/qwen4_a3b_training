"""Bitwise BF16 comparison of native FSDP2 and a single-weight receive buffer."""

import os
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import distributed as dist, nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.utils.checkpoint import checkpoint

from qwen_sft.megatron.fsdp_single_all_gather import single_parameter_all_gather


class _Model(nn.Module):
    def __init__(self, vocab, width):
        super().__init__()
        self.embedding = nn.Embedding(vocab, width)
        self.mixer = nn.Linear(width, width)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, ids):
        x = self.embedding(ids)
        x = checkpoint(self.mixer, x, use_reentrant=True)
        return self.head(x.tanh())


def _run_rank(rank, root=None):
    if root is None:
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        assert int(os.environ["WORLD_SIZE"]) == 2 and torch.cuda.get_device_capability() == (9, 0)
        dist.init_process_group("nccl")
        vocab, width = 65_536, 64
    else:
        device = torch.device("cpu")
        dist.init_process_group("gloo", init_method=(Path(root) / "pg").as_uri(), rank=rank, world_size=2)
        vocab, width = 64, 16
    try:
        reference = []
        reference_counts = None
        for direct in (False, True):
            torch.manual_seed(10)
            mesh = init_device_mesh(device.type, (2,))
            model = _Model(vocab, width).to(device=device, dtype=torch.bfloat16)
            for module in model.children():
                fully_shard(module, mesh=mesh, reshard_after_forward=True)
            fully_shard(model, mesh=mesh, reshard_after_forward=True)
            selected = (model.embedding, model.head)
            counts = Counter()
            native_split = torch.ops.fsdp.split_with_sizes_copy
            native_gather = dist.all_gather_into_tensor

            def split(*args, **kwargs):
                counts["split"] += 1
                return native_split(*args, **kwargs)

            def gather(*args, **kwargs):
                counts["gather"] += 1
                return native_gather(*args, **kwargs)

            def compare(*tensors):
                if not direct:
                    reference.append(tuple(t.detach().clone() for t in tensors))
                else:
                    for actual, expected in zip(tensors, reference.pop(0), strict=True):
                        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

            mode = single_parameter_all_gather(selected) if direct else nullcontext()
            with mode, patch.object(torch.ops.fsdp, "split_with_sizes_copy", split), patch.object(
                dist, "all_gather_into_tensor", gather,
            ):
                for step in range(3):
                    model.zero_grad(set_to_none=True)
                    for microbatch in range(4):
                        ids = (torch.arange(16, device=device).view(4, 4) + 3 * step + 7 * microbatch + 31 * rank) % vocab
                        logits = model(ids)
                        if device.type == "cuda":
                            # Reuse candidates on the allocating stream while
                            # GEMM consumes the old weight on the default stream.
                            streams = model.head._get_fsdp_state()._comm_ctx
                            with torch.cuda.stream(streams.all_gather_copy_in_stream):
                                scratch = torch.empty((vocab, width), dtype=torch.bfloat16, device=device)
                                scratch.fill_(float("nan"))
                                del scratch
                        logits.float().square().mean().backward()
                        compare(logits, *(p.grad.to_local() for p in model.parameters()))
                    with torch.no_grad():
                        for param in model.parameters():
                            param.add_(param.grad, alpha=-0.125)
                    compare(*(p.to_local() for p in model.parameters()))
            if not direct:
                reference_counts = counts
            else:
                assert reference_counts["gather"] == counts["gather"] > 0
                assert counts["split"] > 0  # The nonselected mixer keeps the native path.
                assert reference_counts["split"] - counts["split"] == 3 * 4 * 4
                assert not reference
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.__version__.startswith("2.12.0a0+0291f960b6"), reason="requires pinned FSDP2")
def test_native_fsdp_single_parameter_receive_preserves_bf16(tmp_path):
    torch.multiprocessing.start_processes(_run_rank, args=(str(tmp_path),), nprocs=2, start_method="fork")

@pytest.mark.skipif(os.environ.get("QWEN35_SINGLE_AG_CUDA_GATE") != "1", reason="explicit two-rank CUDA gate")
def test_cuda_native_fsdp_single_parameter_receive_preserves_bf16():
    assert torch.__version__.startswith("2.12.0a0+0291f960b6")
    _run_rank(int(os.environ["RANK"]))
