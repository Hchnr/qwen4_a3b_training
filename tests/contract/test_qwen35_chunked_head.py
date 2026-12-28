"""Full-vocabulary row losses and their gradients, including the FSDP2 boundary."""

from datetime import timedelta

import pytest
import torch
from torch.nn import functional as F

from qwen_sft.megatron.chunked_head import chunked_head_loss


def _reference(hidden, weight, labels):
    return F.cross_entropy(F.linear(hidden, weight).float(), labels, reduction="none")


@pytest.mark.parametrize("device,dtype", [
    pytest.param("cpu", torch.float32, id="cpu-fp32"),
    pytest.param("cpu", torch.bfloat16, id="cpu-bf16"),
    pytest.param("cuda", torch.bfloat16, id="cuda-bf16"),
])
@pytest.mark.parametrize("chunk_rows", [16, 128])
def test_every_loss_and_arbitrary_row_gradients(device, dtype, chunk_rows):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("BF16 GPU contract requires CUDA")
    generator = torch.Generator().manual_seed(734)
    x = (torch.randn(77, 64, generator=generator) / 3).to(device=device, dtype=dtype)
    weight = (torch.randn(192, 64, generator=generator) / 4).to(device=device, dtype=dtype)
    labels = torch.tensor([0, 191, 96, 96, 2, 117, 31], device=device).repeat(11)
    labels[5] = -100
    row_weights = torch.tensor([0, -1, 0.25, 0.75, 2, -0.5, 0], device=device).repeat(11)
    row_weights = torch.stack((row_weights, -row_weights), dim=1)[:, 0]
    assert not row_weights.is_contiguous()

    x.requires_grad_()
    weight.requires_grad_()
    expected = _reference(x, weight, labels)
    ref_dx, ref_dw = torch.autograd.grad(expected, (x, weight), grad_outputs=row_weights)
    saved = []

    def track(tensor):
        saved.append((tensor.data_ptr(), tensor.numel(), tensor.element_size()))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(track, lambda tensor: tensor):
        actual = chunked_head_loss(x, weight, labels, chunk_rows)
    assert actual.shape == labels.shape and actual.dtype == torch.float32
    # A hidden/weight reference and row statistics may survive forward. Saving
    # every tile's logits or softmax for backward would defeat the memory bound.
    input_pointers = {t.data_ptr() for t in (x, weight, labels)}
    assert sum(n * size for ptr, n, size in saved if ptr not in input_pointers) < x.shape[0] * weight.shape[0]
    dx, dw = torch.autograd.grad(actual, (x, weight), grad_outputs=row_weights)
    assert dx.dtype == x.dtype and dw.dtype == weight.dtype
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
    tolerances = {"atol": 0.002, "rtol": 0.016} if dtype is torch.bfloat16 else {"atol": 2e-6, "rtol": 1e-5}
    torch.testing.assert_close(dx, ref_dx, **tolerances)
    torch.testing.assert_close(dw, ref_dw, **tolerances)
    assert actual[5].item() == 0
    assert dx[(row_weights == 0) | (labels == -100)].count_nonzero().item() == 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_weight_gradient_rounds_only_after_accumulating_all_rows(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("BF16 GPU contract requires CUDA")
    # At zero logits, the softmax and every per-token gradient are exactly
    # representable. BF16 accumulation loses each small update between +128
    # and -128. An FP32 sum followed by a single cast produces -1.96875.
    x = torch.zeros(80, 16, device=device, dtype=torch.bfloat16)
    x[0, 0] = 128
    x[8:72, 0] = 1 / 32
    x[72, 0] = -128
    weight = torch.zeros(64, 16, device=device, dtype=x.dtype, requires_grad=True)
    labels = torch.zeros(80, device=device, dtype=torch.long)
    row_gradient = torch.full((64,), 1 / 64, dtype=torch.float32, device=device)
    row_gradient[0] -= 1
    expected = (row_gradient[:, None] * x.float().sum(0)[None, :]).to(x.dtype)
    progressive = torch.zeros_like(weight)
    for chunk in x.split(8):
        progressive.add_((row_gradient[:, None] * chunk.float().sum(0)[None, :]).to(x.dtype))
    assert progressive[0, 0].item() == 0 and expected[0, 0].item() == -1.96875
    loss = chunked_head_loss(x, weight, labels, 8)
    (actual,) = torch.autograd.grad(loss.sum(), weight)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def _compare_fsdp_shards(rank, rendezvous):
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.fsdp import fully_shard

    class Head(torch.nn.Linear):
        def forward(self, hidden, labels, *, chunked):
            if chunked:
                return chunked_head_loss(hidden, self.weight, labels, 8)
            return _reference(hidden, self.weight, labels)

    def run(mesh, chunked):
        torch.manual_seed(43)
        head = Head(16, 64, bias=False)
        fully_shard(head, mesh=mesh, reshard_after_forward=True)
        optimizer = torch.optim.SGD(head.parameters(), lr=0.1)
        observed = []
        g = torch.Generator().manual_seed(102 + rank)
        for _ in range(2):
            optimizer.zero_grad()
            for _ in range(2):
                x = torch.randn(23, 16, generator=g, requires_grad=True)
                labels = torch.randint(0, 64, (23,), generator=g)
                per_row = torch.randn(23, generator=g)
                out = head(x, labels, chunked=chunked)
                out.backward(per_row)
                observed.extend((out.detach().clone(), x.grad.clone()))
            observed.append(head.weight.grad.to_local().clone())
            optimizer.step()
            observed.append(head.weight.to_local().detach().clone())
        return observed

    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=60))
    try:
        mesh = DeviceMesh.from_group(dist.group.WORLD, "cpu")
        baseline = run(mesh, False)
        candidate = run(mesh, True)
        for got, ref in zip(candidate, baseline, strict=True):
            torch.testing.assert_close(got, ref, atol=5e-6, rtol=1e-5)
    finally:
        dist.destroy_process_group()


def test_gloo_fsdp2_sharded_head_updates(tmp_path):
    if not torch.distributed.is_gloo_available():
        pytest.skip("CPU FSDP2 contract requires Gloo")
    torch.multiprocessing.spawn(_compare_fsdp_shards, args=((tmp_path / "gloo").as_uri(),), nprocs=2)


def test_cp2_partition_preserves_row_losses_and_cross_lane_weight_gradient():
    # Two packed documents. Mirror four chunks per document between CP lanes.
    indices = torch.arange(64).view(2, 4, 8)
    lanes = [indices[:, [rank, 3 - rank]].reshape(-1) for rank in (0, 1)]
    gen = torch.Generator().manual_seed(2689)
    hidden = torch.randn(64, 16, generator=gen).to(torch.bfloat16).requires_grad_()
    weight = torch.randn(96, 16, generator=gen).to(torch.bfloat16).requires_grad_()
    labels = torch.arange(64).mul(17).remainder(96)
    mask = torch.zeros(64)
    mask[3:23:2] = 1
    mask[38:53:3] = 1
    labels[mask == 0] = 0
    native = _reference(hidden, weight, labels)
    dx, dw = torch.autograd.grad((native * mask).sum() / mask.sum(), (hidden, weight))
    aggregate = torch.zeros_like(dw, dtype=torch.float32)
    for lane in lanes:
        local = hidden.detach()[lane].requires_grad_()
        rows = chunked_head_loss(local, weight, labels[lane], chunk_rows=8)
        torch.testing.assert_close(rows, native[lane], rtol=3e-5, atol=3e-5)
        dh, dweight = torch.autograd.grad((rows * mask[lane]).sum() / mask.sum(), (local, weight))
        torch.testing.assert_close(dh, dx[lane], rtol=.016, atol=.002)
        assert not dh[mask[lane] == 0].any()
        aggregate.add_(dweight.float())
    torch.testing.assert_close(aggregate, dw.float(), rtol=.016, atol=.002)
