"""Full-row loss reporting, precomputed gradients and the data-parallel reduction."""

from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from qwen_sft.megatron import masked_head


def _dense_rows(x, w, labels):
    return F.cross_entropy(F.linear(x, w).float(), labels, reduction="none")


@pytest.mark.parametrize("device,dtype", [
    pytest.param("cpu", torch.float32, id="cpu-fp32"),
    pytest.param("cpu", torch.bfloat16, id="cpu-bf16"),
    pytest.param("cuda", torch.bfloat16, id="cuda-bf16"),
])
@pytest.mark.parametrize("upstream,all_masked", [(1.0, False), (-0.5, False), (1.0, True)])
def test_weighted_head_projects_all_rows_once(device, dtype, upstream, all_masked):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("BF16 GPU contract requires CUDA")
    generator = torch.Generator().manual_seed(537)
    # Dyadic values make the tiny BF16 reference GEMMs insensitive to the
    # summation order selected by cuBLAS for a full matrix versus the tail.
    x = (torch.randint(-8, 9, (77, 64), generator=generator) / 8).to(device=device, dtype=dtype).requires_grad_()
    w = (torch.randint(-8, 9, (256, 64), generator=generator) / 16).to(device=device, dtype=dtype).requires_grad_()
    labels = torch.tensor([0, 255, 96, 96, 2, -100, 31], device=device).repeat(11)
    mask = torch.tensor([0, -1, 0.25, 0.75, 2, -0.5, 0], device=device).repeat(11)
    if all_masked:
        mask.zero_()
    mask = torch.stack((mask, -mask), dim=1)[:, 0]
    assert not mask.is_contiguous()
    expected_rows = _dense_rows(x, w, labels)
    expected_sum = (expected_rows * mask).sum()
    incoming = torch.tensor(upstream, device=device)
    ref_dx, ref_dw = torch.autograd.grad(expected_sum, (x, w), grad_outputs=incoming)

    with patch.object(masked_head, "_project", wraps=masked_head._project) as project:
        rows, total = masked_head.masked_head_loss(x, w, labels, mask, 16)
        assert not rows.requires_grad and rows.shape == labels.shape and rows.dtype == torch.float32
        assert total.requires_grad and total.shape == () and total.dtype == torch.float32
        forward_inputs = [(call.args[0].shape[0], tuple(call.args[1].shape)) for call in project.call_args_list]
        assert forward_inputs == [(16, tuple(w.shape))] * 4 + [(13, tuple(w.shape))]
        actual_dx, actual_dw = torch.autograd.grad(total, (x, w), grad_outputs=incoming)
        assert project.call_count == len(forward_inputs)

    torch.testing.assert_close(rows, expected_rows, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(total, expected_sum, atol=3e-5, rtol=3e-5)
    assert rows[labels == -100].count_nonzero().item() == 0
    assert actual_dx[(labels == -100) | (mask == 0)].count_nonzero().item() == 0
    assert actual_dx.dtype == x.dtype and actual_dw.dtype == w.dtype
    tol = {"atol": 0.002, "rtol": 0.016} if dtype is torch.bfloat16 else {"atol": 3e-6, "rtol": 1e-5}
    torch.testing.assert_close(actual_dx, ref_dx, **tol)
    torch.testing.assert_close(actual_dw, ref_dw, **tol)
    if all_masked:
        assert total.item() == 0 and actual_dw.count_nonzero().item() == 0
        assert rows[labels != -100].min().item() > 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_weight_gradient_accumulates_chunks_in_fp32(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("BF16 GPU contract requires CUDA")
    # Rounding the running dW to BF16 would lose eight small updates between
    # the canceling +128 and -128 blocks, producing zero in the target row.
    x = torch.zeros(80, 16, device=device, dtype=torch.bfloat16)
    x[0, 0], x[8:72, 0], x[72, 0] = 128, 1 / 32, -128
    w = torch.zeros(64, 16, device=device, dtype=x.dtype, requires_grad=True)
    labels = torch.zeros(80, device=device, dtype=torch.long)
    mask = torch.ones(80, device=device)
    _, total = masked_head.masked_head_loss(x, w, labels, mask, 8)
    (dw,) = torch.autograd.grad(total, w)
    expected = torch.zeros_like(w)
    expected[:, 0] = 1 / 32
    expected[0, 0] = -1.96875
    torch.testing.assert_close(dw, expected, rtol=0, atol=0)


def _batch(step, rank, slot):
    g = torch.Generator().manual_seed(503 + 100 * step + 10 * rank + slot)
    n = 21 + 4 * rank + slot
    x = torch.randn(n, 16, generator=g, requires_grad=True)
    labels = torch.randint(0, 64, (n,), generator=g)
    mask = ((torch.arange(n) + slot) % (rank + 2) == 0).float()
    labels[0], mask[0] = -100, 0
    return x, labels, mask


def _compare_fsdp(rank, rendezvous):
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.fsdp import fully_shard

    class Head(torch.nn.Linear):
        def forward(self, x, labels, mask):
            return masked_head.masked_head_loss(x, self.weight, labels, mask, 8)

    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=60))
    try:
        mesh = DeviceMesh.from_group(dist.group.WORLD, "cpu")
        for resident in (False, True):
            torch.manual_seed(823)
            reference = torch.nn.Linear(16, 64, bias=False)
            candidate = Head(16, 64, bias=False)
            candidate.load_state_dict(reference.state_dict())
            fully_shard(candidate, mesh=mesh, reshard_after_forward=not resident)
            opt = torch.optim.SGD(candidate.parameters(), lr=0.1)
            ref_opt = torch.optim.SGD(reference.parameters(), lr=0.1)

            for step in range(2):
                ref_opt.zero_grad()
                opt.zero_grad()
                expected_count = 0
                local_count = torch.zeros((), dtype=torch.int64)
                for owner in range(2):
                    for slot in range(3):
                        x, labels, mask = _batch(step, owner, slot)
                        ref_rows = _dense_rows(x, reference.weight, labels)
                        ref_sum = (ref_rows * mask).sum()
                        ref_sum.backward()
                        expected_count += int(mask.sum())
                        if owner != rank:
                            continue
                        if resident:
                            candidate.set_requires_gradient_sync(slot == 2, recurse=False)
                            candidate.set_reshard_after_backward(slot == 2, recurse=False)
                        actual_x = x.detach().requires_grad_()
                        rows, total = candidate(actual_x, labels, mask)
                        total.backward()
                        local_count += mask.sum().long()
                        torch.testing.assert_close(rows, ref_rows, atol=3e-6, rtol=1e-5)
                        torch.testing.assert_close(actual_x.grad, x.grad, atol=3e-6, rtol=1e-5)
                dist.all_reduce(local_count)
                assert local_count.item() == expected_count
                # Production replaces the DP mean by the sum and divides by
                # supervised tokens over all ranks and all microbatches.
                candidate.weight.grad.to_local().mul_(dist.get_world_size() / local_count)
                reference.weight.grad.div_(expected_count)
                expected_shard = reference.weight.grad.chunk(2, dim=0)[rank]
                torch.testing.assert_close(candidate.weight.grad.to_local(), expected_shard, atol=3e-6, rtol=1e-5)
                opt.step()
                ref_opt.step()
                torch.testing.assert_close(candidate.weight.to_local(), reference.weight.chunk(2)[rank],
                                           atol=3e-6, rtol=1e-5)
    finally:
        dist.destroy_process_group()


def test_gloo_fsdp2_global_token_normalization_over_ga(tmp_path):
    if not torch.distributed.is_gloo_available():
        pytest.skip("CPU FSDP2 contract requires Gloo")
    torch.multiprocessing.spawn(_compare_fsdp, args=((tmp_path / "gloo").as_uri(),), nprocs=2)
