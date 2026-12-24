from io import BytesIO

import pytest

torch = pytest.importorskip("torch")

from qwen_sft.megatron.host_engram import accumulate_host_row_grads, project_host_rows


def test_host_rows_preserve_dense_bf16_gradients_and_adamw_updates():
    initial = torch.linspace(-2.0, 2.0, 32 * 7, dtype=torch.float32).reshape(32, 7)
    master = torch.nn.Parameter(initial.clone())
    reference = torch.nn.Parameter(initial.clone())
    options = dict(lr=0.01, weight_decay=0.2, betas=(0.9, 0.95), fused=True)
    optimizer = torch.optim.AdamW([master], **options)
    reference_optimizer = torch.optim.AdamW([reference], **options)
    random = torch.Generator().manual_seed(58)
    steps = [
        [torch.tensor([[16, 3, 16], [2, 3, 2]]).t(), torch.tensor([2, 19, 19, 3])],
        [torch.empty((2, 0), dtype=torch.int64)],
        [torch.tensor([[3, 3, 16, 16], [19, 10, 10, 16]]), torch.tensor([19, 10, 3])],
    ]
    for step, microbatches in enumerate(steps):
        master.grad = torch.zeros_like(master)
        reference.grad = torch.zeros_like(reference)
        before_step = master.detach().clone()
        for ids in microbatches:
            owner_ids, inverse, values = project_host_rows(master, ids)
            dense = reference.detach().bfloat16().requires_grad_()
            expected = torch.nn.functional.embedding(ids, dense)
            packed = torch.nn.functional.embedding(inverse, values.requires_grad_())
            assert torch.equal(packed, expected)
            assert torch.equal(owner_ids[inverse], ids)
            gradient = torch.randn(packed.shape, generator=random).bfloat16()
            packed.backward(gradient)
            expected.backward(gradient)
            accumulate_host_row_grads(master.grad, owner_ids, values.grad)
            reference.grad.add_(dense.grad.float())

        assert torch.equal(master.grad, reference.grad)
        for parameter in (master, reference):
            # Another parameter group contributes to the trainer's global norm.
            parameter.grad.mul_(0.125)
            norm = (parameter.grad.square().sum() + 4.0).sqrt()
            parameter.grad.mul_((1.0 / norm).clamp_max(1.0))
        optimizer.step()
        reference_optimizer.step()
        assert torch.equal(master, reference)
        for field in ("step", "exp_avg", "exp_avg_sq"):
            assert torch.equal(optimizer.state[master][field], reference_optimizer.state[reference][field])
        # Owner row 31 is never looked up and still receives decoupled weight decay.
        assert not torch.equal(master[31], before_step[31])
        if step == 1:
            # During an empty lookup, row 2 still receives its previous momentum update.
            assert optimizer.state[master]["exp_avg"][2].abs().sum() > 0
            assert not torch.equal(master[2], before_step[2] * (1 - options["lr"] * options["weight_decay"]))
            # A resumed owner needs the original FP32 master as well as its BF16 exported weights.
            checkpoint = BytesIO()
            torch.save({
                "model_weight": master.detach().bfloat16(),
                "master_param": master.detach(),
                "adamw": optimizer.state_dict(),
            }, checkpoint)
            checkpoint.seek(0)
            state = torch.load(checkpoint, weights_only=True)
            assert torch.equal(state["model_weight"], state["master_param"].bfloat16())
            master = torch.nn.Parameter(state["master_param"])
            optimizer = torch.optim.AdamW([master], **options)
            optimizer.load_state_dict(state["adamw"])
