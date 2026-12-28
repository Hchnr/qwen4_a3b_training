from functools import partial

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from qwen_sft.megatron.fc2_replay import _fc2_forward, _scoped_checkpoint


def test_bf16_down_projection_retains_native_forward_and_gradients_across_microbatches():
    torch.manual_seed(31)
    layer = torch.nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)
    inputs = [torch.randn(8, 1, 16, dtype=torch.bfloat16, requires_grad=True) for _ in range(2)]
    calls = []

    def project(x):
        calls.append(1)
        return F.linear(x, layer.weight), None

    def block(x):
        out, _ = _fc2_forward(layer, project, x.tanh())
        return out.square()

    baseline = [block(x) for x in inputs]
    sum(out.float().sum() for out in baseline).backward()
    ref_grads = [out.grad.clone() for out in (*inputs, layer.weight)]
    for x in (*inputs, layer.weight):
        x.grad = None
    calls.clear()

    test_checkpoint = partial(checkpoint, use_reentrant=True)
    results = [_scoped_checkpoint(test_checkpoint, block, x) for x in inputs]
    # Replay an older microbatch while the new one is outstanding.
    for result in results:
        result.float().sum().backward()
    assert len(calls) == len(inputs)
    for ref, out in zip(baseline, results, strict=True):
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
    for ref, out in zip(ref_grads, (*inputs, layer.weight), strict=True):
        torch.testing.assert_close(out.grad, ref, rtol=0, atol=0)
