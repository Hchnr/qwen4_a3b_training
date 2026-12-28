"""Exact BF16 native-vs-BDA-graph, GA4 and three updates on one idle H100."""

import json
from collections import Counter
from unittest.mock import patch

import torch
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from torch._inductor.cudagraph_trees import CUDAGraphTreeManager

from qwen_sft.megatron.compile import megatron_compiler_boundaries
from qwen_sft.megatron.vision_bda_graph import VisionBDACapture


def run():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (9, 0):
        raise RuntimeError("the exact gate requires an exclusive H100 CUDA device")
    torch.cuda.set_device(0)
    generator = torch.Generator(device="cuda").manual_seed(7721)
    native = get_bias_dropout_add(True, False)
    candidate = VisionBDACapture()(True, False)
    counts = Counter()
    phase = None
    original = CUDAGraphTreeManager.execute_node

    def replay(manager, node, inputs):
        result = original(manager, node, inputs)
        counts[phase] += 1
        return result

    with (megatron_compiler_boundaries(qwen4=False, torch_fsdp2=True, qwen35_bf16=True,
                                       vision_bda_cudagraphs=True),
          patch.object(CUDAGraphTreeManager, "execute_node", replay)):
        for with_bias, residual_dtype in ((False, torch.bfloat16), (True, torch.bfloat16), (True, torch.float32)):
            initial_bias = torch.randn((1152,), device="cuda", dtype=torch.bfloat16, generator=generator)
            ref_bias, test_bias = (torch.nn.Parameter(initial_bias.detach().clone()) for _ in range(2))
            for step in range(3):
                ref_bias.grad = test_bias.grad = None
                for slot in range(4):
                    data = torch.randn((2920, 1, 1152), device="cuda", dtype=torch.bfloat16, generator=generator)
                    residual_data = torch.randn(data.shape, device="cuda", dtype=residual_dtype, generator=generator)
                    dy = torch.randn(data.shape, device="cuda", dtype=residual_dtype, generator=generator)
                    ref_x, test_x = (data.detach().clone().requires_grad_() for _ in range(2))
                    ref_r, test_r = (residual_data.detach().clone().requires_grad_() for _ in range(2))
                    ref = native((ref_x, ref_bias if with_bias else None), ref_r, 0.0)
                    ref.backward(dy)
                    torch.compiler.cudagraph_mark_step_begin()
                    phase = (with_bias, str(residual_dtype), step, slot)
                    saved = []
                    with torch.autograd.graph.saved_tensors_hooks(lambda tensor: saved.append(tensor) or tensor,
                                                                   lambda tensor: tensor):
                        actual = candidate((test_x, test_bias if with_bias else None), test_r, 0.0)
                        actual.backward(dy)
                    assert not saved, "BDA graph retained an autograd tensor"
                    for name, left, right in (("output", actual, ref), ("dx", test_x.grad, ref_x.grad),
                                              ("dresidual", test_r.grad, ref_r.grad)):
                        if not torch.equal(left, right):
                            raise AssertionError(f"{phase} {name}: max abs {(left.float() - right.float()).abs().amax().item()}")
                    if with_bias and not torch.equal(test_bias.grad, ref_bias.grad):
                        raise AssertionError(f"{phase} accumulated bias gradient differs")
                    print(json.dumps({"case": [with_bias, str(residual_dtype)], "update": step,
                                      "slot": slot, "replays": counts[phase]}), flush=True)
                if with_bias:
                    with torch.no_grad():
                        ref_bias.sub_(ref_bias.grad * 0.001)
                        test_bias.sub_(test_bias.grad * 0.001)
                    assert torch.equal(ref_bias, test_bias), "bias update differs"
            assert all(counts[with_bias, str(residual_dtype), 2, slot] for slot in range(4)), "missing graph replay"

        # Explicitly cover legal read-only input aliases. The returned graph
        # output remains required to have fresh storage and preserve gradients.
        for alias in ("residual", "bias"):
            data = torch.randn((2920, 1, 1152), device="cuda", dtype=torch.bfloat16, generator=generator)
            residual_data = torch.randn(data.shape, device="cuda", dtype=data.dtype, generator=generator)
            dy = torch.randn(data.shape, device="cuda", dtype=data.dtype, generator=generator)
            ref_x, test_x = (data.detach().clone().requires_grad_() for _ in range(2))
            ref_r, test_r = ((ref_x, test_x) if alias == "residual" else
                             tuple(residual_data.detach().clone().requires_grad_() for _ in range(2)))
            ref_bias, test_bias = ((None, None) if alias == "residual" else (ref_x[0, 0], test_x[0, 0]))
            ref = native((ref_x, ref_bias), ref_r, 0.0)
            ref.backward(dy)
            torch.compiler.cudagraph_mark_step_begin()
            actual = candidate((test_x, test_bias), test_r, 0.0)
            actual.backward(dy)
            if not torch.equal(actual, ref) or not torch.equal(test_x.grad, ref_x.grad):
                raise AssertionError(f"native and graph differ for {alias} alias")
            if alias == "bias" and not torch.equal(test_r.grad, ref_r.grad):
                raise AssertionError("native and graph residual gradients differ for bias alias")
            print(json.dumps({"alias": alias, "exact": True}), flush=True)
    print("PASS: exact native unfused zero-dropout BDA outputs, gradients, updates and CUDA graph replay", flush=True)


if __name__ == "__main__":
    run()
