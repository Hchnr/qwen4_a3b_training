"""Reproduce the retired full-BDA CUDA Graph bias-gradient lifetime failure.

Run as a separate one-GPU process on the pinned software stack. It passes only
if the old implementation throws PyTorch's native overwritten-output error;
the fixed path must be checked in a fresh process with bda_exact.py.
"""

import json
from collections import Counter
from unittest.mock import patch

import torch
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from torch._inductor.cudagraph_trees import CUDAGraphTreeManager, get_container

from qwen_sft.megatron.compile import megatron_compiler_boundaries


def _old_pointwise_bda(x, bias, residual):
    if x.dtype != residual.dtype:
        x = x.to(residual.dtype)
        if bias is not None:
            bias = bias.to(residual.dtype)
    if bias is not None:
        x = x + bias
    return residual + x


def _current_tree_contains(tensor):
    """Check storage provenance without printing tensor contents or addresses."""
    manager = get_container(tensor.device.index).get_tree_manager()
    node = manager.current_node
    if node is None:
        return False
    ptr = tensor.untyped_storage().data_ptr()
    return any(ref.data_ptr() == ptr for ref in node.path_live_weakrefs() if ref() is not None)


def run():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (9, 0):
        raise RuntimeError("the legacy regression requires an exclusive H100 CUDA device")
    torch.cuda.set_device(0)
    compiled = torch.compile(
        _old_pointwise_bda, backend="inductor", fullgraph=True, dynamic=False,
        options={"triton.cudagraphs": True, "triton.cudagraph_unexpected_rerecord_limit": 2,
                 "emulate_precision_casts": True},
    )

    @torch.compiler.disable
    def old_bda(x, bias, residual):
        return compiled(x, bias, residual).clone()

    generator = torch.Generator(device="cuda").manual_seed(7721)
    native = get_bias_dropout_add(True, False)
    replays = Counter()
    phase = None
    execute = CUDAGraphTreeManager.execute_node

    def replay(manager, node, inputs):
        result = execute(manager, node, inputs)
        replays[phase] += 1
        return result

    with (megatron_compiler_boundaries(qwen4=False, torch_fsdp2=True, qwen35_bf16=True,
                                       vision_bda_cudagraphs=True),
          patch.object(CUDAGraphTreeManager, "execute_node", replay)):
        for with_bias in (False, True):
            initial = torch.randn((1152,), device="cuda", dtype=torch.bfloat16, generator=generator)
            ref_bias, test_bias = (torch.nn.Parameter(initial.detach().clone()) for _ in range(2))
            for step in range(3):
                ref_bias.grad = test_bias.grad = None
                for slot in range(4):
                    shape = (2920, 1, 1152)
                    data = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
                    residual_data = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
                    dy = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
                    ref_x, test_x = (data.detach().clone().requires_grad_() for _ in range(2))
                    ref_r, test_r = (residual_data.detach().clone().requires_grad_() for _ in range(2))
                    ref = native((ref_x, ref_bias if with_bias else None), ref_r, 0.0)
                    ref.backward(dy)
                    torch.compiler.cudagraph_mark_step_begin()
                    phase = (with_bias, step, slot)
                    saved = []
                    try:
                        with torch.autograd.graph.saved_tensors_hooks(lambda tensor: saved.append(tensor) or tensor,
                                                                       lambda tensor: tensor):
                            actual = old_bda(test_x, test_bias if with_bias else None, test_r)
                            actual.backward(dy)
                    except RuntimeError as error:
                        if not with_bias or step != 0 or slot == 0 or "has been overwritten" not in str(error):
                            raise
                        assert sum(replays.values()) > 0, "legacy graph never replayed"
                        print(json.dumps({"with_bias": with_bias, "update": step, "slot": slot,
                                          "native_overwrite_error": True,
                                          "prior_replays": sum(replays.values())}), flush=True)
                        print("PASS: legacy bias microbatch reproduces native graph overwrite", flush=True)
                        return
                    assert not saved, "legacy graph unexpectedly retained an autograd tensor"
                    assert torch.equal(actual, ref) and torch.equal(test_x.grad, ref_x.grad)
                    assert torch.equal(test_r.grad, ref_r.grad)
                    if with_bias:
                        assert torch.equal(test_bias.grad, ref_bias.grad)
                        in_tree = _current_tree_contains(test_bias.grad)
                        print(json.dumps({"with_bias": True, "update": step, "slot": slot,
                                          "bias_grad_in_current_tree": in_tree}), flush=True)
                if with_bias:
                    with torch.no_grad():
                        ref_bias.sub_(ref_bias.grad * 0.001)
                        test_bias.sub_(test_bias.grad * 0.001)
    raise AssertionError("legacy overwritten-output failure was not reproduced")


if __name__ == "__main__":
    run()
