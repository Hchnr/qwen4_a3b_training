"""CPU-only opaque-compat sanity checks; not a substitute for TE CUDA parity."""
import argparse
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

import torch
from torch.utils.checkpoint import checkpoint
from transformer_engine.pytorch.dynamo.custom_op import OpaqueValueBundle, register_custom_op_with_autograd
from transformer_engine.pytorch.module import linear


@dataclass
class Forward:
    x: torch.Tensor
    scale: float


@dataclass
class Backward:
    grad_output: Optional[torch.Tensor] = None
    saved: Optional[torch.Tensor] = None
    scale: float = 0.0

    def setup_saved_tensors(self, ctx):
        self.saved, = ctx.saved_tensors


def _fwd(a):
    return a.x.mul(a.scale), (a.x.clone(),), {"scale": a.scale}


def _fwd_fake(a):
    return a.x, (a.x,), {"scale": a.scale}


def _setup(bwd, fwd, outputs, attrs, saved):
    bwd.scale = fwd.scale
    return saved


def _bwd(a):
    return (a.grad_output.mul(a.scale),)


def _bwd_fake(a):
    return (a.grad_output,)


def _op():
    op = register_custom_op_with_autograd(
        op_name="qwen35_cpu_opaque_bf16_gate", input_tensors_for_grad=["x"],
        fwd_arg_type=Forward, fwd_impl=_fwd, setup_context=_setup,
        bwd_arg_type=Backward, bwd_impl=_bwd, fwd_fake_impl=_fwd_fake, bwd_fake_impl=_bwd_fake,
    )
    if op is None:
        raise AssertionError("custom op registration failed")
    return op


def _reject_bad_metadata():
    class MutableEnum(Enum):
        VALUE = [1]

    # Upstream hash/equality collapse +0.0 and -0.0, so accept only +0.0.
    for value in ([1], {"inner": 1}, (1, [2]), torch.ones(1), float("nan"), float("inf"), -0.0, MutableEnum.VALUE, object()):
        try:
            OpaqueValueBundle({"unsafe": value})
        except TypeError:
            pass
        else:
            raise AssertionError(f"unsafe metadata was accepted: {type(value)}")
    x = OpaqueValueBundle({"value": (1, 2.5, True, None, torch.bfloat16, torch.Size([2, 3]))})
    y = OpaqueValueBundle({"value": (1, 2.5, True, None, torch.bfloat16, torch.Size([2, 3]))})
    assert x == y and hash(x) == hash(y)
    assert x != OpaqueValueBundle({"value": (1, 2.5, False, None, torch.bfloat16, torch.Size([2, 3]))})
    assert OpaqueValueBundle({"zero": 0.0}) == OpaqueValueBundle({"zero": 0.0})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--overlay", type=Path, required=True)
    p.add_argument("--backend", default="inductor")
    args = p.parse_args()
    import transformer_engine
    overlay = args.overlay.resolve(strict=True)
    assert Path(transformer_engine.__file__).resolve().is_relative_to(overlay)
    assert (overlay / "overlay-manifest.json").is_file()
    assert torch.__version__.startswith("2.12.0a0+0291f960b6")
    assert linear._linear_op is not None, "actual TE Linear custom-op registration is missing"
    assert not torch.cuda.is_available(), "this gate must not reserve a GPU"
    _reject_bad_metadata()
    from gpu_lane import validate_capture

    validate_capture("baseline", {"graphs": 0, "te_linear_nodes": 0})
    validate_capture("overlay", {"graphs": 1, "te_linear_nodes": 1})
    for invalid in ({"graphs": 0, "te_linear_nodes": 0}, {"graphs": 1, "te_linear_nodes": 0}):
        try:
            validate_capture("overlay", invalid)
        except AssertionError:
            pass
        else:
            raise AssertionError("overlay was allowed to run without a captured TE custom op")
    op = _op()

    def fn(x, scale):
        return op(Forward(x, scale))

    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    compiled = torch.compile(fn, fullgraph=True, dynamic=False, backend=args.backend)
    for dtype in (torch.float32, torch.bfloat16):
        for scale in (2.0, 3.0, -1.5, 2.0):
            actual = torch.arange(16, dtype=dtype).reshape(4, 4).requires_grad_()
            reference = actual.detach().clone().requires_grad_()
            y = compiled(actual, scale)
            expected = reference.mul(scale)
            y.float().square().sum().backward()
            expected.float().square().sum().backward()
            torch.testing.assert_close(y, expected, atol=0, rtol=0)
            torch.testing.assert_close(actual.grad, reference.grad, atol=0, rtol=0)
    # Two simultaneously live reentrant contexts, reverse-order backward.
    xs = [torch.arange(16, dtype=torch.bfloat16).reshape(4, 4).requires_grad_() for _ in range(2)]
    ys = [checkpoint(compiled, x, scale, use_reentrant=True) for x, scale in zip(xs, (2.0, 3.0))]
    for i in (1, 0):
        ys[i].float().sum().backward()
        torch.testing.assert_close(xs[i].grad, torch.full_like(xs[i], (2.0, 3.0)[i]), atol=0, rtol=0)
    counts = dict(torch._dynamo.utils.counters["stats"])
    if counts.get("unique_graphs", 0) < 2:
        raise AssertionError(f"expected metadata-specialized graphs: {counts}")
    print(json.dumps({"status": "PASS", "backend": args.backend, "fullgraph": True,
                      "dynamic": False, "graph_counts": counts, "actual_te_linear_registered": True,
                      "scope": "CPU toy custom op, not TE CUDA kernel or FSDP"}), flush=True)


if __name__ == "__main__":
    main()
