"""Single lane of an opt-in two-rank BF16 TE Linear/FSDP2 parity test.

Run baseline and overlay in separate Python processes: TE extension modules
cannot safely be unloaded and re-imported from different package paths.
This is a reduced SwiGLU subgraph, not the 9B model or an MFU benchmark.
"""
import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.utils.checkpoint import checkpoint


def local(tensor):
    if hasattr(tensor, "to_local"):
        tensor = tensor.to_local()
    return tensor.detach().cpu().clone()


def finite(tensor):
    if not torch.isfinite(tensor).all():
        raise AssertionError("non-finite tensor in GPU parity gate")
    return local(tensor)


def validate_capture(lane, counts):
    # The unmodified TE has no custom op and may run entirely eagerly even
    # though Module.compile was requested. That is the intended control.
    if lane not in ("baseline", "overlay"):
        raise ValueError("unknown GPU lane")
    if lane == "overlay" and (counts["graphs"] == 0 or counts["te_linear_nodes"] == 0):
        raise AssertionError("overlay did not capture an actual TE Linear custom-op node")


def fullgraph_probe(linear_class):
    """Measure actual TE Linear fullgraph/static capability, without FSDP."""
    op_nodes = []

    def backend(gm, examples):
        op_nodes.extend(
            str(node.target) for node in gm.graph.nodes
            if node.op == "call_function" and "transformer_engine_compile" in str(node.target)
        )
        return torch._inductor.compile(gm, examples)

    torch.manual_seed(20261228)
    torch.cuda.manual_seed(20261228)
    module = linear_class(64, 64, bias=False, params_dtype=torch.bfloat16, device="cuda")
    source = torch.randn((32, 64), generator=torch.Generator(device="cpu").manual_seed(1029)).to("cuda", torch.bfloat16)
    x = source.clone().requires_grad_()
    reference = module(x)
    reference.float().square().mean().backward()
    expected_y, expected_x, expected_w = reference.detach().clone(), x.grad.clone(), module.weight.grad.clone()
    module.zero_grad(set_to_none=True)
    x = source.clone().requires_grad_()
    compiled = torch.compile(module, backend=backend, dynamic=False, fullgraph=True)
    try:
        actual = compiled(x)
        actual.float().square().mean().backward()
    except torch._dynamo.exc.Unsupported as e:
        return {"status": "GRAPH_BREAK", "reason": str(e)[:600], "te_nodes": op_nodes}
    torch.testing.assert_close(actual, expected_y, rtol=0.015, atol=1e-5)
    torch.testing.assert_close(x.grad, expected_x, rtol=0.015, atol=1e-5)
    torch.testing.assert_close(module.weight.grad, expected_w, rtol=0.015, atol=1e-5)
    return {"status": "PASS", "te_nodes": op_nodes}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lane", choices=("baseline", "overlay"), required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate", type=int, default=512)
    parser.add_argument("--rows", type=int, default=96)
    args = parser.parse_args()
    import transformer_engine
    from transformer_engine.pytorch import Linear
    from transformer_engine.pytorch.module import linear
    from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

    package_root = args.package_root.resolve(strict=True)
    if not Path(transformer_engine.__file__).resolve().is_relative_to(package_root):
        raise RuntimeError("TE package path is not the requested baseline or overlay")
    if not torch.__version__.startswith("2.12.0a0+0291f960b6"):
        raise RuntimeError("requires the pinned PyTorch build")
    if FP8GlobalStateManager.is_fp8_enabled():
        raise RuntimeError("FP8 must be disabled")
    enabled = linear._linear_op is not None
    if enabled != (args.lane == "overlay"):
        raise RuntimeError(f"unexpected TE Linear custom-op registration: {enabled}")
    rank = int(os.environ["RANK"])
    if int(os.environ["WORLD_SIZE"]) != 2:
        raise RuntimeError("gate requires exactly two ranks")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("gate requires H100-class CUDA capability 9.0")
    dist.init_process_group("nccl")
    try:
        fullgraph = fullgraph_probe(Linear)
        # Keep the fullgraph experiment independent of the FSDP graph count.
        torch._dynamo.reset()
        # Keep graph recording local to each lane and actually inspect operator
        # nodes; successful import or the absence of a warning is insufficient.
        counts = {"graphs": 0, "te_linear_nodes": 0, "node_names": [], "fullgraph_probe": fullgraph}

        def backend(gm, example_inputs):
            counts["graphs"] += 1
            names = [str(node.target) for node in gm.graph.nodes if node.op == "call_function"]
            found = [name for name in names if "transformer_engine_compile" in name and "linear" in name]
            counts["te_linear_nodes"] += len(found)
            counts["node_names"].extend(found)
            return torch._inductor.compile(gm, example_inputs)

        class MiniFFN(nn.Module):
            def __init__(self):
                super().__init__()
                self.up = Linear(args.hidden, 2 * args.intermediate, bias=False,
                                 params_dtype=torch.bfloat16, device="cuda")
                self.down = Linear(args.intermediate, args.hidden, bias=False,
                                   params_dtype=torch.bfloat16, device="cuda")

            def forward(self, x):
                projected = checkpoint(self.up, x, use_reentrant=True)
                gate, value = projected.chunk(2, dim=-1)
                return self.down(torch.nn.functional.silu(gate) * value)

        torch.manual_seed(20261229)
        torch.cuda.manual_seed(20261229)
        model = MiniFFN().train()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.normal_(0, 0.02)
        # Compile each real TE module before native FSDP2 wraps it, mirroring
        # the production ordering. The outer checkpoint/FSDP remains eager.
        model.up.compile(backend=backend, fullgraph=False, dynamic=False)
        model.down.compile(backend=backend, fullgraph=False, dynamic=False)
        mesh = init_device_mesh("cuda", (2,))
        fully_shard(model.up, mesh=mesh, reshard_after_forward=True)
        fully_shard(model.down, mesh=mesh, reshard_after_forward=True)
        fully_shard(model, mesh=mesh, reshard_after_forward=True)

        params = dict(model.named_parameters())
        results = {"initial": {name: finite(p.to_local()) for name, p in params.items()}}
        # FP32 master and Adam moments remain on GPU. FSDP local BF16 gradients
        # are promoted to FP32 for the update; this is not a production
        # optimizer or full-Qwen correctness test.
        masters = {name: p.to_local().detach().float().clone().requires_grad_() for name, p in params.items()}
        optim = torch.optim.AdamW(list(masters.values()), lr=1e-5, weight_decay=0.1, foreach=False)
        for step in range(3):
            optim.zero_grad(set_to_none=True)
            model.zero_grad(set_to_none=True)
            for mb in range(4):
                model.set_requires_gradient_sync(mb == 3)
                generator = torch.Generator(device="cpu").manual_seed(19000 + 101 * rank + 11 * step + mb)
                x = torch.randn((args.rows, args.hidden), generator=generator).to(
                    device="cuda", dtype=torch.bfloat16).requires_grad_()
                out = model(x)
                loss = out.float().square().mean() / 4
                loss.backward()
                results[f"step{step}/micro{mb}/output"] = finite(out)
                results[f"step{step}/micro{mb}/input_grad"] = finite(x.grad)
            for name, parameter in params.items():
                if parameter.grad is None:
                    raise AssertionError(f"missing gradient {name}")
                grad = parameter.grad.to_local().detach()
                results[f"step{step}/grad/{name}"] = finite(grad)
                masters[name].grad = grad.float().clone()
            optim.step()
            with torch.no_grad():
                for name, parameter in params.items():
                    parameter.to_local().copy_(masters[name].to(torch.bfloat16))
                    results[f"step{step}/master/{name}"] = finite(masters[name])
                    results[f"step{step}/weight/{name}"] = finite(parameter.to_local())
                    state = optim.state[masters[name]]
                    results[f"step{step}/exp_avg/{name}"] = finite(state["exp_avg"])
                    results[f"step{step}/exp_avg_sq/{name}"] = finite(state["exp_avg_sq"])
        validate_capture(args.lane, counts)
        args.out.mkdir(parents=True, exist_ok=True)
        torch.save(results, args.out / f"{args.lane}-rank{rank}.pt")
        (args.out / f"{args.lane}-rank{rank}-graphs.json").write_text(json.dumps(counts, indent=2))
        print(json.dumps({"lane": args.lane, "rank": rank, "graphs": counts,
                          "status": "PASS", "scope": "BF16 TE SwiGLU FSDP2 GA4, 3 steps"}), flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
