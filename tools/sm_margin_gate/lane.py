"""A single independent BF16 TE/FSDP2 parity lane. Not a speed benchmark."""
import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard


CASES = (("gdn_in", 4096, 12352), ("ffn_up", 4096, 24576), ("ffn_down", 12288, 4096))


def save_tensor(directory, name, tensor):
    if hasattr(tensor, "to_local"):
        tensor = tensor.to_local()
    tensor = tensor.detach()
    if not torch.isfinite(tensor).all().item():
        raise AssertionError(f"nonfinite {name}")
    path = directory / (name + ".pt")
    with path.open("xb") as stream:
        torch.save(tensor.cpu().contiguous(), stream)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", choices=("baseline_a", "baseline_b", "margin8"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.lane.startswith("baseline"):
        if "NVTE_EXT_MARGIN_SM" in os.environ:
            raise RuntimeError("baseline must leave NVTE_EXT_MARGIN_SM unset, not set to 0")
    elif os.environ.get("NVTE_EXT_MARGIN_SM") != "8":
        raise RuntimeError("margin lane requires NVTE_EXT_MARGIN_SM=8")

    from transformer_engine.pytorch import Linear
    from transformer_engine.pytorch.fp8 import FP8GlobalStateManager
    import transformer_engine

    if FP8GlobalStateManager.is_fp8_enabled():
        raise RuntimeError("FP8 must remain disabled")
    if not torch.__version__.startswith("2.12.0a0+0291f960b6"):
        raise RuntimeError("gate requires pinned torch")
    rank, local_rank, world = (int(os.environ[x]) for x in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    if world != 2:
        raise ValueError("gate requires two ranks")
    torch.cuda.set_device(local_rank)
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("gate requires H100")
    dist.init_process_group("nccl")
    destination = args.out / args.lane / f"rank-{rank:02d}"
    destination.mkdir(parents=True, exist_ok=False)
    try:
        mesh = init_device_mesh("cuda", (2,))
        rows, steps, microbatches = 16128, 3, 4
        manifest = {"lane": args.lane, "rank": rank, "world_size": world,
                    "rows": rows, "steps": steps, "microbatches": microbatches,
                    "sm_count": torch.cuda.get_device_properties(local_rank).multi_processor_count,
                    "margin": os.environ.get("NVTE_EXT_MARGIN_SM"),
                    "te_path": str(Path(transformer_engine.__file__).resolve()), "cases": CASES}
        for case_no, (case, in_features, out_features) in enumerate(CASES):
            torch.manual_seed(30400 + case_no)
            torch.cuda.manual_seed_all(30400 + case_no)

            class Model(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.layer = Linear(in_features, out_features, bias=False,
                                        params_dtype=torch.bfloat16, device="cuda")

                def forward(self, x):
                    return self.layer(x)

            model = Model().train()
            if tuple(model.layer.weight.shape) != (out_features, in_features):
                raise AssertionError("unexpected native TE weight shape")
            model.layer.compile(fullgraph=False, dynamic=False)
            fully_shard(model.layer, mesh=mesh, reshard_after_forward=True)
            fully_shard(model, mesh=mesh, reshard_after_forward=True)
            parameters = dict(model.named_parameters())
            if list(parameters) != ["layer.weight"]:
                raise AssertionError("unexpected parameter set")
            parameter = parameters["layer.weight"]
            save_tensor(destination, f"{case}-initial-weight", parameter)
            masters = {name: p.to_local().detach().float().clone().requires_grad_()
                       for name, p in parameters.items()}
            optimizer = torch.optim.AdamW(list(masters.values()), lr=1e-5, weight_decay=0.1,
                                          foreach=False, fused=False)
            for step in range(steps):
                model.zero_grad(set_to_none=True)
                optimizer.zero_grad(set_to_none=True)
                for mb in range(microbatches):
                    model.set_requires_gradient_sync(mb == microbatches - 1)
                    generator = torch.Generator(device="cpu").manual_seed(
                        90000 + rank * 1000 + case_no * 100 + step * 10 + mb)
                    x = torch.randn((rows, in_features), generator=generator).to(
                        device="cuda", dtype=torch.bfloat16).requires_grad_()
                    y = model(x)
                    if tuple(y.shape) != (rows, out_features):
                        raise AssertionError("unexpected TE projection output shape")
                    (y.float().square().mean() / microbatches).backward()
                    save_tensor(destination, f"{case}-s{step}-m{mb}-output", y)
                    save_tensor(destination, f"{case}-s{step}-m{mb}-input-grad", x.grad)
                for name, p in parameters.items():
                    if p.grad is None:
                        raise AssertionError(f"missing gradient {name}")
                    grad = p.grad.to_local().detach()
                    save_tensor(destination, f"{case}-s{step}-weight-grad", grad)
                    masters[name].grad = grad.float().clone()
                optimizer.step()
                with torch.no_grad():
                    for name, p in parameters.items():
                        master = masters[name]
                        p.to_local().copy_(master.to(dtype=torch.bfloat16))
                        save_tensor(destination, f"{case}-s{step}-weight", p)
                        save_tensor(destination, f"{case}-s{step}-master", master)
                        for key in ("exp_avg", "exp_avg_sq"):
                            save_tensor(destination, f"{case}-s{step}-{key}", optimizer.state[master][key])
            del optimizer, masters, parameters, parameter, model
            torch.cuda.synchronize()
            dist.barrier()
        with (destination / "complete.json").open("x") as stream:
            json.dump(manifest, stream, indent=2)
        print(json.dumps({"status": "PASS", **manifest}), flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
