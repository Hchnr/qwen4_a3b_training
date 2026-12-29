"""Two H100s: native 27-layer vision decoder, group-three replay and GA4 updates."""

import argparse
from datetime import timedelta
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from torch import distributed as dist
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.metadata import MetadataIndex, TensorStorageMetadata
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard


def load_vision_decoder(checkpoint):
    prefix = "vision_model.decoder.layers."
    reader = FileSystemReader(checkpoint)
    metadata = reader.read_metadata()
    layers = [dict() for _ in range(27)]
    for key, spec in metadata.state_dict_metadata.items():
        if not key.startswith(prefix) or not isinstance(spec, TensorStorageMetadata):
            continue
        name = key.removeprefix(prefix)
        if spec.size[0] != 27:
            raise ValueError(f"Unexpected layer axis for {name}: {spec.size}")
        buffers = [torch.empty(spec.size[1:], dtype=spec.properties.dtype) for _ in layers]
        coverage = [0] * len(layers)
        for chunk in spec.chunks:
            if chunk.sizes[0] != 1:
                raise ValueError(f"Unexpected layer chunk for {name}: {chunk}")
            layer = chunk.offsets[0]
            storage = metadata.storage_data[MetadataIndex(key, chunk.offsets)]
            with (checkpoint / storage.relative_path).open("rb") as handle:
                handle.seek(storage.offset)
                value = torch.load(io.BytesIO(handle.read(storage.length)), map_location="cpu", weights_only=True)
            slices = tuple(slice(start, start + size) for start, size in zip(chunk.offsets[1:], chunk.sizes[1:], strict=True))
            buffers[layer][slices].copy_(value[0])
            coverage[layer] += value[0].numel()
        for idx, part in enumerate(buffers):
            if coverage[idx] != part.numel():
                raise ValueError(f"Missing checkpoint extents for {idx}.{name}")
            layers[idx][name] = part
    if not layers[0]:
        raise ValueError("No Qwen3.5 vision decoder weights in the checkpoint")
    return layers


def make_vision(provider, weights, mesh, *, hybrid):
    from megatron.bridge.models.qwen.qwen3.modeling import model as bridge
    from qwen_sft.megatron.vision_fa3_backward import enable_vision_fa3_backward

    cfg = bridge.get_vision_model_config(provider.vision_config, megatron_config=provider)
    assert cfg.num_layers == 27 and cfg.recompute_method == "uniform" and cfg.recompute_num_layers == 3
    spec = bridge.get_vit_layer_with_transformer_engine_spec()
    spec.submodules.self_attention.module = bridge.Qwen3VLSelfAttention
    merger = bridge.PatchMergerSubmodules(
        patch_norm=bridge.TENorm, linear_fc1=bridge.TEColumnParallelLinear, linear_fc2=bridge.TERowParallelLinear,
    )
    vision = bridge.Qwen3VLVisionModel(
        cfg, spec, merger, pg_collection=bridge.ProcessGroupCollection.use_mpu_process_groups(),
    ).to(device="cuda", dtype=torch.bfloat16).train()
    with torch.no_grad():
        for layer, source in zip(vision.decoder.layers, weights, strict=True):
            params = dict(layer.named_parameters())
            assert params.keys() == source.keys()
            for name, param in params.items():
                param.copy_(source[name])
    if hybrid:
        enable_vision_fa3_backward([SimpleNamespace(vision_model=vision)])
    fully_shard(vision.decoder, mesh=mesh, reshard_after_forward=False)
    return vision


def fixtures(vision, rank):
    from qwen_sft.megatron.vision_grid import _packed_frames_from_host, copy_vision_grid

    g = torch.Generator(device="cuda").manual_seed(938 + rank)
    batches = []
    for frames in (((1, 8, 10), (1, 6, 12)), ((1, 6, 12), (1, 8, 10))) * 2:
        rows = sum(t * h * w for t, h, w in frames)
        grid = copy_vision_grid(torch.tensor(frames), torch.device("cuda"))
        offsets = _packed_frames_from_host(vision.build_packed_seq_params, grid)
        rope = vision.rot_pos_emb(grid).reshape(rows, 1, 1, -1).repeat(1, 1, 1, 2)
        hidden = torch.randn((rows, 1, 1152), dtype=torch.bfloat16, device="cuda", generator=g)
        dy = torch.randn(hidden.shape, dtype=torch.bfloat16, device="cuda", generator=g) * 0.03125
        batches.append((hidden, dy, offsets, rope))
    return batches


def local(t):
    return t.to_local() if hasattr(t, "to_local") else t


def optimizer_for(decoder):
    owners = dict(decoder.named_parameters())
    masters = {name: local(param).detach().float().requires_grad_() for name, param in owners.items()}
    return owners, masters, torch.optim.AdamW(masters.values(), lr=1e-5, fused=True)


def metrics(a, b):
    a, b = a.detach().float(), b.detach().float()
    delta = a - b
    return torch.stack((delta.norm() / b.norm().clamp_min(1e-12), delta.abs().max()))


def worst(values):
    names = tuple(values)
    array = torch.stack(tuple(values.values())).cpu()
    if not torch.isfinite(array).all():
        raise AssertionError("Nonfinite comparison")
    idx = array[:, 0].argmax().item()
    return {"tensor": names[idx], "relative_l2": array[idx, 0].item(), "max_abs": array[:, 1].max().item()}


def run(args):
    from megatron.core import parallel_state, tensor_parallel
    from qwen_sft.config import load_run_settings
    from qwen_sft.megatron.recipe import build_recipe

    if int(os.environ.get("WORLD_SIZE", 0)) != 2:
        raise ValueError("Launch exactly two ranks on one node")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if torch.cuda.get_device_capability() != (9, 0):
        raise ValueError("Expected Hopper GPUs")
    dist.init_process_group("nccl", timeout=timedelta(minutes=10))
    try:
        rank = dist.get_rank()
        parallel_state.initialize_model_parallel()
        mesh = init_device_mesh("cuda", (2,))
        tensor_parallel.model_parallel_cuda_manual_seed(1234)
        with TemporaryDirectory() as tmp:
            config = load_run_settings(args.config)
            provider = build_recipe(config, Path(tmp)).model
            weights = load_vision_decoder(args.checkpoint)
            models = {lane: make_vision(provider, weights, mesh, hybrid=(lane == "hybrid"))
                      for lane in ("native_a", "native_b", "hybrid")}
            del weights
            batches = fixtures(models["native_a"], rank)
        states = {lane: optimizer_for(model.decoder) for lane, model in models.items()}
        for param in states["native_a"][0]:
            a = local(states["native_a"][0][param])
            assert all(torch.equal(a, local(states[lane][0][param])) for lane in ("native_b", "hybrid"))
        for step in range(3):
            snapshots = {}
            for lane, model in models.items():
                torch.manual_seed(761 + step)
                tensor_parallel.model_parallel_cuda_manual_seed(761 + step)
                owners, masters, optimizer = states[lane]
                optimizer.zero_grad(set_to_none=True)
                for p in owners.values():
                    p.grad = None
                outputs = []
                for slot, (hidden, dy, offset, rope) in enumerate(batches):
                    model.decoder.set_requires_gradient_sync(slot == 3, recurse=False)
                    model.decoder.set_reshard_after_backward(slot == 3, recurse=False)
                    x = hidden.detach().requires_grad_()
                    out, _ = model.decoder(hidden_states=x, attention_mask=None, rotary_pos_emb=rope,
                                           packed_seq_params=offset)
                    out.backward(dy)
                    outputs.extend((out.detach(), x.grad))
                rng = (torch.get_rng_state(), torch.cuda.get_rng_state(),
                       *tensor_parallel.get_cuda_rng_tracker().get_states().values())
                grads = {name: local(p.grad).detach().clone() for name, p in owners.items()}
                for name, master in masters.items():
                    master.grad = grads[name].float()
                optimizer.step()
                with torch.no_grad():
                    for name, p in owners.items():
                        local(p).copy_(masters[name])
                snapshots[lane] = (outputs, rng, grads, {name: local(p).detach().clone() for name, p in owners.items()})
            ref = snapshots["native_a"]
            for lane in ("native_b", "hybrid"):
                other = snapshots[lane]
                if not all(torch.equal(x, y) for x, y in zip(other[1], ref[1], strict=True)):
                    raise AssertionError(f"{lane} advanced training RNG differently from native")
                if step == 0 and not all(torch.equal(x, y) for x, y in zip(other[0][::2], ref[0][::2], strict=True)):
                    raise AssertionError(f"{lane} changed the first-step vision forward")
                records = {"activation": worst({str(i): metrics(x, y) for i, (x, y) in
                                                 enumerate(zip(other[0], ref[0], strict=True))}),
                           "grad": worst({n: metrics(other[2][n], r) for n, r in ref[2].items()}),
                           "weight": worst({n: metrics(other[3][n], r) for n, r in ref[3].items()})}
                print(json.dumps(dict(rank=rank, step=step + 1, lane=lane, **records)), flush=True)
                if (records["activation"]["relative_l2"] > 0.03 or records["grad"]["relative_l2"] > 0.03
                        or records["weight"]["relative_l2"] > 0.002):
                    raise AssertionError("Two-rank vision numerical limits exceeded")
        if rank == 0:
            print(json.dumps({"status": "pass", "layers": 27, "ga": 4, "steps": 3}), flush=True)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Node-local torch_dist iteration directory", required=True)
    run(parser.parse_args())
