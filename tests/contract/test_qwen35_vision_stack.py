"""Compare native FSDP2 vision layer and stack ownership, GA4 updates and DCP keys on Gloo."""
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest


def _compare(rank, directory):
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from megatron.core.distributed import torch_fully_sharded_data_parallel as native
    from megatron.core.num_microbatches_calculator import (
        destroy_num_microbatches_calculator,
        init_num_microbatches_calculator,
    )
    from megatron.core.transformer.transformer_layer import TransformerLayer
    from torch import nn
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.fsdp import FSDPModule
    from torch.utils.checkpoint import checkpoint

    from qwen_sft.megatron.fsdp import _torch_fsdp2_dense_schedule

    class SharedLayer(nn.Module):
        def __init__(self):
            nn.Module.__init__(self)
            self.weight = nn.Parameter(torch.randint(-3, 4, (4, 4)).float() / 64)

        def forward(self, x):
            return x + nn.functional.linear(x, self.weight)

    # Selected via Megatron's default TransformerLayer class, without a hook declaration.
    class NativeOnly(TransformerLayer):
        __init__ = SharedLayer.__init__
        forward = SharedLayer.forward
        __call__ = nn.Module.__call__

    class Stack(nn.Module):
        def __init__(self, layers):
            super().__init__()
            self.layers = nn.ModuleList(layers)

        def forward(self, x, replay=False):
            for layer in self.layers:
                x = checkpoint(layer, x, use_reentrant=False) if replay else layer(x)
            return x

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_model = nn.Module()
            self.vision_model.stem = nn.Linear(4, 4)
            self.vision_model.decoder = Stack([NativeOnly() if i % 2 else SharedLayer() for i in range(27)])
            self.vision_model.merger = SharedLayer()
            self.language_model = nn.Module()
            # Same container type and layer types occur outside the vision decoder.
            self.language_model.decoder = Stack([NativeOnly(), SharedLayer()])
            self.language_model.output_layer = SharedLayer()
            self._fsdp_modules = {SharedLayer}

        def forward(self, x):
            vision = self.vision_model
            x = vision.merger(vision.decoder(vision.stem(x), replay=True))
            return self.language_model.output_layer(self.language_model.decoder(x))

    def run(mesh, stack, resident):
        torch.manual_seed(21)
        model = Model().bfloat16()
        keys = tuple(model.state_dict())
        before = dict(model.named_modules())
        config = SimpleNamespace(transformer_impl="transformer_engine", recompute_granularity="full")
        ddp = SimpleNamespace(reshard_after_forward=True, finalize=lambda: None)
        with _torch_fsdp2_dense_schedule(
            forward_prefetch=False, accumulate_layers=0, accumulate_vision=resident, vision_stack=stack,
        ), patch.object(native.DeviceMesh, "from_group", return_value=mesh):
            wrapper = native.TorchFullyShardedDataParallel(config, ddp, model, process_group=dist.group.WORLD)

        modules = dict(model.named_modules())
        assert before.keys() == modules.keys() and all(modules[key] is mod for key, mod in before.items())
        vision_units = {"vision_model.decoder"} if stack else {f"vision_model.decoder.layers.{i}" for i in range(27)}
        expected = {"", "vision_model.merger", "language_model.output_layer",
                    "language_model.decoder.layers.0", "language_model.decoder.layers.1"} | vision_units
        assert {key for key, mod in modules.items() if isinstance(mod, FSDPModule)} == expected
        assert tuple(wrapper.state_dict()) == keys
        out = []
        optimizer = torch.optim.SGD(model.parameters(), lr=0.015625)
        for mb in range(4):
            x = (torch.arange(8).reshape(2, 4).float() / 8 + rank + mb / 4).bfloat16().requires_grad_()
            y = wrapper(x)
            y.float().square().sum().div(128).backward()
            out.extend((y.detach().clone(), x.grad.clone()))
            for unit in vision_units:
                group, = modules[unit]._get_fsdp_state()._fsdp_param_groups
                assert group.is_unsharded == (resident and mb < 3)
        for name, parameter in model.named_parameters():
            assert parameter.grad is not None, name
            out.append(parameter.grad.to_local().detach().clone())
        optimizer.step()
        for parameter in model.parameters():
            out.append(parameter.to_local().detach().clone())

        ckpt = Path(directory) / f"per_layer_resident_{resident}"
        if not stack:
            dcp.save({"model": wrapper.state_dict()}, checkpoint_id=ckpt)
        else:
            # Restore a per-layer checkpoint into the single-unit decoder by the original FQNs.
            before_load = {key: value.to_local().clone() for key, value in wrapper.state_dict().items()}
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
            state = wrapper.state_dict()
            dcp.load({"model": state}, checkpoint_id=ckpt)
            incompatible = model.load_state_dict(state, strict=True)
            assert not incompatible.missing_keys and not incompatible.unexpected_keys
            assert set(wrapper.state_dict()) == set(before_load)
            for name, value in wrapper.state_dict().items():
                torch.testing.assert_close(value.to_local(), before_load[name], rtol=0, atol=0)
        return out

    rendezvous = (Path(directory) / "gloo").as_uri()
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=120))
    try:
        init_num_microbatches_calculator(rank, global_batch_size=8, micro_batch_size=1, data_parallel_size=2)
        mesh = DeviceMesh.from_group(dist.group.WORLD, "cpu")
        for resident in (False, True):
            per_layer = run(mesh, False, resident)
            single_stack = run(mesh, True, resident)
            for left, right in zip(per_layer, single_stack, strict=True):
                torch.testing.assert_close(left, right, rtol=0, atol=0)
    finally:
        destroy_num_microbatches_calculator()
        dist.destroy_process_group()


def test_27_layer_vision_stack_fsdp2_gradients_residency_and_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("megatron.core.distributed.torch_fully_sharded_data_parallel")
    if not torch.distributed.is_gloo_available():
        pytest.skip("The CPU FSDP2 contract needs Gloo")
    torch.multiprocessing.spawn(_compare, args=(str(tmp_path),), nprocs=2)
