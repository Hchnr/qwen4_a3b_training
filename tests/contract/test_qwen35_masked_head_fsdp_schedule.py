"""Count native FSDP2 head transfers and compare globally normalized updates."""

from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.nn import functional as F


class _Language(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.layers = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
        self.output_layer = nn.Linear(8, 48, bias=False)
        self.config = SimpleNamespace(use_mup=False, mtp_num_layers=None)
        self.share_embeddings_and_output_weights = False

    def forward(self, x, *, labels=None, packed_seq_params=None, output_processor=None, output_processor_context=None):
        hidden = self.decoder.layers(x)
        if output_processor is None:
            return self.output_layer(hidden)
        return output_processor(hidden_states=hidden, output_layer=self.output_layer, labels=labels,
                                context=output_processor_context)


class _Tail(nn.Module):
    """FSDP wraps this post-head operation and prefetches the preceding head."""

    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(4))

    def forward(self, x):
        return x * self.gain.mean()


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = _Language()
        self.tail = _Tail()
        self._fsdp_modules = {nn.Linear, _Tail}

    def forward(self, x, labels=None, mask=None):
        packed = SimpleNamespace(action58_head_loss_mask=mask)
        out = self.language_model(x, labels=labels, packed_seq_params=packed)
        if labels is None:
            return self.tail(out)
        rows, total = out
        return rows, self.tail(total)


def _data(step, owner, slot):
    g = torch.Generator().manual_seed(317 + 100 * step + 10 * owner + slot)
    rows = 13 + 2 * owner + slot
    x = torch.randn(rows, 1, 8, generator=g, dtype=torch.bfloat16).requires_grad_()
    labels = torch.randint(0, 48, (1, rows), generator=g)
    mask = ((torch.arange(rows) + slot) % (owner + 2) == 0).float().reshape_as(labels)
    return x, labels, mask


def _compare(rank, directory):
    import torch.distributed as dist
    from megatron.core.distributed import torch_fully_sharded_data_parallel as native
    from torch.distributed.device_mesh import DeviceMesh

    from qwen_sft.megatron.fsdp import _torch_fsdp2_dense_schedule, _torch_fsdp2_token_normalization
    from qwen_sft.megatron.linear_ce import enable_masked_head

    def run(mesh, use_schedule):
        torch.manual_seed(302)
        reference = _Model().bfloat16()
        model = _Model().bfloat16()
        model.load_state_dict(reference.state_dict())
        enable_masked_head([model], chunk_rows=8)
        cfg = SimpleNamespace(transformer_impl="transformer_engine", recompute_granularity="full")
        ddp = SimpleNamespace(reshard_after_forward=True, finalize=lambda: None)
        schedule = _torch_fsdp2_dense_schedule(
            forward_prefetch=False, accumulate_layers=0, accumulate_vision=False,
            skip_masked_head_backward_unshard=True,
        ) if use_schedule else nullcontext()
        with schedule, patch.object(native.DeviceMesh, "from_group", return_value=mesh):
            wrapper = native.TorchFullyShardedDataParallel(cfg, ddp, model, process_group=dist.group.WORLD)

        head = model.language_model.output_layer
        assert model.tail._get_fsdp_state()._states_to_backward_prefetch == [head._get_fsdp_state()]
        assert head._get_fsdp_state()._states_to_backward_prefetch == [
            model.language_model.decoder.layers[-1]._get_fsdp_state(),
        ]
        optimizer = torch.optim.SGD(wrapper.parameters(), lr=0.05)
        ref_opt = torch.optim.SGD(reference.parameters(), lr=0.05)
        obs = []

        def head_calls():
            # Each decoder Linear has 72 elements and the tail has 4. Only the
            # untied 48x8 head owns a collective of exactly 384 elements.
            return (sum(c.args[0].numel() == 384 for c in gather.call_args_list),
                    sum(c.kwargs["input"].numel() == 384 for c in scatter.call_args_list))

        with (patch.object(dist, "all_gather_into_tensor", wraps=dist.all_gather_into_tensor) as gather,
              patch.object(dist, "reduce_scatter_tensor", wraps=dist.reduce_scatter_tensor) as scatter,
              _torch_fsdp2_token_normalization()):
            for step in range(2):
                optimizer.zero_grad()
                ref_opt.zero_grad()
                local_count = torch.zeros((), dtype=torch.int64)
                ref_count = 0
                for owner in range(2):
                    for slot in range(3):
                        x, labels, mask = _data(step, owner, slot)
                        native_logits = reference.language_model(x)
                        native_rows = F.cross_entropy(native_logits[:, 0].float(), labels[0], reduction="none")
                        reference.tail((native_rows * mask[0]).sum()).backward()
                        ref_count += int(mask.sum())
                        if owner == rank:
                            xx = x.detach().requires_grad_()
                            rows, total = wrapper(xx, labels, mask)
                            total.backward()
                            torch.testing.assert_close(rows[0], native_rows, rtol=.001, atol=.001)
                            torch.testing.assert_close(xx.grad, x.grad, rtol=.02, atol=.001)
                            obs.extend((rows.detach().clone(), total.detach().clone(), xx.grad.clone()))
                            local_count += mask.sum().long()
                dist.all_reduce(local_count)
                assert local_count.item() == ref_count
                wrapper.scale_gradients(1.0 / local_count)
                for (name, param), (ref_name, ref) in zip(model.named_parameters(),
                                                         reference.named_parameters(), strict=True):
                    assert name == ref_name
                    ref.grad.div_(ref_count)
                    grad = param.grad.to_local()
                    torch.testing.assert_close(grad, ref.grad.chunk(2, dim=0)[rank], rtol=.02, atol=.0015)
                    obs.append(grad.clone())
                optimizer.step()
                ref_opt.step()
                obs.extend(p.to_local().detach().clone() for p in wrapper.parameters())
            training_calls = head_calls()
            gather.reset_mock()
            scatter.reset_mock()

            x, _, _ = _data(7, rank, 0)
            with torch.no_grad():
                prediction = wrapper(x)
            assert prediction.shape[-1] == 48 and head_calls() == (1, 0)
            obs.append(prediction.clone())
            gather.reset_mock()
            scatter.reset_mock()
            optimizer.zero_grad()
            logits = wrapper(x)
            logits.float().square().mean().backward()
            obs.extend((logits.detach().clone(), x.grad.clone()))
            obs.extend(p.grad.to_local().clone() for p in wrapper.parameters())
            assert head_calls() == (2, 1)
        return obs, model, training_calls

    directory = Path(directory)
    dist.init_process_group("gloo", init_method=(directory / "gloo").as_uri(),
                            world_size=2, rank=rank, timeout=timedelta(seconds=60))
    try:
        mesh = DeviceMesh.from_group(dist.group.WORLD, "cpu")
        baseline, baseline_model, baseline_calls = run(mesh, False)
        actual, trial_model, calls = run(mesh, True)
        assert baseline_calls == (12, 6) and calls == (6, 6), (baseline_calls, calls)
        assert tuple(trial_model.state_dict()) == tuple(baseline_model.state_dict())
        for got, ref in zip(actual, baseline, strict=True):
            torch.testing.assert_close(got, ref, atol=0, rtol=0)

        # Save from the optimized wrapper, destroy the comparison weights, and
        # load into the ordinary FSDP2 wrapper with native DCP and strict FQNs.
        import torch.distributed.checkpoint as dcp

        checkpoint = directory / "model-checkpoint"
        dcp.save({"model": trial_model.state_dict()}, checkpoint_id=checkpoint)
        with torch.no_grad():
            for param in baseline_model.parameters():
                param.to_local().fill_(17)
        state = baseline_model.state_dict()
        dcp.load({"model": state}, checkpoint_id=checkpoint)
        baseline_model.load_state_dict(state, strict=True)
        for key, expected in trial_model.state_dict().items():
            restored = baseline_model.state_dict()[key]
            assert restored.placements == expected.placements and restored.dtype == expected.dtype
            torch.testing.assert_close(restored.to_local(), expected.to_local(), atol=0, rtol=0)
    finally:
        dist.destroy_process_group()


def test_masked_head_skips_only_its_backward_parameter_gather(tmp_path):
    if not torch.distributed.is_gloo_available():
        pytest.skip("CPU FSDP2 contract requires Gloo")
    torch.multiprocessing.spawn(_compare, args=(str(tmp_path),), nprocs=2)
