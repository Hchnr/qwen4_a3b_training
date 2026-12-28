"""CP2 zigzag CE, native FSDP reduction and replay-safe Action58 split-lane traces on Gloo."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F


def _run(rank, size, root):
    from megatron.core.distributed import torch_fully_sharded_data_parallel as fsdp
    from megatron.core.distributed.finalize_model_grads import finalize_model_grads
    from megatron.core.pipeline_parallel.schedules import forward_step_calc_loss
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.training.global_vars import set_run_config
    from torch.distributed.device_mesh import DeviceMesh

    from qwen_sft.megatron.callbacks import ActionTrainCallback
    from qwen_sft.megatron.fsdp import _torch_fsdp2_token_normalization
    from qwen_sft.megatron.step import action_vl_forward_step

    owner, lane = divmod(rank, 2)
    root = Path(root)
    dist.init_process_group("gloo", init_method=(root / "pg").as_uri(), rank=rank, world_size=size)
    try:
        pairs = [dist.new_group([r, r + 1]) for r in range(0, size, 2)]
        singles = [dist.new_group([r]) for r in range(size)]
        groups = ProcessGroupCollection(cp=pairs[owner], tp=singles[rank], pp=singles[rank],
                                        dp_cp=dist.group.WORLD, embd=None, pos_embd=None)
        config = TransformerConfig(num_layers=1, hidden_size=8, num_attention_heads=2,
                                   context_parallel_size=2, calculate_per_token_loss=True)
        set_run_config(SimpleNamespace(rerun_state_machine=SimpleNamespace(check_for_nan_in_loss=False,
                                                                           check_for_spiky_loss=False)))
        # Each physical document is aligned to 2*CP. Choose mirrored chunks
        # inside each document, as Bridge does before invoking the LM loss.
        segments = (8, 4, 4)
        blocks = [s.reshape(4, -1) for s in torch.arange(16).split(segments)]
        positions = torch.cat([b[[lane, 3 - lane]].reshape(-1) for b in blocks])
        def batch(dp, slot):
            ids = (torch.arange(16)[None, :] + 3 * slot + dp) % 13
            mask = (ids + slot).remainder(5) <= dp + 1
            mask[:, [6, 7, 11, 14, 15]] = False
            if slot == 0:
                mask.zero_()
                mask[0, 3] = True  # CP0 has no supervised rows in this slot.
            labs = (ids + 3 + slot).remainder(13).masked_fill(~mask, -100)
            return SimpleNamespace(input_ids=ids, labels=labs, loss_mask=mask.float(), image_grid_thw=torch.empty(0, 3),
                                   pixel_values=torch.empty(0), segment_lengths=segments, position_ids=None)

        class TinyBridge(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = config
                self.pg_collection = groups
                self.table = torch.nn.Parameter(torch.linspace(-0.3, 0.7, 16 * 13).view(16, 13))

            def forward(self, input_ids, labels, loss_mask, packed_seq_params, **kwargs):
                assert packed_seq_params.cu_seqlens_q.tolist() == [0, 8, 12, 16]
                assert input_ids.shape == labels.shape == loss_mask.shape == (1, 16)
                rows = self.table[input_ids[:, positions]]
                losses = F.cross_entropy(rows.flatten(0, 1), labels[:, positions].flatten(), reduction="none")
                return losses.reshape(1, -1), loss_mask[:, positions]

        class Loader:
            dp_rank, dp_size, grad_accumulation = owner, size // 2, 3
            iteration = 0

            def __init__(self):
                self.pending = []

            def save_state(self):
                return {"iteration": self.iteration}

            def commit_update(self, step):
                self.iteration = step
                return self.pending

            def abort(self):
                raise AssertionError("unexpected trace abort")

        def record(slot, count):
            row = dict(rank=owner, global_id=slot, supervised_tokens=count, input_ids_hash=f"pack-{owner}-{slot}")
            return SimpleNamespace(trace=row, to_record=lambda: dict(row))

        loader = Loader()
        expected = TinyBridge()
        totals = []
        expected_rows = {}
        denominator = 0
        for dp in range(size // 2):
            for slot in range(3):
                b = batch(dp, slot)
                ce = F.cross_entropy(expected.table[b.input_ids].view(-1, 13), b.labels.flatten(), reduction="none")
                n = int(b.loss_mask.sum())
                numerator = (ce * b.loss_mask.flatten()).sum()
                expected_rows[dp, slot] = (numerator.item(), n)
                totals.append(numerator)
                denominator += n
        total_loss = sum(totals) / denominator
        total_loss.backward()
        ddp = SimpleNamespace(finalize=lambda: None, reshard_after_forward=True)
        mesh = DeviceMesh.from_group(dist.group.WORLD, "cpu")
        with patch.object(fsdp.DeviceMesh, "from_group", return_value=mesh):
            wrapper = fsdp.TorchFullyShardedDataParallel(config, ddp, TinyBridge(), process_group=dist.group.WORLD)
        context = SimpleNamespace(model=[wrapper], train_state=SimpleNamespace(iteration=0),
                                  optimizer=SimpleNamespace(param_groups=[{"lr": .125}]))
        reports = []
        def callback(resume):
            return ActionTrainCallback(SimpleNamespace(loader=loader), root, resume, loss_reports=reports,
                                       context_parallel_size=2)

        cb = callback(None)
        cb.on_train_start(context)
        cb.on_train_step_start(context)
        store = []
        tokens = torch.tensor(0, dtype=torch.int)
        for slot in range(3):
            b = batch(owner, slot)
            loader.pending.append(record(slot, int(b.loss_mask.sum())))
            rows, loss_fn = action_vl_forward_step(iter([b]), wrapper, context_parallel_size=2, loss_reports=reports)
            loss, n = forward_step_calc_loss(wrapper, rows, loss_fn, config, None, False, 3, store,
                                             cp_group_size=2, is_last_stage=True)
            assert n.item() == b.loss_mask[:, positions].sum().item()
            assert loss.requires_grad and not reports[-1].requires_grad
            tokens += n
            loss.backward()
        before = [report.clone() for report in reports]
        with _torch_fsdp2_token_normalization():
            finalize_model_grads([wrapper], tokens, pg_collection=groups)
        assert tokens.item() == denominator
        p, = wrapper.parameters()
        torch.testing.assert_close(p.grad.full_tensor(), expected.table.grad, rtol=1e-5, atol=1e-7)
        context.loss_dict, context.grad_norm, context.skipped_iter = {"lm loss": total_loss.detach()}, 1.0, False
        with (patch.object(torch.cuda, "max_memory_allocated", return_value=1000 + rank),
              patch.object(torch.cuda, "max_memory_reserved", return_value=2000 + rank)):
            cb.on_train_step_end(context)
        assert all(torch.equal(x, y) for x, y in zip(reports, before, strict=True))
        prefix = root / "trace" if lane == 0 else root / "trace/cp_rank_00001"
        path = prefix / f"dp_rank_{owner:05d}.jsonl"
        saved = path.read_bytes()
        read = [json.loads(line) for line in saved.splitlines()]
        assert len(read) == 3 and [r["global_id"] for r in read] == [0, 1, 2]
        for slot, row in enumerate(read):
            total, n = expected_rows[owner, slot]
            assert row["local_loss_tokens"] == n and row["local_loss_sum"] == pytest.approx(total)
            assert row["cuda_peak_allocated"] == 1000 + rank and row["cuda_peak_reserved"] == 2000 + rank
            assert row["input_ids_hash"] == f"pack-{owner}-{slot}"
        suffix = "_cp_rank_00001" if lane else ""
        assert (root / f"parameters_dp_rank_{owner:05d}{suffix}.json").is_file()
        path.write_bytes(saved + b'{"iteration":2,"global_id":3}\n')
        context.train_state.iteration = 1
        for _ in range(2):
            callback(1).on_train_start(context)
            assert path.read_bytes() == saved
        dist.barrier()
        assert len(list((root / "trace").glob("dp_rank_*.jsonl"))) == size // 2
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("size", [2, 4])
def test_gloo_cp_loss_gradients_and_trace_owners(tmp_path, size):
    pytest.importorskip("megatron.training")
    torch.multiprocessing.start_processes(_run, args=(size, str(tmp_path)), nprocs=size, start_method="fork")
