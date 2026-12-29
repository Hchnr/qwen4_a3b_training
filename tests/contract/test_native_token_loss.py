"""Optional CPU integration test against the pinned Megatron checkout."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.skipif(os.environ.get("QWEN_MEGATRON_CPU_CONTRACT") != "1", reason="requires pinned Megatron")
def test_native_vl_loss_matches_global_target_token_mean():
    subprocess.run([
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
        str(Path(__file__).resolve()),
    ], env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}, check=True, timeout=180)


def _run_distributed():
    import torch
    import torch.distributed as dist
    from megatron.core.distributed.finalize_model_grads import finalize_model_grads
    from megatron.core.pipeline_parallel.schedules import forward_step_calc_loss
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.training.global_vars import set_run_config

    from qwen_sft.megatron.step import action_vl_forward_step

    class TinyVL(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Parameter(torch.linspace(-1, 1, 169).reshape(13, 13))
            self.config = TransformerConfig(num_layers=1, hidden_size=8, num_attention_heads=2,
                                            calculate_per_token_loss=True)

        def logits(self, tokens, pixels):
            return self.table[tokens] + pixels.float().mean() * torch.arange(13) / 13

        def forward(self, *, input_ids, labels, pixel_values, image_grid_thw):
            assert image_grid_thw.tolist() == [[1, 2, 2]]
            assert pixel_values.dtype == torch.bfloat16
            logits = self.logits(input_ids, pixel_values)
            return torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none").view_as(labels)

        def finish_grad_sync(self, *, force_all_reduce=None):
            dist.all_reduce(self.table.grad)

        def scale_gradients(self, scale):
            self.table.grad.mul_(scale)

    def microbatch(rank, slot):
        tokens = (torch.arange(7) + 2 * rank + 3 * slot) % 13
        labels = (tokens + rank + slot + 1) % 13
        mask = torch.arange(7) >= (5 - rank - slot)
        return SimpleNamespace(input_ids=tokens[None, :], labels=labels[None, :], loss_mask=mask[None, :].float(),
                               position_ids=None,
                               pixel_values=torch.full((4, 8), (rank + slot) / 8),
                               image_grid_thw=torch.tensor([[1, 2, 2]]), segment_lengths=())

    dist.init_process_group("gloo")
    try:
        rank = dist.get_rank()
        singleton_groups = [dist.new_group([owner]) for owner in range(dist.get_world_size())]
        local = singleton_groups[rank]
        groups = ProcessGroupCollection(tp=local, pp=local, dp_cp=dist.group.WORLD, embd=None, pos_embd=None)
        set_run_config(SimpleNamespace(rerun_state_machine=SimpleNamespace(
            check_for_nan_in_loss=False, check_for_spiky_loss=False,
        )))
        for ga in (1, 3):
            model = TinyVL()
            reports = []
            observed = []
            target_count = torch.tensor(0, dtype=torch.int32)
            for slot in range(ga):
                output, loss_fn = action_vl_forward_step(iter([microbatch(rank, slot)]), model, loss_reports=observed)
                loss, count = forward_step_calc_loss(model, output, loss_fn, model.config, None, False, ga, reports,
                                                     cp_group_size=1, is_last_stage=True)
                target_count += count
                loss.backward()
            finalize_model_grads([model], target_count, pg_collection=groups)

            reference = TinyVL()
            reference_logits = []
            reference_labels = []
            for owner in range(dist.get_world_size()):
                for slot in range(ga):
                    batch = microbatch(owner, slot)
                    mask = batch.loss_mask.bool()
                    reference_logits.append(reference.logits(batch.input_ids, batch.pixel_values)[mask])
                    reference_labels.append(batch.labels[mask])
            expected = torch.nn.functional.cross_entropy(torch.cat(reference_logits), torch.cat(reference_labels))
            expected.backward()
            assert len(observed) == ga
            for item, report in zip(observed, reports, strict=True):
                torch.testing.assert_close(item, report["lm loss"])
            numerator_and_count = torch.stack([x["lm loss"] for x in reports]).sum(dim=0)
            dist.all_reduce(numerator_and_count)
            assert target_count.item() == sum(labels.numel() for labels in reference_labels)
            torch.testing.assert_close(numerator_and_count[0] / numerator_and_count[1], expected)
            torch.testing.assert_close(model.table.grad, reference.table.grad, rtol=1e-5, atol=1e-7)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    _run_distributed()
