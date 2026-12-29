"""Exercise Flash-Next batch staging and loss with the pinned native schedule."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.skipif(os.environ.get('QWEN_MEGATRON_CPU_CONTRACT') != '1', reason='requires pinned Megatron')
def test_native_staged_mixed_losses():
    subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
                    str(Path(__file__).resolve())], check=True, timeout=180,
                   env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1'})


def run_rank():
    from functools import partial
    from types import SimpleNamespace
    import torch
    import torch.distributed as dist
    from megatron.core.distributed.finalize_model_grads import finalize_model_grads
    from megatron.core.pipeline_parallel.schedules import forward_step_calc_loss
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.training.global_vars import set_run_config
    from qwen_sft.data.loader import Fetched, TransactionalLoader
    from qwen_sft.data.schedule import SourceSchedule
    from qwen_sft.megatron.flash_next.loss_step import FlashNextLossOutput, flash_next_loss
    from qwen_sft.megatron.flash_next.update_batch import UpdateBatchBuffer, batch_loss_counts

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([0.3, -0.2, 0.5]))
            self.config = TransformerConfig(num_layers=1, hidden_size=8, num_attention_heads=2,
                                            calculate_per_token_loss=True)
        def finish_grad_sync(self, *, force_all_reduce=None):
            dist.all_reduce(self.weight.grad)
        def scale_gradients(self, scale):
            self.weight.grad.mul_(scale)

    def example(rank, slot):
        real = 4 + (rank + slot) % 3
        mask = [float((i + rank + slot) % 3 != 0) for i in range(real)] + [0.] * (7 - real)
        return SimpleNamespace(input_ids=torch.zeros((1, 7), dtype=torch.long),
                               loss_mask=torch.tensor([mask]), lengths=SimpleNamespace(physical=real),
                               segment_lengths=(real, 7 - real), pixel_values=torch.ones((4, 8)),
                               image_grid_thw=torch.tensor([[1, 2, 2]]))

    def values(model, batch, rank, slot):
        w = model.weight
        positions = torch.arange(7, dtype=w.dtype)[None, :]
        ce = (w[0] * (positions + 1) + w[1] - .2 * rank).square()
        mtp = (w[1] * (positions + 1) - w[2] + .1 * slot).square()
        counts = batch_loss_counts(batch).qsa
        kl = tuple(n * (w[2] * (i + 1) / 13 + w[0] * (rank + 1)).square()
                   for i, n in enumerate(counts))
        return FlashNextLossOutput.create(ce, mtp, kl, counts)

    dist.init_process_group('gloo')
    try:
        rank = dist.get_rank()
        local = [dist.new_group([owner]) for owner in range(2)]
        groups = ProcessGroupCollection(tp=local[rank], pp=local[rank], dp_cp=dist.group.WORLD, embd=None, pos_embd=None)
        set_run_config(SimpleNamespace(rerun_state_machine=SimpleNamespace(check_for_nan_in_loss=False,
                                                                           check_for_spiky_loss=False)))
        for ga in (1, 3):
            def fetch(candidate):
                return Fetched(example(rank, candidate.global_id), str(candidate.global_id), 0, {})
            loader = TransactionalLoader(SourceSchedule([1], seed=7), [[(i * 10, 10) for i in range(8)]], fetch,
                                         dp_rank=rank, dp_size=2, grad_accumulation=ga, fingerprints={'test': 'v1'})
            queue = UpdateBatchBuffer(loader, accumulation=ga, dp_group=dist.group.WORLD, reduction_device='cpu')
            totals = queue.begin_update()
            model, reports = TinyModel(), []
            token_count = torch.tensor(0, dtype=torch.int32)
            for slot in range(ga):
                batch = next(queue)
                out = values(model, batch, rank, slot)
                fn = partial(flash_next_loss, batch=batch, global_counts=totals)
                loss, tokens = forward_step_calc_loss(model, out, fn, model.config, None, False, ga, reports,
                                                      cp_group_size=1, is_last_stage=True)
                token_count += tokens
                loss.backward()
            finalize_model_grads([model], token_count, pg_collection=groups)
            reference = TinyModel()
            ce_total, mtp_total = 0, 0
            qsa_totals = [0] * 13
            for r in range(2):
                for s in range(ga):
                    b = example(r, s)
                    out = values(reference, b, r, s)
                    real = b.lengths.physical
                    ce_total = ce_total + (out.ce[0, :real] * b.loss_mask[0, :real]).sum()
                    mtp_total = mtp_total + (out.mtp[0, :real-1] * b.loss_mask[0, 1:real]).sum()
                    qsa_totals = [a + b for a, b in zip(qsa_totals, out.qsa_sums, strict=True)]
            objective = ce_total / totals.ce + 0.1 * mtp_total / totals.mtp
            objective = objective + 0.01 / 13 * sum(
                value / count for value, count in zip(qsa_totals, totals.qsa, strict=True) if count
            )
            objective.backward()
            torch.testing.assert_close(model.weight.grad, reference.weight.grad, atol=1e-6, rtol=1e-6)
            assert token_count.item() == totals.ce and len(reports) == ga
            loader.commit_update(1)
            queue.finish_update()
            assert loader.save_state()['iteration'] == 1
            loader.close()
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    run_rank()
