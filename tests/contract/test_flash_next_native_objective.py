"""Check Flash-Next numerator scaling through the pinned Megatron schedule."""

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


@pytest.mark.skipif(os.environ.get("QWEN_MEGATRON_CPU_CONTRACT") != "1", reason="requires pinned Megatron")
def test_native_mixed_loss_uses_one_global_token_division():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}
    subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
                    str(Path(__file__).resolve())], env=env, check=True, timeout=180)


def _run_distributed():
    import torch
    import torch.distributed as dist
    from megatron.core.distributed.finalize_model_grads import finalize_model_grads
    from megatron.core.pipeline_parallel.schedules import forward_step_calc_loss
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.training.global_vars import set_run_config

    from qwen_sft.megatron.flash_next.objective import mixed_loss_numerator

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([0.3, -0.2, 0.5], dtype=torch.float64))
            self.config = TransformerConfig(num_layers=1, hidden_size=8, num_attention_heads=2,
                                            calculate_per_token_loss=True)

        def finish_grad_sync(self, *, force_all_reduce=None):
            dist.all_reduce(self.weight.grad)

        def scale_gradients(self, scale):
            self.weight.grad.mul_(scale)

    def counts(rank, slot):
        return (1 + rank + slot, (rank + slot) % 3,
                *(0 if (rank + slot + layer) % 3 == 0 else 1 + (rank + layer) % 3
                  for layer in range(13)))

    def local_sums(weight, rank, slot):
        c, m, *ks = counts(rank, slot)
        ce = c * (weight[0] * (rank + 1) + weight[1] - 0.2 * slot).square()
        mtp = m * (weight[1] * (slot + 1) - weight[2] + rank).square()
        kl = [k * (weight[2] * (layer + 1) / 13 + weight[0] * (rank + 1) - 0.1 * slot).square()
              for layer, k in enumerate(ks)]
        return ce, mtp, kl

    dist.init_process_group("gloo")
    try:
        rank = dist.get_rank()
        singleton_groups = [dist.new_group([owner]) for owner in range(2)]
        groups = ProcessGroupCollection(tp=singleton_groups[rank], pp=singleton_groups[rank],
                                        dp_cp=dist.group.WORLD, embd=None, pos_embd=None)
        set_run_config(SimpleNamespace(rerun_state_machine=SimpleNamespace(
            check_for_nan_in_loss=False, check_for_spiky_loss=False)))
        for ga in (1, 3):
            model = TinyModel()
            local_counts = torch.tensor([sum(counts(rank, slot)[i] for slot in range(ga))
                                         for i in range(15)], dtype=torch.int64)
            dist.all_reduce(local_counts)
            c_global, m_global, *k_global = local_counts.tolist()
            assert m_global > 0 and min(k_global) > 0
            count = torch.tensor(0, dtype=torch.int32)
            reports = []
            for slot in range(ga):
                c = counts(rank, slot)[0]
                ce, mtp, kl = local_sums(model.weight, rank, slot)
                output = mixed_loss_numerator(ce, mtp, kl, ce_tokens=c_global, mtp_tokens=m_global,
                                              kl_tokens=k_global)

                def loss_fn(value, ce=ce, c=c):
                    return value, torch.tensor(c, dtype=torch.int32), {
                        "lm loss": torch.stack((ce.detach(), ce.new_tensor(c)))}

                loss, tokens = forward_step_calc_loss(model, output, loss_fn, model.config, None, False,
                                                      ga, reports, cp_group_size=1, is_last_stage=True)
                count += tokens
                loss.backward()
            finalize_model_grads([model], count, pg_collection=groups)

            reference = TinyModel()
            sums = [local_sums(reference.weight, r, s) for r in range(2) for s in range(ga)]
            objective = sum(row[0] for row in sums) / c_global
            objective = objective + 0.1 * sum(row[1] for row in sums) / m_global
            objective = objective + 0.01 / 13 * sum(sum(row[2][i] for row in sums) / k_global[i]
                                                     for i in range(13))
            objective.backward()
            assert count.item() == c_global
            assert len(reports) == ga
            torch.testing.assert_close(model.weight.grad, reference.weight.grad, atol=1e-10, rtol=1e-7)
            report = torch.stack([row["lm loss"] for row in reports]).sum(dim=0)
            dist.all_reduce(report)
            torch.testing.assert_close(report[0] / report[1], sum(row[0].detach() for row in sums) / c_global)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    _run_distributed()
