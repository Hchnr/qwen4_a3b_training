"""One-process TP1 CPU/Gloo native Megatron CE and replay-marker contract.

Not a CUDA, FSDP, Megatron RNG-tracker, performance, or full-model test.
Run with the pinned Megatron checkout and a working Transformer Engine import.
"""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F
from megatron.core.activation_policy.recompute.checkpointing import is_activation_recomputing
from megatron.core.ops.loss.cross_entropy import vocab_parallel_cross_entropy

from qwen_sft.megatron.flash_next.chunked_ce import chunked_native_ce
from qwen_sft.megatron.flash_next.head_checkpoint import checkpoint_native_head


class Language(torch.nn.Module):
    def __init__(self, initial):
        super().__init__()
        self.weight = torch.nn.Parameter(initial.clone())
        self.config = SimpleNamespace(tensor_model_parallel_size=1)

    @staticmethod
    def compute_language_model_loss(labels, logits):
        return vocab_parallel_cross_entropy(logits, labels.transpose(0, 1).contiguous(),
                                           tp_group=dist.group.WORLD).transpose(0, 1).contiguous()


def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix='head-checkpoint-gloo-', dir='/tmp') as tmp:
        dist.init_process_group('gloo', init_method=f'file://{Path(tmp) / "rendezvous"}', rank=0, world_size=1)
        try:
            torch.manual_seed(1080)
            initial = torch.randn(31, 8, dtype=torch.bfloat16)
            main_hidden = torch.randn(12, 1, 8, dtype=torch.bfloat16)
            mtp_hidden = torch.randn(12, 1, 8, dtype=torch.bfloat16)
            labels = torch.randint(0, 31, (1, 12))
            mtp_labels = torch.roll(labels, -1, 1)
            main_mask = torch.tensor([[0., 1., 1., 0., .2, 1., 0., .3, 1., 0., 1., 0.]])
            mtp_mask = torch.tensor([[1., 1., 0., .2, 1., 0., .3, 1., 0., 1., 0., 0.]])
            outcomes = []
            for mode in ('baseline', 'checkpoint'):
                language = Language(initial)
                main_input = main_hidden.clone().requires_grad_()
                mtp_input = mtp_hidden.clone().requires_grad_()
                optimizer = torch.optim.AdamW(language.parameters(), lr=.001)
                observed_replay = []

                def project(model, hidden, _weight, _gather):
                    observed_replay.append(bool(is_activation_recomputing()))
                    return F.linear(hidden, model.weight)

                if mode == 'baseline':
                    main_loss = chunked_native_ce(language, labels, project(language, main_input, None, None), 3)
                    mtp_loss = chunked_native_ce(language, mtp_labels, project(language, mtp_input, None, None), 3)
                else:
                    main_loss, main_events = checkpoint_native_head(language, main_input, labels, 3,
                                                                    project_logits=project)
                    mtp_loss, mtp_events = checkpoint_native_head(language, mtp_input, mtp_labels, 3,
                                                                  project_logits=project)
                total = (main_loss * main_mask).sum() + .1 * (mtp_loss * mtp_mask).sum()
                total.backward()
                grads = [main_input.grad.detach().clone(), mtp_input.grad.detach().clone(),
                         language.weight.grad.detach().clone()]
                optimizer.step()
                outcomes.append((main_loss.detach(), mtp_loss.detach(), total.detach(), *grads,
                                 language.weight.detach().clone(), observed_replay))
                if mode == 'checkpoint':
                    assert [event['phase'] for event in main_events] == ['forward', 'recompute']
                    assert [event['phase'] for event in mtp_events] == ['forward', 'recompute']
                    assert [event['mcore_recompute'] for event in main_events] == [False, True]
                    assert [event['mcore_recompute'] for event in mtp_events] == [False, True]
                    assert observed_replay == [False, False, True, True]
                else:
                    assert observed_replay == [False, False]
            for original, candidate in zip(outcomes[0][:-1], outcomes[1][:-1], strict=True):
                torch.testing.assert_close(original, candidate, rtol=0, atol=0)
            print(json.dumps({'status': 'PASS', 'world_size': 1, 'backend': 'gloo',
                              'scope': 'CPU native Megatron CE, shared head, first-order gradients and Adam update',
                              'excludes': ['CUDA', 'Megatron FSDP v2', 'model RNG tracker', 'MFU']}))
        finally:
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
