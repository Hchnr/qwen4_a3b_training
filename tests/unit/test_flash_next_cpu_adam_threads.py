"""CPU-only numerical guard for the GA4 diagnostic OMP thread experiment."""
import torch

from qwen_sft.megatron.flash_next.bucketed_cpu_adamw import BucketedCPUShardAdamW


class Shard(torch.nn.Parameter):
    @property
    def grad(self):
        return getattr(self, '_fsdp_grad', None)

    @grad.setter
    def grad(self, value):
        self._fsdp_grad = value


def run(threads):
    torch.set_num_threads(threads)
    assert torch.get_num_threads() == threads
    params = [Shard(((torch.arange(n, dtype=torch.int32) % 257).float() / 512).bfloat16())
              for n in (65539, 65543, 98317)]
    optimizer = BucketedCPUShardAdamW(params, lr=1e-4, weight_decay=.1, betas=(.9, .95),
                                      eps=1e-8, bucket_bytes=4 * 100000, pageable_master=True)
    states = []
    for step in range(3):
        for i, p in enumerate(params):
            p.grad = None if step == 1 and i == 1 else (
                (torch.arange(p.numel(), dtype=torch.int32) % 127).float() / 1024 + (i + step) / 128)
        optimizer.step()
        states.append([(p.detach().clone(), {key: optimizer.state[p][key].clone()
                         for key in ('master_param', 'step', 'exp_avg', 'exp_avg_sq')})
                       for p in params])
    return states


def test_two_and_eight_threads_match_all_parameters_and_adam_states(monkeypatch):
    # Exercise identical arithmetic without enabling the guarded experiment.
    monkeypatch.delenv('QWEN_FLASH_DIAGNOSTIC_OMP_THREADS', raising=False)
    previous = torch.get_num_threads()
    try:
        reference, candidate = run(2), run(8)
        for left_step, right_step in zip(reference, candidate, strict=True):
            for (left_param, left_state), (right_param, right_state) in zip(left_step, right_step, strict=True):
                assert torch.equal(left_param, right_param)
                for name in left_state:
                    assert torch.equal(left_state[name], right_state[name]), name
    finally:
        torch.set_num_threads(previous)
