"""CPU-only real FSDP2/Gloo GA4 scheduling probe; not the Qwen implementation.

Run: python -m torch.distributed.run --standalone --nproc-per-node=2 \
  tools/vision_overlap_cpu/gloo_schedule.py
Each trial uses independent identically seeded parameters. No GPU is touched.
"""
import json
import os
import traceback

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import fully_shard
from torch.utils.checkpoint import checkpoint


class Vision(nn.Module):
    def __init__(self, stochastic, use_checkpoint):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.linear = nn.Linear(8, 8, bias=False)
        self.stochastic = stochastic
        self.randoms = {}

    def forward(self, x, mb):
        if self.use_checkpoint:
            return checkpoint(self.body, x, mb, use_reentrant=True, preserve_rng_state=True)
        return self.body(x, mb)

    def body(self, x, mb):
        if self.stochastic:
            noise = torch.rand_like(x)
            self.randoms.setdefault(mb, []).append(noise.detach().clone())
            x = x * noise
        return self.linear(x)


class Root(nn.Module):
    """Root entry marks one logical model forward; visual owner is called separately."""
    def __init__(self, vision, stochastic):
        super().__init__()
        self.vision = vision
        self.stochastic = stochastic
        self.index = 0
        self.last_final = None
        self.randoms = {}
        self.register_forward_pre_hook(self.set_sync)

    def set_sync(self, model, args):
        self.index = (self.index + 1) % 4
        final = self.index == 0
        self.last_final = final
        self.vision.set_requires_gradient_sync(final, recurse=False)
        self.vision.set_reshard_after_backward(final, recurse=False)

    def forward(self, x, mb):
        return self.vision(x, mb)

    def language(self, y, mb):
        if self.stochastic:
            noise = torch.rand_like(y)
            self.randoms[mb] = noise.detach().clone()
            y = y * noise
        return (y.square() * (mb + 1)).sum()


def run_trial(schedule, stochastic, use_checkpoint, rank):
    torch.manual_seed(121)
    vision = Vision(stochastic, use_checkpoint)
    fully_shard(vision)
    vision.set_reshard_after_forward(False, recurse=False)
    root = Root(vision, stochastic)
    optim = torch.optim.SGD(vision.parameters(), lr=0.01)
    original_rs = dist.reduce_scatter_tensor
    events = []
    phases = []

    def counted_rs(*args, **kwargs):
        events.append({'at': phases[-1], 'logical_final': root.last_final})
        return original_rs(*args, **kwargs)

    dist.reduce_scatter_tensor = counted_rs
    results = []
    try:
        for step in range(2):
            optim.zero_grad(set_to_none=True)
            vision.randoms.clear()
            root.randoms.clear()
            outputs = {}
            losses = {}
            counts_before = len(events)
            grads = []
            masks = {}
            # Inputs differ by rank and microbatch without consuming global RNG.
            def forward(i):
                phases.append(f's{step}:V{i}')
                x = torch.full((2, 8), float(1 + rank + step + i) / 8, requires_grad=True)
                outputs[i] = root(x, i)
                masks[f'F{i}'] = root.last_final
            def lang(i):
                phases.append(f's{step}:L{i}')
                losses[i] = root.language(outputs[i], i)
            def backward(i):
                phases.append(f's{step}:B{i}')
                masks[f'B{i}'] = root.last_final
                losses[i].backward()
                local = vision.linear.weight.grad
                grads.append(None if local is None else (local.to_local() if hasattr(local, 'to_local') else local).detach().clone().flatten().tolist())
            if schedule == 'baseline':
                for i in range(4):
                    forward(i); lang(i); backward(i)
            elif schedule == 'lookahead':
                forward(0); lang(0)
                for i in range(3):
                    forward(i + 1); backward(i); lang(i + 1)
                backward(3)
            elif schedule == 'lookahead_before_language':
                forward(0)
                for i in range(3):
                    forward(i + 1); lang(i); backward(i)
                lang(3); backward(3)
            elif schedule == 'lookahead_safe_flag':
                # Deliberately serial CPU simulation of rebinding before each
                # backward; concurrent forward would race this global flag.
                forward(0); lang(0)
                for i in range(3):
                    forward(i + 1)
                    root.vision.set_requires_gradient_sync(False, recurse=False)
                    root.vision.set_reshard_after_backward(False, recurse=False)
                    root.last_final = False
                    backward(i); lang(i + 1)
                root.vision.set_requires_gradient_sync(True, recurse=False)
                root.vision.set_reshard_after_backward(True, recurse=False)
                root.last_final = True
                backward(3)
            else:
                raise ValueError(schedule)
            local_grad = vision.linear.weight.grad.to_local().detach().clone()
            before = vision.linear.weight.to_local().detach().clone()
            # _version is observed diagnostic state, not an FSDP lifecycle proof.
            version_before = vision.linear.weight._version
            optim.step()
            version_after = vision.linear.weight._version
            after = vision.linear.weight.to_local().detach().clone()
            results.append({'step': step, 'rs': events[counts_before:], 'flags': masks,
                            'intermediate_grad': grads, 'grad': local_grad.flatten().tolist(),
                            'before': before.flatten().tolist(), 'after': after.flatten().tolist(),
                            'version_before': version_before, 'version_after': version_after,
                            'vision_random': {str(i): [x.flatten().tolist() for x in v] for i,v in vision.randoms.items()},
                            'language_random': {str(i): v.flatten().tolist() for i,v in root.randoms.items()},
                            'rng_state': torch.get_rng_state().tolist()})
    finally:
        dist.reduce_scatter_tensor = original_rs
    return results


def main():
    dist.init_process_group('gloo')
    rank = dist.get_rank()
    local = {}
    for stochastic in (False, True):
        for use_checkpoint in (False, True):
            for schedule in ('baseline', 'lookahead', 'lookahead_safe_flag', 'lookahead_before_language'):
                label = f'{schedule}_{"random" if stochastic else "deterministic"}_ckpt{int(use_checkpoint)}'
                try:
                    local[label] = {'result': run_trial(schedule, stochastic, use_checkpoint, rank)}
                except Exception as exc:
                    local[label] = {'error': repr(exc), 'traceback': traceback.format_exc()}
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, local)
    if rank == 0:
        print(json.dumps({'torch_version': torch.__version__, 'world_size': dist.get_world_size(),
                          'backend': 'gloo', 'rank_results': gathered}, indent=2))
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
