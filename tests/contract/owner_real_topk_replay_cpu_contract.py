"""CPU-only pinned Megatron Top-10 RECORD/REPLAY contract; no model or MFU."""
import json
import os
from pathlib import Path
import sys

import torch
from megatron.core.transformer.moe.moe_utils import topk_routing_with_score_function
from megatron.core.transformer.moe.router_replay import RouterReplay, RouterReplayAction
from tools.experimental.flash_next_logical_route_replay import capture_real_topk, replay_topk


def main():
    if os.environ.get('OWNER_REPLAY_CPU_ONLY') != '1' or torch.cuda.is_initialized():
        raise RuntimeError('CPU-only synthetic replay opt-in required')
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(20261231)
    base = torch.randn((64, 16), generator=generator, dtype=torch.float32)
    upstream = torch.randn((64, 16), generator=generator, dtype=torch.float32)
    direct, record, replay = (base.clone().requires_grad_() for _ in range(3))
    options = {'topk': 10, 'use_pre_softmax': False, 'score_function': 'softmax',
               'fused': False, 'dense_output': False}
    original_registry = list(RouterReplay.global_router_replay_instances)
    native_record = RouterReplay()
    native_replay = RouterReplay()
    try:
        p0, mask0 = topk_routing_with_score_function(direct, **options)
        native_record.set_router_replay_action(RouterReplayAction.RECORD)
        p1, mask1 = topk_routing_with_score_function(record, router_replay=native_record, **options)
        def topk(scores, k, num_groups=None, group_topk=None):
            if num_groups is not None or group_topk is not None:
                raise ValueError('group-limited routing is outside this contract')
            return torch.topk(scores, k, dim=1, sorted=True)
        selected, fixture = capture_real_topk(record, compute_topk=topk,
                                               replay_class=RouterReplay, action_enum=RouterReplayAction)
        if not torch.equal(native_record.get_recorded_indices(), fixture.indices):
            raise RuntimeError('native router recorded different ordered Top-10')
        selected_replay, indices = replay_topk(replay, fixture, replay_class=RouterReplay,
                                               action_enum=RouterReplayAction, require_anchor_scores=True)
        if not torch.equal(selected.detach(), selected_replay.detach()) or not torch.equal(indices, fixture.indices):
            raise RuntimeError('helper replay changed selected logits or ordered indices')
        native_replay.set_target_indices(fixture.indices)
        native_replay.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
        p2, mask2 = topk_routing_with_score_function(replay, router_replay=native_replay, **options)
        if not (torch.equal(mask0, mask1) and torch.equal(mask0, mask2)
                and torch.equal(p0, p1) and torch.equal(p0, p2)
                and bool((mask0.sum(dim=1) == 10).all())):
            raise RuntimeError('native direct/record/replay router outputs differ')
        grads = [torch.autograd.grad((p * upstream).sum(), x)[0]
                 for p, x in ((p0, direct), (p1, record), (p2, replay))]
        if not torch.equal(grads[0], grads[1]) or not torch.equal(grads[0], grads[2]):
            raise RuntimeError('native router logits gradients differ')
        if torch.cuda.is_initialized():
            raise RuntimeError('CPU contract unexpectedly initialized CUDA')
    finally:
        for obj in (native_record, native_replay):
            RouterReplay.global_router_replay_instances.remove(obj)
        if RouterReplay.global_router_replay_instances != original_registry:
            raise RuntimeError('router registry was not restored')
    print(json.dumps({'status': 'PASS', 'scope': 'pinned Megatron router only; no MoE/EP/MFSDP or MFU',
                      'tokens': 64, 'experts': 16, 'topk': 10,
                      'score_function': 'softmax after topk', 'mask_exact': True,
                      'scores_exact': True, 'logits_gradient_exact': True}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
