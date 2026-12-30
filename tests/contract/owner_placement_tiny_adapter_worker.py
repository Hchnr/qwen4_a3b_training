"""Control-container WORLD4/Gloo fake-module contract; never actual Megatron."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
from datetime import timedelta

import torch
import torch.distributed as dist
from tools.experimental.flash_next_static_owner_tiny import (EXPERTS, LAYER_NAMES, TinyNoCheckpointScope,
                                                               install_tiny_static_owner)


class Dispatcher:
    def __init__(self, ep_group, ep_rank):
        self.ep_group, self.ep_rank = ep_group, ep_rank
        self.local_expert_indices = list(range(ep_rank * 8, ep_rank * 8 + 8))

    def dispatch_preprocess(self, hidden, route, probs):
        return hidden, route, probs


class UnsupportedDispatcher(Dispatcher):
    pass


class Linear(torch.nn.Module):
    def __init__(self, ep_rank, layer, offset):
        super().__init__()
        for i in range(8):
            val = ep_rank * 8 + i + layer * .25 + offset
            self.register_parameter(f'weight{i}', torch.nn.Parameter(torch.tensor([val], dtype=torch.bfloat16)))

    def get_extra_state(self):
        return torch.empty(0, dtype=torch.uint8)

    def set_extra_state(self, _state):
        raise RuntimeError('checkpoint restore is outside this fake-module probe')


def make_config():
    return SimpleNamespace(moe_token_dispatcher_type='alltoall', moe_megakernel_backend=None,
                           cuda_graph_impl='none', moe_expert_capacity_factor=None,
                           moe_expert_rank_capacity_factor=None, moe_token_dropping=False,
                           moe_router_padding_for_quantization=False, moe_training_matches_inference=False,
                           moe_single_grouped_weight=False, moe_single_grouped_bias=False,
                           add_bias_linear=False, moe_apply_probs_on_input=False,
                           fp8=None, fp4=None, num_moe_experts=16, expert_model_parallel_size=2,
                           moe_router_topk=10, params_dtype=torch.bfloat16)


def make_model(ep_group, ep_rank):
    layers = []
    for i in range(49):
        moe = SimpleNamespace(config=make_config(), token_dispatcher=Dispatcher(ep_group, ep_rank),
                              fwd_execution_map=['route', 'expert_compute', 'postprocess'],
                              num_local_experts=8,
                              experts=SimpleNamespace(linear_fc1=Linear(ep_rank, i, 0),
                                                      linear_fc2=Linear(ep_rank, i, 32)))
        layers.append(SimpleNamespace(mlp=moe))
    return SimpleNamespace(language_model=SimpleNamespace(decoder=SimpleNamespace(layers=layers[:48])),
                           mtp=SimpleNamespace(decoder=SimpleNamespace(layers=layers[48:])))


def mapping(mismatch=False):
    p = list(range(5, 16)) + list(range(5))
    layers = [[p[:8], p[8:]] for _ in LAYER_NAMES]
    if mismatch:
        layers = [[list(x) for x in group] for group in layers]
        layers[0][0][0], layers[0][1][0] = layers[0][1][0], layers[0][0][0]
    return {'format': 'offline_expert_placement_v1', 'ep_size': 2, 'experts': 16,
            'layers': list(LAYER_NAMES), 'logical_experts_by_layer_and_owner': layers}


def fake_checkpoint_guard():
    def module(*names):
        return SimpleNamespace(**{name: (lambda *_args, **_kwargs: None) for name in names})
    return TinyNoCheckpointScope(
        training=module('save_checkpoint', 'save_checkpoint_and_time', 'load_checkpoint'),
        checkpointing=module('save_checkpoint', 'load_checkpoint'),
        dcp=module('save', 'save_state_dict', 'load', 'load_state_dict'),
        dist_checkpointing=module('save', 'load'), callbacks=module('publish_completion'))


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU Gloo only')
    torch.set_num_threads(1)
    dist.init_process_group('gloo', timeout=timedelta(seconds=15))
    rank = dist.get_rank()
    try:
        # Every rank constructs groups in the same global order.
        eps = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        edps = [dist.new_group([0, 2]), dist.new_group([1, 3])]
        ep_rank = rank % 2
        ep, edp = eps[rank // 2], edps[ep_rank]
        mode = os.environ['OWNER_ADAPTER_TEST_MODE']
        if mode == 'fatal':
            dist.barrier()
            if rank == 2:
                raise RuntimeError('INJECTED_ADAPTER_RANK_2_FAILURE')
            dist.all_reduce(torch.tensor([rank]))
            raise RuntimeError('expected missing rank')
        model = make_model(ep, ep_rank)
        layers = model.language_model.decoder.layers + model.mtp.decoder.layers
        if mode == 'alias' and rank == 2:
            linear = layers[1].mlp.experts.linear_fc1
            linear.weight1 = linear.weight0
        if mode == 'bad_dispatch' and rank == 2:
            layers[1].mlp.token_dispatcher = UnsupportedDispatcher(ep, ep_rank)
        if mode == 'expert_bias' and rank == 2:
            layers[1].mlp.experts.linear_fc1.register_parameter(
                'bias0', torch.nn.Parameter(torch.tensor([1], dtype=torch.bfloat16)))
        if mode == 'extra_state' and rank == 2:
            linear = layers[1].mlp.experts.linear_fc1
            linear.get_extra_state = lambda: torch.tensor([1], dtype=torch.uint8)
        if mode == 'edp_mismatch' and rank == 2:
            with torch.no_grad():
                layers[0].mlp.experts.linear_fc1.weight0.add_(1)
        before = [[p.detach().clone() for linear in (x.mlp.experts.linear_fc1, x.mlp.experts.linear_fc2)
                   for p in linear.parameters()] for x in layers]
        ids = [[id(p) for linear in (x.mlp.experts.linear_fc1, x.mlp.experts.linear_fc2)
                for p in linear.parameters()] for x in layers]
        doc = mapping(mismatch=mode == 'mismatch' and rank == 3)
        guard = fake_checkpoint_guard()
        guard.__enter__()
        for target, name in guard.targets:
            try:
                getattr(target, name)()
            except RuntimeError as exc:
                assert 'forbids checkpoint' in str(exc)
            else:
                raise RuntimeError(f'checkpoint guard failed: {name}')
        try:
            result = install_tiny_static_owner(model, doc, ep_group=ep, edp_group=edp,
                                               dispatcher_type=Dispatcher,
                                               checkpoint_guard=None if mode == 'unguarded' and rank == 2 else guard,
                                               no_save=not (mode == 'nosave' and rank == 2),
                                               fresh_no_optimizer=True)
        except RuntimeError as exc:
            if (mode not in ('nosave', 'unguarded', 'mismatch', 'alias', 'bad_dispatch', 'edp_mismatch', 'expert_bias', 'extra_state')
                    or 'preflight' not in str(exc) and 'metadata' not in str(exc)):
                raise
            for layer, old in zip(layers, before, strict=True):
                now = [p for linear in (layer.mlp.experts.linear_fc1, layer.mlp.experts.linear_fc2)
                       for p in linear.parameters()]
                assert all(torch.equal(p, v) for p, v in zip(now, old, strict=True))
                assert 'dispatch_preprocess' not in vars(layer.mlp.token_dispatcher)
            status = 'REJECTED_UNMUTATED'
        else:
            if mode != 'normal':
                raise RuntimeError('invalid preflight unexpectedly accepted')
            assert result.layers == 49 and result.expert_tensors == 784 and result.ep_rank == ep_rank
            p = list(range(5, 16)) + list(range(5))
            for i, layer in enumerate(layers):
                now = [v for linear in (layer.mlp.experts.linear_fc1, layer.mlp.experts.linear_fc2)
                       for v in linear.parameters()]
                assert [id(v) for v in now] == ids[i]
                expected = [torch.tensor([p[ep_rank * 8 + local] + i * .25 + offset], dtype=torch.bfloat16)
                            for offset in (0, 32) for local in range(8)]
                assert all(torch.equal(v, e) for v, e in zip(now, expected, strict=True))
            # The router output stays logical; index_select's adjoint returns
            # probability gradients to the original logical columns.
            dispatcher = layers[-1].mlp.token_dispatcher
            probabilities = torch.arange(EXPERTS, dtype=torch.float32).view(1, -1).requires_grad_()
            routing = torch.zeros((1, EXPERTS), dtype=torch.bool)
            routing[:, :10] = True
            _, physical_routing, physical_probs = dispatcher.dispatch_preprocess(torch.zeros((1, 1)), routing, probabilities)
            assert torch.equal(physical_routing, routing[:, p])
            assert torch.equal(physical_probs, probabilities[:, p])
            coefficients = torch.arange(EXPERTS, dtype=torch.float32).view(1, -1)
            (physical_probs * coefficients).sum().backward()
            expected_gradient = torch.empty_like(coefficients)
            expected_gradient[:, p] = coefficients
            assert torch.equal(probabilities.grad, expected_gradient)
            status = 'PASS'
        guard.__exit__(None, None, None)
        for target, name in guard.targets:
            assert getattr(target, name)() is None
        if mode == 'normal':
            try:
                dispatcher.dispatch_preprocess(torch.zeros((1, 1)), routing, probabilities)
            except RuntimeError as exc:
                assert 'checkpoint guard is not active' in str(exc)
            else:
                raise RuntimeError('unguarded dispatch unexpectedly accepted')
        dist.barrier()
        (Path(os.environ['OWNER_ADAPTER_TEST_OUTPUT']) / f'rank{rank}.json').write_text(
            json.dumps({'rank': rank, 'mode': mode, 'status': status}) + '\n')
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
