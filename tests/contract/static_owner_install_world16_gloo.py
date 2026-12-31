"""49-layer fake-module WORLD16 install contract. Not real TE/FSDP or MFU."""
from datetime import timedelta
import copy
import os
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from qwen_sft.megatron.flash_next.memory_diagnostic import _no_checkpoint
from tools.experimental import flash_next_static_owner_ep8 as adapter


def encoded(logical, layer, kind):
    return torch.tensor([logical // 64, logical % 64, layer, kind], dtype=torch.bfloat16)


class Linear(torch.nn.Module):
    def __init__(self, ep_rank, layer, kind):
        super().__init__()
        for index in range(64):
            self.register_parameter(f'weight{index}', torch.nn.Parameter(encoded(ep_rank * 64 + index, layer, kind)))

    def get_extra_state(self):
        return torch.empty(0, dtype=torch.uint8)


class Dispatcher:
    def __init__(self, ep, ep_rank):
        self.ep_group, self.ep_rank = ep, ep_rank
        self.local_expert_indices = list(range(ep_rank * 64, ep_rank * 64 + 64))

    def dispatch_preprocess(self, hidden, routing, probs):
        return hidden, routing, probs


def config():
    return SimpleNamespace(moe_token_dispatcher_type='alltoall', moe_megakernel_backend=None,
        cuda_graph_impl='none', moe_expert_capacity_factor=None, moe_expert_rank_capacity_factor=None,
        moe_token_dropping=False, moe_router_padding_for_quantization=False, moe_training_matches_inference=False,
        moe_single_grouped_weight=False, moe_single_grouped_bias=False, add_bias_linear=False,
        moe_apply_probs_on_input=False, fp8=None, fp4=None, num_moe_experts=512,
        expert_model_parallel_size=8, moe_router_topk=10, params_dtype=torch.bfloat16)


def make_model(ep, ep_rank):
    layers = []
    for layer in range(49):
        moe = SimpleNamespace(config=config(), token_dispatcher=Dispatcher(ep, ep_rank),
            fwd_execution_map=['route', 'expert_compute', 'postprocess'], num_local_experts=64,
            experts=SimpleNamespace(linear_fc1=Linear(ep_rank, layer, 1),
                                    linear_fc2=Linear(ep_rank, layer, 2)))
        layers.append(SimpleNamespace(mlp=moe))
    return SimpleNamespace(language_model=SimpleNamespace(decoder=SimpleNamespace(layers=layers[:48])),
                           mtp=SimpleNamespace(decoder=SimpleNamespace(layers=layers[48:])))


def fake_guard():
    training = SimpleNamespace(**{name: _no_checkpoint for name in ('save_checkpoint',
        'save_checkpoint_and_time', 'save_grads', 'save_activations', 'save_tokens_per_expert', 'save_dgrads',
        'load_checkpoint')})
    callback = SimpleNamespace(_no_save_research_bridge=SimpleNamespace(active=True))
    return adapter.ResearchNoSaveGuard(callback=callback, training=training,
        dcp=SimpleNamespace(save=_no_checkpoint, save_state_dict=_no_checkpoint,
                            load=_no_checkpoint, load_state_dict=_no_checkpoint),
        callbacks_module=SimpleNamespace(publish_completion=_no_checkpoint),
        checkpointing=SimpleNamespace(load_checkpoint=_no_checkpoint),
        dist_checkpointing=SimpleNamespace(load=_no_checkpoint))


def worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://' + rendezvous, rank=rank, world_size=16,
                            timeout=timedelta(seconds=120))
    try:
        eps = [dist.new_group(list(range(i * 8, (i + 1) * 8))) for i in range(2)]
        edps = [dist.new_group([i, i + 8]) for i in range(8)]
        ep_rank = rank % 8
        model = make_model(eps[rank // 8], ep_rank)
        order = list(range(512))
        random.Random(31).shuffle(order)
        document = {'format': 'offline_expert_placement_v1', 'experts': 512, 'ep_size': 8,
            'layers': list(adapter.LAYER_NAMES),
            'logical_experts_by_layer_and_owner': [[order[i * 64:(i + 1) * 64] for i in range(8)]
                                                    for _ in range(49)]}
        guard = fake_guard()
        layers = model.language_model.decoder.layers + model.mtp.decoder.layers
        before_ids = [[id(value) for linear in (layer.mlp.experts.linear_fc1, layer.mlp.experts.linear_fc2)
                       for value in linear.parameters()] for layer in layers]
        # A divergent placement must reject all WORLD ranks before mutation.
        divergent = copy.deepcopy(document)
        if rank == 3:
            owners = divergent['logical_experts_by_layer_and_owner'][0]
            owners[0][0], owners[1][0] = owners[1][0], owners[0][0]
        try:
            adapter.install_static_owner(model, divergent, ep_group=eps[rank // 8],
                edp_group=edps[ep_rank], dispatcher_type=Dispatcher, checkpoint_guard=guard,
                no_save=True, fresh_no_optimizer=True)
        except RuntimeError as exc:
            assert 'metadata mismatch' in str(exc)
        else:
            raise AssertionError('divergent WORLD mapping accepted')
        assert not hasattr(model, '_static_owner_ep8_installed')
        assert torch.equal(layers[0].mlp.experts.linear_fc1.weight0, encoded(ep_rank * 64, 0, 1))
        # EDP divergence must also reject before moving any expert.
        if rank == 8:
            with torch.no_grad():
                layers[0].mlp.experts.linear_fc1.weight0.add_(1)
        try:
            adapter.install_static_owner(model, document, ep_group=eps[rank // 8],
                edp_group=edps[ep_rank], dispatcher_type=Dispatcher, checkpoint_guard=guard,
                no_save=True, fresh_no_optimizer=True)
        except RuntimeError as exc:
            assert 'replica preflight mismatch' in str(exc)
        else:
            raise AssertionError('EDP replica mismatch accepted')
        assert not hasattr(model, '_static_owner_ep8_installed')
        expected_first = encoded(ep_rank * 64, 0, 1) + (1 if rank == 8 else 0)
        assert torch.equal(layers[0].mlp.experts.linear_fc1.weight0, expected_first)
        if rank == 8:
            with torch.no_grad():
                layers[0].mlp.experts.linear_fc1.weight0.copy_(encoded(0, 0, 1))
        result = adapter.install_static_owner(model, document, ep_group=eps[rank // 8],
            edp_group=edps[ep_rank], dispatcher_type=Dispatcher, checkpoint_guard=guard,
            no_save=True, fresh_no_optimizer=True)
        assert result.layers == 49 and result.expert_tensors == 49 * 2 * 64
        model._static_owner_ep8_binding.require_active()
        for layer_number, layer in enumerate(layers):
            linears = (layer.mlp.experts.linear_fc1, layer.mlp.experts.linear_fc2)
            after = [value for linear in linears for value in linear.parameters()]
            assert before_ids[layer_number] == [id(value) for value in after]
            for kind, linear in enumerate(linears, 1):
                for slot, value in enumerate(linear.parameters()):
                    assert torch.equal(value, encoded(order[ep_rank * 64 + slot], layer_number, kind))
        dispatcher = layers[-1].mlp.token_dispatcher
        probabilities = torch.randn(2, 512, requires_grad=True)
        selected = torch.topk(probabilities.detach(), 10, dim=1).indices
        logical = torch.zeros((2, 512), dtype=torch.bool).scatter_(1, selected, True)
        _, physical, mapped = dispatcher.dispatch_preprocess(torch.zeros(2, 1), logical, probabilities)
        assert torch.equal(physical, logical[:, order])
        assert torch.equal(physical.sum(dim=1), torch.tensor([10, 10]))
        weights = torch.arange(512).float().expand_as(mapped)
        (mapped * weights).sum().backward()
        expected = torch.empty_like(weights)
        expected[:, order] = weights
        assert torch.equal(probabilities.grad, expected)
        original = dispatcher.dispatch_preprocess
        dispatcher.dispatch_preprocess = lambda *args: args
        try:
            model._static_owner_ep8_binding.require_active()
        except RuntimeError:
            pass
        else:
            raise AssertionError('dispatcher drift was not rejected')
        dispatcher.dispatch_preprocess = original
        model._static_owner_ep8_binding.require_active()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU only')
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix='owner-install-world16-gloo-') as directory:
        mp.start_processes(worker, args=(str(Path(directory) / 'store'),), nprocs=16,
                           join=True, start_method='fork')
    print('49-layer WORLD16 EP8 EDP2 fake install PASS', flush=True)


if __name__ == '__main__':
    main()
