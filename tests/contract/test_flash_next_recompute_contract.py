"""CPU replay contract; CUDA RNG and real MFSDP still require GPU testing."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip('megatron.core.transformer.transformer_layer')
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.distributed.fsdp.fsdp_unit_collector import FsdpUnitCollector
from megatron.core.tensor_parallel import random as tp_random
from megatron.core.activation_policy.recompute.checkpointing import is_activation_recomputing

from qwen_sft.megatron.flash_next.mtp_decoder import MTPAdapter, MTPDecoder
from qwen_sft.megatron.flash_next.qsa_stack import run_layers_with_qsa
from qwen_sft.megatron.flash_next.recompute import enable_flash_next_recompute


class ProxyLayer(TransformerLayer):
    def __init__(self, *, qsa=False, ple=False):
        nn.Module.__init__(self)
        self.weight = nn.Parameter(torch.tensor(0.9))
        self.qsa = qsa
        self.per_layer_embedding = nn.Identity() if ple else None
        self.is_moe_layer = False
        self.config = SimpleNamespace(recompute_granularity=None, cuda_graph_impl='none')
    def forward(self, hidden, **kwargs):
        # Replay must draw exactly the same randomness as the first forward.
        factor = torch.rand_like(hidden) + 0.5
        out = hidden * self.weight * factor
        if self.qsa:
            return out, (hidden * self.weight - 0.2).square().mean()
        return out, None


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.7))
    def forward(self, hidden, emb):
        return hidden + self.weight * emb


class Mixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.1))
    def forward(self, hidden):
        return self.weight * hidden


def make_model():
    model = nn.Module()
    model.language_model = nn.Module()
    language = model.language_model
    language.config = SimpleNamespace(pipeline_model_parallel_size=1, context_parallel_size=1,
                                      tensor_model_parallel_size=1, overlap_moe_expert_parallel_comm=False,
                                      fp8=None, fp4=None, recompute_granularity=None)
    language.pg_collection = SimpleNamespace(tp=object())
    language.decoder = nn.Module()
    language.decoder.config = SimpleNamespace(recompute_granularity=None)
    language.decoder.layers = nn.ModuleList([ProxyLayer(qsa=True), ProxyLayer(ple=True), ProxyLayer(qsa=True)])
    language.flash_qsa_layer_indices = (0, 2)
    model.mtp = MTPAdapter(Fusion(), MTPDecoder(ProxyLayer(qsa=True), Mixer(), qsa_auxiliary=True))
    model.vision_model = nn.Module()
    model.vision_model.decoder = nn.Module()
    model.vision_model.decoder.config = SimpleNamespace(recompute_granularity=None)
    return model


def run(model, x):
    lang = model.language_model
    hidden, losses = run_layers_with_qsa(
        lang.decoder.layers, x, qsa_layer_indices=lang.flash_qsa_layer_indices,
        attention_mask=None, rotary_pos_emb=None, packed_seq_params=object(), segment_lengths=(4,),
        checkpoint_indices=getattr(lang, 'flash_checkpoint_indices', ()),
        checkpoint_fn=getattr(lang, 'flash_checkpoint_fn', None),
        non_recomputable_indices=getattr(lang, 'flash_non_recomputable_indices', (1,)))
    mtp_out, mtp_kl = model.mtp(hidden, x, segment_lengths=(4,))
    return hidden, losses, mtp_out, mtp_kl


@pytest.mark.parametrize('eager', [(), (0,), (2,)])
def test_native_checkpoint_replays_rng_and_runs_layer_hooks(monkeypatch, eager):
    # No CUDA on the test host. Patch only the RNG transport to a CPU analogue;
    # precision_aware_checkpoint and CheckpointFunction remain the pinned code.
    monkeypatch.setattr(tp_random, '_get_all_rng_states', lambda: (torch.get_rng_state(), None, {}))
    monkeypatch.setattr(tp_random, '_set_all_rng_states', lambda cpu, cuda, states: torch.set_rng_state(cpu))
    monkeypatch.setattr(tp_random, '_fork_rng', lambda: torch.random.fork_rng(devices=[]))
    model = make_model()
    layers = list(model.language_model.decoder.layers) + [model.mtp.decoder.layers[0]]
    units = FsdpUnitCollector().collect(model)
    assert all(layer in units for layer in layers)
    assert model.mtp.fusion not in units and model.mtp.decoder.final_norm not in units
    original_decoder_config = model.language_model.decoder.config
    original_vision_config = model.vision_model.decoder.config
    x = torch.randn(4, 1, 4, requires_grad=True)
    torch.manual_seed(193)
    output = run(model, x)
    (output[0].square().sum() + sum(output[1]) + output[2].square().sum() + output[3]).backward()
    expected = [x.grad.detach().clone()] + [p.grad.detach().clone() for p in model.parameters()]
    for p in model.parameters(): p.grad = None
    x.grad = None
    events = [[] for _ in layers]
    hooks = [layer.register_forward_pre_hook(lambda m, a, bucket=bucket: bucket.append(
        (torch.is_grad_enabled(), is_activation_recomputing()))) for layer, bucket in zip(layers, events)]
    enable_flash_next_recompute([model], eager_layer_indices=eager)
    assert model.language_model.flash_checkpoint_indices == tuple(i for i in (0, 2) if i not in eager)
    assert model.language_model.flash_non_recomputable_indices == (1,)
    assert model.language_model.decoder.config is not original_decoder_config
    assert model.vision_model.decoder.config is not original_vision_config
    assert original_decoder_config.recompute_granularity is None
    assert original_vision_config.recompute_granularity is None
    assert model.vision_model.decoder.config.recompute_granularity == 'full'
    torch.manual_seed(193)
    output2 = run(model, x)
    (output2[0].square().sum() + sum(output2[1]) + output2[2].square().sum() + output2[3]).backward()
    actual = [x.grad] + [p.grad for p in model.parameters()]
    for a, b in zip(expected, actual, strict=True): torch.testing.assert_close(a, b)
    assert events[0] == ([(True, False)] if 0 in eager else [(False, False), (True, True)])
    assert events[1] == [(True, False)]
    assert events[2] == ([(True, False)] if 2 in eager else [(False, False), (True, True)])
    assert events[3] == [(False, False), (True, True)]
    for hook in hooks: hook.remove()


def test_recompute_rejects_unsafe_topology_and_missing_mtp():
    model = make_model()
    model.language_model.config.overlap_moe_expert_parallel_comm = True
    with pytest.raises(ValueError, match='without EP overlap'):
        enable_flash_next_recompute([model])
    model.language_model.config.overlap_moe_expert_parallel_comm = False
    model.mtp.decoder.qsa_auxiliary = False
    with pytest.raises(ValueError, match='MTP replay'):
        enable_flash_next_recompute([model])


@pytest.mark.parametrize('selection', [None, 0, (True,), (-1,), (3,), (1,), (0, 2)])
def test_single_eager_validation_precedes_model_mutation(selection):
    model = make_model()
    decoder_config = model.language_model.decoder.config
    vision_config = model.vision_model.decoder.config
    with pytest.raises(ValueError, match='single eager layer'):
        enable_flash_next_recompute([model], eager_layer_indices=selection)
    assert model.language_model.decoder.config is decoder_config
    assert model.vision_model.decoder.config is vision_config
    assert not hasattr(model.language_model, 'flash_checkpoint_indices')
