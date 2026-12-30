"""CPU semantic contracts only; these are not MFSDP or GPU validation."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, expectedFailure, main
from unittest.mock import patch
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from qwen_sft.megatron.flash_next import selective_moe_experiment as exp
from qwen_sft.megatron.flash_next.qsa_stack import run_layers_with_qsa


class TinyMoE(nn.Module):
    """Synthetic 12 experts, deterministic real Top-10 selection."""
    def __init__(self):
        super().__init__()
        self.expert_weights = nn.Parameter(torch.linspace(.4, 1.5, 12))
        self.router_weights = nn.Parameter(torch.linspace(-1., 1., 12))
        self.config = SimpleNamespace(recompute_granularity='full', recompute_modules=None,
                                      cuda_graph_impl=None, fp8=None, fp4=None)
        self.moe_layer_recompute = False
        self.shared_experts_recompute = False
        self.calls = []

    def _body(self, x):
        self.calls.append(torch.is_grad_enabled())
        # Independent per-position scores and 10 distinct expert choices.
        scores = x.unsqueeze(-1) * self.router_weights
        selected = scores.topk(10, dim=-1)
        weights = (self.expert_weights[selected.indices] * selected.values.softmax(dim=-1)).sum(dim=-1)
        return x * weights

    def forward(self, x):
        if self.training and self.moe_layer_recompute and torch.is_grad_enabled():
            return checkpoint(self._body, x, use_reentrant=True, preserve_rng_state=True)
        return self._body(x)


class TinyLayer(nn.Module):
    def __init__(self, index):
        super().__init__()
        self.index = index
        self.qsa = index in (0, 3)
        self.per_layer_embedding = nn.Identity() if index == 1 else None
        self.is_moe_layer = True
        self.mlp = TinyMoE()
        self.attention_scale = nn.Parameter(torch.tensor(.7 + index / 10))

    def forward(self, x, **_kwargs):
        attention = x * self.attention_scale * (torch.rand_like(x) + .5)
        result = attention + self.mlp(attention)
        if self.qsa:
            return result, (attention - .1).square().mean()
        return result, None


def make_model():
    model = nn.Module()
    model.vision_model = nn.Module()
    model.vision_model.projection = nn.Linear(6, 6, bias=False)
    model.vision_model.decoder = nn.Module()
    model.vision_model.decoder.config = SimpleNamespace(recompute_granularity='full')
    model.mtp = nn.Module()
    model.mtp.head = nn.Linear(6, 6, bias=False)
    model.mtp.decoder = nn.Module()
    model.mtp.decoder.qsa_auxiliary = True
    model.mtp.decoder.flash_checkpoint_fn = lambda fn, x: checkpoint(fn, x, use_reentrant=True, preserve_rng_state=True)
    model.language_model = nn.Module()
    language = model.language_model
    language.decoder = nn.Module()
    language.decoder.layers = nn.ModuleList([TinyLayer(i) for i in range(5)])
    language.config = SimpleNamespace(tensor_model_parallel_size=1,
                                      pipeline_model_parallel_size=1,
                                      context_parallel_size=1,
                                      expert_tensor_parallel_size=1,
                                      expert_model_parallel_size=8,
                                      params_dtype=torch.bfloat16,
                                      moe_router_topk=10, fp8=None, fp4=None)
    language.flash_checkpoint_indices = (0, 2, 3, 4)
    language.flash_non_recomputable_indices = (1,)
    language.flash_qsa_layer_indices = (0, 3)
    language.flash_checkpoint_fn = lambda fn, x: checkpoint(
        fn, x, use_reentrant=True, preserve_rng_state=True)
    return model


def run_update(model, optimizer):
    optimizer.zero_grad(set_to_none=True)
    language = model.language_model
    losses = []
    for microbatch in range(4):
        tokens = torch.linspace(.2, 1., 6, requires_grad=True) + microbatch / 100
        x = tokens + model.vision_model.projection(tokens)
        hidden, qsa = run_layers_with_qsa(
            language.decoder.layers, x,
            qsa_layer_indices=language.flash_qsa_layer_indices,
            attention_mask=None, rotary_pos_emb=None, packed_seq_params=None,
            segment_lengths=(6,), checkpoint_indices=language.flash_checkpoint_indices,
            checkpoint_fn=language.flash_checkpoint_fn,
            non_recomputable_indices=language.flash_non_recomputable_indices)
        mtp = model.mtp.decoder.flash_checkpoint_fn(model.mtp.head, hidden)
        loss = hidden.square().mean() + sum(qsa) + .1 * mtp.square().mean()
        loss.backward()
        losses.append(loss.detach().clone())
    grads = [p.grad.detach().clone() for p in model.parameters()]
    optimizer.step()
    return losses, grads, [p.detach().clone() for p in model.parameters()]


def check_two_updates(indices):
    torch.manual_seed(314)
    baseline = make_model()
    candidate = deepcopy(baseline)
    plan = exp._plan(candidate, indices, TinyMoE)
    undo = exp._commit(plan, 'moe')
    assert candidate.language_model.flash_checkpoint_indices == tuple(
        i for i in (0,2,3,4) if i not in indices)
    assert all(candidate.language_model.decoder.layers[i].mlp.moe_layer_recompute for i in indices)
    assert all(candidate.language_model.decoder.layers[i].mlp.config.recompute_granularity == 'selective'
               for i in indices)
    assert all(not baseline.language_model.decoder.layers[i].mlp.moe_layer_recompute for i in indices)
    a = torch.optim.AdamW(baseline.parameters(), lr=1e-3)
    b = torch.optim.AdamW(candidate.parameters(), lr=1e-3)
    for step in range(2):
        torch.manual_seed(100 + step)
        a_result = run_update(baseline, a)
        a_rng = torch.get_rng_state()
        torch.manual_seed(100 + step)
        b_result = run_update(candidate, b)
        assert torch.equal(a_rng, torch.get_rng_state())
        for originals, changed in zip(a_result, b_result, strict=True):
            for original, value in zip(originals, changed, strict=True):
                torch.testing.assert_close(value, original, rtol=0, atol=0)
        for p, q in zip(baseline.parameters(), candidate.parameters(), strict=True):
            for key in ('step', 'exp_avg', 'exp_avg_sq'):
                torch.testing.assert_close(a.state[p][key], b.state[q][key], rtol=0, atol=0)
    # One forward plus one backward replay per GA4 microbatch in each mode.
    for index in indices:
        assert len(baseline.language_model.decoder.layers[index].mlp.calls) == 16
        assert len(candidate.language_model.decoder.layers[index].mlp.calls) == 16
    undo()
    assert candidate.language_model.flash_checkpoint_indices == (0, 2, 3, 4)
    assert all(not candidate.language_model.decoder.layers[i].mlp.moe_layer_recompute for i in indices)



class TestSelectiveMoE(TestCase):
    def test_index_parser(self):
        for text, expected in [('0', (0,)), ('0,2,3,4', (0,2,3,4))]:
            with self.subTest(text=text): self.assertEqual(exp.parse_indices(text), expected)
        for text in ('', '00', '-1', '1,0,2,3', '0,0,2,3', '0,2', '48', '0,2,3,4,5', ' 0'):
            with self.subTest(text=text), self.assertRaises(ValueError): exp.parse_indices(text)

    @expectedFailure
    def test_exact_gate_one_layer_known_unresolved(self):
        check_two_updates((0,))

    @expectedFailure
    def test_exact_gate_four_layers_known_unresolved(self):
        check_two_updates((0,2,3,4))

    def test_preflight_refuses_unsupported_inputs(self):
        model = make_model()
        with self.assertRaisesRegex(ValueError, 'full replay'):
            exp._plan(model, (1,), TinyMoE)
        model.language_model.config.overlap_moe_expert_parallel_comm = True
        with self.assertRaisesRegex(ValueError, 'no MoE overlap'):
            exp._plan(model, (0,), TinyMoE)
        model.language_model.config.overlap_moe_expert_parallel_comm = False
        model.language_model.decoder.layers[0].mlp.moe_layer_recompute = True
        with self.assertRaisesRegex(ValueError, 'native BF16'):
            exp._plan(model, (0,), TinyMoE)

    def test_baseline_leaves_model_unchanged(self):
        model = make_model()
        before = model.language_model.decoder.layers[0].mlp.config
        exp._commit(exp._plan(model, (0,), TinyMoE), 'full')()
        self.assertEqual(model.language_model.flash_checkpoint_indices, (0,2,3,4))
        self.assertIs(model.language_model.decoder.layers[0].mlp.config, before)
        self.assertFalse(model.language_model.decoder.layers[0].mlp.moe_layer_recompute)

    def test_mtp_and_vision_are_required(self):
        model = make_model()
        model.mtp.decoder.qsa_auxiliary = False
        with self.assertRaisesRegex(ValueError, 'MTP QSA and vision'):
            exp._plan(model, (0,), TinyMoE)
        model.mtp.decoder.qsa_auxiliary = True
        model.vision_model.decoder.config.recompute_granularity = None
        with self.assertRaisesRegex(ValueError, 'MTP QSA and vision'):
            exp._plan(model, (0,), TinyMoE)

    def test_only_selected_layers_change_and_undo_restores(self):
        for indices in ((0,), (0, 2, 3, 4)):
            with self.subTest(indices=indices):
                model = make_model()
                lang = model.language_model
                configs = [layer.mlp.config for layer in lang.decoder.layers]
                global_config, mtp, vision = lang.config, model.mtp.decoder, model.vision_model.decoder
                undo = exp._commit(exp._plan(model, indices, TinyMoE), 'moe')
                self.assertEqual(lang.flash_checkpoint_indices, tuple(i for i in (0, 2, 3, 4) if i not in indices))
                self.assertEqual(lang.flash_qsa_layer_indices, (0, 3))
                self.assertIs(lang.config, global_config)
                self.assertIs(model.mtp.decoder, mtp)
                self.assertIs(model.vision_model.decoder, vision)
                for i, layer in enumerate(lang.decoder.layers):
                    self.assertEqual(layer.mlp.moe_layer_recompute, i in indices)
                    if i in indices:
                        self.assertIsNot(layer.mlp.config, configs[i])
                    else:
                        self.assertIs(layer.mlp.config, configs[i])
                undo()
                self.assertEqual(lang.flash_checkpoint_indices, (0, 2, 3, 4))
                for i, layer in enumerate(lang.decoder.layers):
                    self.assertIs(layer.mlp.config, configs[i])
                    self.assertFalse(layer.mlp.moe_layer_recompute)

    def test_world_preflight_mismatch_never_mutates(self):
        model = make_model()
        lang = model.language_model
        lang.decoder.layers = nn.ModuleList([TinyLayer(i) for i in range(12)])
        lang.flash_checkpoint_indices = tuple(i for i in range(12) if i != 1)
        lang.flash_qsa_layer_indices = tuple(range(12))
        old_config = lang.decoder.layers[0].mlp.config
        def gather(records, value):
            for rank in range(16):
                records[rank] = dict(value, rank=rank)
            records[7]['mode'] = 'full'
        with patch.multiple(exp.dist, is_initialized=lambda: True, get_world_size=lambda: 16,
                            get_rank=lambda: 0, all_gather_object=gather), patch.object(exp, '_native_moe_type', lambda: TinyMoE):
            with self.assertRaisesRegex(RuntimeError, 'WORLD preflight'):
                exp.install_selective_moe(model, mode='moe', indices=(0,), rank=0)
        self.assertIs(lang.decoder.layers[0].mlp.config, old_config)
        self.assertFalse(lang.decoder.layers[0].mlp.moe_layer_recompute)
        self.assertIn(0, lang.flash_checkpoint_indices)

    def test_peer_install_failure_rolls_back_local_changes(self):
        model = make_model()
        lang = model.language_model
        lang.decoder.layers = nn.ModuleList([TinyLayer(i) for i in range(12)])
        lang.flash_checkpoint_indices = tuple(i for i in range(12) if i != 1)
        lang.flash_qsa_layer_indices = tuple(range(12))
        old_config = lang.decoder.layers[0].mlp.config
        calls = []
        def gather(records, value):
            calls.append(value)
            if isinstance(value, dict):
                for rank in range(16): records[rank] = dict(value, rank=rank)
            else:
                for rank in range(16): records[rank] = None
                records[4] = 'injected peer failure'
        with patch.multiple(exp.dist, is_initialized=lambda: True, get_world_size=lambda: 16,
                            get_rank=lambda: 0, all_gather_object=gather), patch.object(exp, '_native_moe_type', lambda: TinyMoE):
            with self.assertRaisesRegex(RuntimeError, 'WORLD installation'):
                exp.install_selective_moe(model, mode='moe', indices=(0,), rank=0)
        self.assertEqual(len(calls), 2)
        self.assertIs(lang.decoder.layers[0].mlp.config, old_config)
        self.assertFalse(lang.decoder.layers[0].mlp.moe_layer_recompute)
        self.assertIn(0, lang.flash_checkpoint_indices)

    def test_memory_diagnostic_records_counters_without_sync(self):
        functions={'is_available': lambda: True, 'current_device': lambda: 2,
                   'memory_allocated': lambda _: 10, 'memory_reserved': lambda _: 20,
                   'max_memory_allocated': lambda _: 30, 'max_memory_reserved': lambda _: 40}
        with TemporaryDirectory(dir='/tmp') as directory, patch.multiple(torch.cuda, **functions):
            row = exp.record_memory(directory, mapping={'rank': 3, 'mode': 'moe', 'indices': [0]},
                                    step=1, phase='end')
            self.assertEqual((row['device'], row['allocated_bytes'], row['peak_reserved_bytes']), (2,10,40))
            self.assertIn('"rank":3', (Path(directory) / 'selective_moe_rank_00003.jsonl').read_text())


if __name__ == '__main__':
    main()
