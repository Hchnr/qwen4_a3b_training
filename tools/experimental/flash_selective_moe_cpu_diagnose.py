"""Local synthetic probe for the unresolved exact selective-MoE gradient gate.

This is not a model benchmark and must not be used to infer GPU/EP8 behavior.
It compares one fake 12-expert Top-10 layer, with the same synthetic model and
inputs in the full/full and full/MoE arms.  Optional dispatcher tracing is
itself checked against the same arm without dispatcher tracing.  Operand
labels describe numeric consistency, not proof of semantic operator identity.
"""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
import itertools
import json
from pathlib import Path
import runpy
import types

import torch
from torch.utils._python_dispatch import TorchDispatchMode


class CaptureAdds(TorchDispatchMode):
    def __init__(self):
        self.events = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        capture = (str(func) in ('aten.add.Tensor', 'aten.add_.Tensor') and len(args) > 1
                   and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor)
                   and tuple(args[0].shape) == (6,) and tuple(args[1].shape) == (6,))
        if capture:
            lhs, rhs = args[0].detach().clone(), args[1].detach().clone()
        result = func(*args, **(kwargs or {}))
        if capture:
            self.events.append((str(func), lhs, rhs, result.detach().clone()))
        return result


def expressions(parts):
    if len(parts) == 1:
        yield parts[0]
        return
    for index in range(1, len(parts)):
        for lhs_name, lhs in expressions(parts[:index]):
            for rhs_name, rhs in expressions(parts[index:]):
                yield f'({lhs_name}+{rhs_name})', lhs + rhs


def classify(value, terms):
    matches = []
    for length in range(1, 4):
        for permutation in itertools.permutations(terms, length):
            for name, tensor in expressions(permutation):
                if torch.equal(value, tensor):
                    matches.append(name)
    return matches


def run_arm(model, helpers, *, trace):
    events = []
    layer = model.language_model.decoder.layers[0]
    moe = layer.mlp
    weights = (moe.expert_weights.detach().clone(), moe.router_weights.detach().clone())

    def forward(self, x, **_kwargs):
        attention = x * self.attention_scale * (torch.rand_like(x) + .5)
        routed = self.mlp(attention)
        if attention.requires_grad:
            event = {'attention': attention.detach().clone()}
            events.append(event)
            attention.register_hook(lambda grad: event.update(total=grad.detach().clone()))
            routed.register_hook(lambda grad: event.update(upstream=grad.detach().clone()))
        return attention + routed, (attention - .1).square().mean()

    layer.forward = types.MethodType(forward, layer)
    language = model.language_model
    torch.manual_seed(100)
    tokens = torch.linspace(.2, 1., 6, requires_grad=True)
    inputs = tokens + model.vision_model.projection(tokens)
    hidden, kl = helpers['run_layers_with_qsa'](
        language.decoder.layers, inputs,
        qsa_layer_indices=language.flash_qsa_layer_indices,
        attention_mask=None, rotary_pos_emb=None, packed_seq_params=None,
        segment_lengths=(6,), checkpoint_indices=language.flash_checkpoint_indices,
        checkpoint_fn=language.flash_checkpoint_fn,
        non_recomputable_indices=language.flash_non_recomputable_indices)
    mtp = model.mtp.decoder.flash_checkpoint_fn(model.mtp.head, hidden)
    loss = hidden.square().mean() + sum(kl) + .1 * mtp.square().mean()
    observer = CaptureAdds()
    with observer if trace else nullcontext():
        loss.backward()
    if len(events) != 1 or not {'total', 'upstream'} <= events[0].keys():
        raise RuntimeError('expected exactly one selected-layer backward')
    grads = {name: value.grad.detach().clone() for name, value in model.named_parameters()}
    return {'event': events[0], 'weights': weights, 'adds': observer.events,
            'loss': loss.detach().clone(), 'gradients': grads}


def main():
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[2]
    helpers = runpy.run_path(str(root / 'tests/unit/test_flash_next_selective_moe_experiment.py'))
    torch.manual_seed(314)
    original = helpers['make_model']()
    baseline, candidate, repeated = (deepcopy(original) for _ in range(3))
    helpers['exp']._commit(helpers['exp']._plan(candidate, (0,), helpers['TinyMoE']), 'moe')

    plain = [run_arm(deepcopy(model), helpers, trace=False) for model in (baseline, candidate, repeated)]
    observed = [run_arm(deepcopy(model), helpers, trace=True) for model in (baseline, candidate, repeated)]
    for plain_arm, observed_arm in zip(plain, observed, strict=True):
        if (not torch.equal(plain_arm['loss'], observed_arm['loss'])
                or not torch.equal(plain_arm['event']['total'], observed_arm['event']['total'])
                or any(not torch.equal(plain_arm['gradients'][name], value)
                       for name, value in observed_arm['gradients'].items())):
            raise RuntimeError('dispatcher observer changed this synthetic result')
    if (not torch.equal(observed[0]['event']['total'], observed[2]['event']['total'])
            or any(not torch.equal(observed[0]['gradients'][name], value)
                   for name, value in observed[2]['gradients'].items())):
        raise RuntimeError('synthetic baseline A/A changed')

    event = observed[0]['event']
    if not torch.equal(event['attention'], observed[1]['event']['attention']) or not torch.equal(
            event['upstream'], observed[1]['event']['upstream']):
        raise RuntimeError('the comparison needs identical forward values and output gradient')
    ew, rw = observed[0]['weights']
    with torch.enable_grad():
        x = event['attention'].detach().requires_grad_(True)
        y = event['attention'].detach().requires_grad_(True)
        selected = (x.unsqueeze(-1) * rw).topk(10, dim=-1)
        weights = (ew[selected.indices] * selected.values.softmax(dim=-1)).sum(dim=-1)
        router_grad, expert_direct_grad = torch.autograd.grad(y * weights, (x, y), event['upstream'], retain_graph=True)
        kl_grad = torch.autograd.grad((x - .1).square().mean(), x)[0]
    terms = [('direct', event['upstream']), ('expert_direct', expert_direct_grad),
             ('router', router_grad), ('kl', kl_grad)]
    rows = []
    for label, arm in zip(('full', 'moe', 'full_repeat'), observed, strict=True):
        matching = [(index, item) for index, item in enumerate(arm['adds'])
                    if torch.equal(item[3], arm['event']['total'])]
        rows.append({'mode': label, 'matching_adds': [
            {'index': index, 'op': item[0], 'lhs_numeric_matches': classify(item[1], terms),
             'rhs_numeric_matches': classify(item[2], terms)} for index, item in matching]})
    delta = observed[0]['event']['total'].double() - observed[1]['event']['total'].double()
    print(json.dumps({'status': 'DIAGNOSTIC_ONLY', 'device': 'CPU', 'dtype': 'float32',
                      'seed': 314, 'observer_preserved_recorded_outputs': True,
                      'baseline_aa_exact': True, 'different_attention_gradient_elements': int(torch.count_nonzero(delta)),
                      'max_abs_attention_gradient_difference': float(delta.abs().max()),
                      'rows': rows}, sort_keys=True))


if __name__ == '__main__':
    main()
