"""Inspect synthetic backward-add association; diagnostic, not production."""
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
import runpy
from types import MethodType

import torch
from torch.utils.checkpoint import checkpoint


ROOT = Path(__file__).resolve().parents[2]
HELPERS = runpy.run_path(str(ROOT / 'tests/unit/test_flash_next_selective_moe_experiment.py'))
DIAG = runpy.run_path(str(ROOT / 'tools/experimental/flash_selective_moe_cpu_diagnose.py'))
PROBE = runpy.run_path(str(ROOT / 'tools/experimental/flash_attention_only_cpu_probe.py'))
CaptureAdds = DIAG['CaptureAdds']


def run_arm(original, *, partial, trace):
    model = deepcopy(original)
    layer = model.language_model.decoder.layers[0]
    events = []
    event = None

    def attention(self, x):
        value = x * self.attention_scale * (torch.rand_like(x) + .5)
        if value.requires_grad:
            event['attention'] = value.detach().clone()
            value.register_hook(lambda grad: event.update(total=grad.detach().clone()))
        return value, (value - .1).square().mean()

    def forward(self, x, **_kwargs):
        if partial:
            value, aux = checkpoint(lambda z: attention(self, z), x,
                                    use_reentrant=True, preserve_rng_state=True)
        else:
            value, aux = attention(self, x)
        routed = self.mlp(value)
        if routed.requires_grad:
            routed.register_hook(lambda grad: event.update(upstream=grad.detach().clone()))
        return value + routed, aux

    layer.forward = MethodType(forward, layer)
    language = model.language_model
    if partial:
        language.flash_checkpoint_indices = tuple(i for i in language.flash_checkpoint_indices if i != 0)
    torch.manual_seed(100)
    observer = CaptureAdds()
    losses = []
    with observer if trace else nullcontext():
        for microbatch in range(4):
            event = {}
            events.append(event)
            tokens = torch.linspace(.2, 1., 6, requires_grad=True) + microbatch / 100
            hidden, kl = HELPERS['run_layers_with_qsa'](
                language.decoder.layers, tokens + model.vision_model.projection(tokens),
                qsa_layer_indices=language.flash_qsa_layer_indices, attention_mask=None,
                rotary_pos_emb=None, packed_seq_params=None, segment_lengths=(6,),
                checkpoint_indices=language.flash_checkpoint_indices,
                checkpoint_fn=language.flash_checkpoint_fn,
                non_recomputable_indices=language.flash_non_recomputable_indices)
            mtp = model.mtp.decoder.flash_checkpoint_fn(model.mtp.head, hidden)
            loss = hidden.square().mean() + sum(kl) + .1 * mtp.square().mean()
            loss.backward()
            losses.append(loss.detach().clone())
    if any(not {'attention', 'total', 'upstream'} <= event.keys() for event in events):
        raise RuntimeError('missing attention-backward observation')
    grads = {name: value.grad.detach().clone() for name, value in model.named_parameters()}
    return {'events': events, 'losses': losses, 'gradients': grads,
            'adds': observer.events, 'weights': (layer.mlp.expert_weights.detach().clone(),
                                                layer.mlp.router_weights.detach().clone())}


def same_recorded(a, b):
    return (all(torch.equal(x, y) for x, y in zip(a['losses'], b['losses'], strict=True))
            and all(torch.equal(x[key], y[key])
                    for x, y in zip(a['events'], b['events'], strict=True)
                    for key in ('attention', 'total', 'upstream'))
            and all(torch.equal(a['gradients'][name], value) for name, value in b['gradients'].items()))


def hookless_reference(original, *, partial):
    model = deepcopy(original)
    if partial:
        PROBE['install_attention_only'](model, (0,))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    torch.manual_seed(100)
    losses, gradients, _ = HELPERS['run_update'](model, optimizer)
    return losses, dict(zip((name for name, _ in model.named_parameters()), gradients, strict=True))


def main():
    torch.set_num_threads(1)
    torch.manual_seed(314)
    original = HELPERS['make_model']()
    plain = [run_arm(original, partial=x, trace=False) for x in (False, True, False)]
    traced = [run_arm(original, partial=x, trace=True) for x in (False, True, False)]
    if not all(same_recorded(a, b) for a, b in zip(plain, traced, strict=True)):
        raise RuntimeError('dispatcher observer changed recorded result')
    if not same_recorded(traced[0], traced[2]):
        raise RuntimeError('synthetic A/A mismatch')
    a, b = traced[:2]
    preservation = []
    for partial, arm in ((False, a), (True, b)):
        losses, grads = hookless_reference(original, partial=partial)
        changed = [{'name': name, 'max_abs': float((tensor - grads[name]).abs().max())}
                   for name, tensor in arm['gradients'].items() if not torch.equal(tensor, grads[name])]
        preservation.append({'mode': 'attention_only' if partial else 'full',
                             'losses_equal': all(torch.equal(x, y) for x, y in zip(losses, arm['losses'], strict=True)),
                             'gradients_equal': not changed, 'changed_gradients': changed})
    ew, rw = a['weights']
    rows = []
    for microbatch, (a_event, b_event) in enumerate(zip(a['events'], b['events'], strict=True)):
        if not torch.equal(a_event['attention'], b_event['attention']):
            raise RuntimeError('attention forward differs; association comparison invalid')
        if not torch.equal(a_event['upstream'], b_event['upstream']):
            raise RuntimeError('upstream gradient differs; association comparison invalid')
        with torch.enable_grad():
            x = a_event['attention'].detach().requires_grad_(True)
            y = a_event['attention'].detach().requires_grad_(True)
            selected = (x.unsqueeze(-1) * rw).topk(10, dim=-1)
            weights = (ew[selected.indices] * selected.values.softmax(dim=-1)).sum(dim=-1)
            router, expert_direct = torch.autograd.grad(y * weights, (x, y), a_event['upstream'], retain_graph=True)
            kl_grad = torch.autograd.grad((x - .1).square().mean(), x)[0]
        terms = [('direct', a_event['upstream']), ('expert_direct', expert_direct),
                 ('router', router), ('kl', kl_grad)]
        arms = []
        for label, arm, event in (('full', a, a_event), ('attention_only', b, b_event)):
            matches = [(i, item) for i, item in enumerate(arm['adds'])
                       if torch.equal(item[3], event['total'])]
            arms.append({'mode': label, 'matching_adds': [
                {'index': i, 'lhs_numeric_matches': DIAG['classify'](item[1], terms),
                 'rhs_numeric_matches': DIAG['classify'](item[2], terms)} for i, item in matches]})
        delta = a_event['total'].double() - b_event['total'].double()
        rows.append({'microbatch': microbatch,
                     'different_attention_gradient_elements': int(torch.count_nonzero(delta)),
                     'max_abs_attention_gradient_difference': float(delta.abs().max()), 'arms': arms})
    hookless_equal = all(x['losses_equal'] and x['gradients_equal'] for x in preservation)
    print(json.dumps({'status': 'DIAGNOSTIC_ONLY_NOT_CAUSAL' if not hookless_equal else 'DIAGNOSTIC_ONLY',
                      'dispatcher_preserves_hooks': True, 'hooks_preserve_untouched_reference': hookless_equal,
                      'hookless_comparison': preservation,
                      'baseline_aa_exact': True,
                      'attention_forward_and_upstream_equal': True,
                      'rows': rows}, sort_keys=True))


if __name__ == '__main__':
    main()
