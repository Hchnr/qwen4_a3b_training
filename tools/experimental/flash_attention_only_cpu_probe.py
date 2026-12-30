"""Research-only CPU toy: attention-only replay versus whole-layer replay.

No live model, MFSDP, GPU, train entrypoint or performance claim.  The original
strict bitwise gate is retained.  MoE remains eager on selected layers; a real
implementation must cover its activations, RNG, EP/FSDP and QSA contracts.
"""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
from types import MethodType

import torch
from torch.utils.checkpoint import checkpoint


SPEC = importlib.util.spec_from_file_location(
    'selective_moe_toy', Path(__file__).parents[2] / 'tests/unit/test_flash_next_selective_moe_experiment.py')
toy = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(toy)


def install_attention_only(model, indices):
    language = model.language_model
    selected = set(indices)
    if not selected or not selected.issubset(set(language.flash_checkpoint_indices)):
        raise ValueError('selected layers must use original full replay')
    language.flash_checkpoint_indices = tuple(i for i in language.flash_checkpoint_indices if i not in selected)
    for i in indices:
        layer = language.decoder.layers[i]

        def forward(self, hidden, **_kwargs):
            def attention(x):
                result = x * self.attention_scale * (torch.rand_like(x) + .5)
                if self.qsa:
                    return result, (result - .1).square().mean()
                return result
            value = checkpoint(attention, hidden, use_reentrant=True, preserve_rng_state=True)
            attention_value, auxiliary = value if self.qsa else (value, None)
            return attention_value + self.mlp(attention_value), auxiliary

        layer.forward = MethodType(forward, layer)


def _stats(x, y):
    a, b = x.detach().to(torch.float64), y.detach().to(torch.float64)
    delta = a - b
    denominator = max(float(torch.linalg.vector_norm(a)), float(torch.linalg.vector_norm(b)))
    numerator = float(torch.linalg.vector_norm(delta))
    return {'max_abs': float(delta.abs().max()),
            'l2_delta': numerator, 'l2_reference_max': denominator,
            'relative_l2': numerator / denominator if denominator else 0.0,
            'changed_elements': int(torch.count_nonzero(delta))}


def run(indices, comparison):
    torch.manual_seed(314)
    base = toy.make_model()
    candidate = deepcopy(base)
    if comparison in ('B/B',):
        install_attention_only(base, indices)
    if comparison in ('A/B', 'B/B'):
        install_attention_only(candidate, indices)
    optimizers = [torch.optim.AdamW(model.parameters(), lr=1e-3) for model in (base, candidate)]
    names = [name for name, _ in base.named_parameters()]
    results = []
    for step in range(2):
        rows = []
        for model, opt in zip((base, candidate), optimizers, strict=True):
            torch.manual_seed(100 + step)
            result = toy.run_update(model, opt)
            rows.append((result, torch.get_rng_state().clone()))
        (a, rng_a), (b, rng_b) = rows
        differences = []
        if not torch.equal(rng_a, rng_b):
            differences.append({'category': 'rng'})
        for category, xs, ys in zip(('loss', 'gradient', 'parameter'), a, b, strict=True):
            for index, (x, y) in enumerate(zip(xs, ys, strict=True)):
                if not torch.equal(x, y):
                    differences.append({'category': category, 'index': index,
                                        'name': names[index] if category != 'loss' else None,
                                        **_stats(x, y)})
        for index, (p, q) in enumerate(zip(base.parameters(), candidate.parameters(), strict=True)):
            for key in ('step', 'exp_avg', 'exp_avg_sq'):
                x, y = optimizers[0].state[p][key], optimizers[1].state[q][key]
                if not torch.equal(x, y):
                    differences.append({'category': f'optimizer.{key}', 'index': index,
                                        'name': names[index], **_stats(x, y)})
        results.append({'step': step + 1, 'strict_pass': not differences, 'differences': differences})
    return {'selected': list(indices), 'comparison': comparison, 'steps': results,
            'note': 'Synthetic CPU toy, strict bitwise; no GPU, real model, memory or throughput.'}


if __name__ == '__main__':
    reports = []
    for indices in ((0,), (0, 2, 3, 4)):
        for comparison in ('A/A', 'B/B', 'A/B'):
            result = run(indices, comparison)
            reports.append(result)
            print(json.dumps(result, sort_keys=True))
    if any(not step['strict_pass'] for report in reports if report['comparison'] in ('A/A', 'B/B')
           for step in report['steps']):
        sys.exit(2)
    if any(not step['strict_pass'] for report in reports if report['comparison'] == 'A/B'
           for step in report['steps']):
        sys.exit(1)
