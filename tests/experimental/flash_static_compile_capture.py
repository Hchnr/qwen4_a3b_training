"""Opt-in synthetic tiny forward snapshots; never installed in the trainer.

Hooks copy tensors to CPU and can perturb synchronization, Dynamo graph
capture and RNG scheduling. Treat every result as instrumented, and first
compare its full loss/gradients to the uninstrumented b01 arms.
"""
from contextlib import ExitStack, contextmanager
import hashlib
import os
from pathlib import Path
from unittest.mock import patch

import torch


def _copy_tensor(value):
    if not isinstance(value, torch.Tensor):
        raise TypeError('capture expects a tensor')
    return value.detach().contiguous().cpu().clone()


def _first_tensor(value):
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (tuple, list)):
        tensors = [item for item in value if isinstance(item, torch.Tensor)]
        if tensors:
            return tensors[0]
    raise TypeError('expected a tensor or tuple containing a tensor')


class Capture:
    def __init__(self, *, rank, out, rng_provider):
        self.rank, self.out, self.rng_provider = rank, Path(out), rng_provider
        self.values, self.order = {}, []
        self.grad_enabled = {}
        self.initial_open = True

    @torch.compiler.disable
    def put(self, name, value):
        if name in self.values:
            raise RuntimeError(f'duplicate capture: {name}')
        self.values[name] = _copy_tensor(value)
        self.order.append(name)
        self.grad_enabled[name] = torch.is_grad_enabled()

    def mark_forward_done(self):
        if not self.initial_open:
            raise RuntimeError('initial forward already marked complete')
        self.initial_open = False

    @torch.compiler.disable
    def rng(self, stage):
        values = self.rng_provider()
        if not isinstance(values, dict) or not values or any(not isinstance(k, str) for k in values):
            raise TypeError('RNG provider must return a nonempty named tensor dictionary')
        for name in sorted(values):
            self.put(f'{stage}.rng.{name}', values[name])

    def qsa(self, row, index_q, index_keys, teacher_q, teacher_k, args, kwargs):
        if not self.initial_open or row['name'] != 'language_model.decoder.layers.3.self_attention.indexer':
            return
        if kwargs.get('dense_implicit') is not True or len(args) != 1:
            raise RuntimeError('first QSA input is not the expected dense implicit invocation')
        if not isinstance(index_keys, (tuple, list)) or len(index_keys) != 3:
            raise RuntimeError('first QSA input must include all three packed segments')
        self.rng('qsa3')
        self.put('qsa3.index_q', index_q)
        for index, value in enumerate(index_keys):
            self.put(f'qsa3.index_k.{index}', value)
        self.put('qsa3.teacher_q', teacher_q)
        self.put('qsa3.teacher_k', teacher_k)

    def finish(self):
        if self.initial_open:
            raise RuntimeError('initial forward has not completed')
        required = {'pre_forward.rng.cpu', 'pre_forward.rng.cuda',
                    'qsa3.index_q', 'qsa3.teacher_q', 'qsa3.teacher_k'}
        required.update(f'qsa3.index_k.{index}' for index in range(3))
        required.update(f'gdn{i}.{phase}' for i in range(3) for phase in ('input', 'output'))
        required.update(f'router{i}.{phase}' for i in range(4) for phase in ('logits', 'probs', 'map'))
        if not required.issubset(self.values):
            raise RuntimeError(f'missing required capture names: {sorted(required - self.values.keys())}')
        target = self.out / f'rank-{self.rank}-capture.pt'
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            with os.fdopen(fd, 'wb') as stream:
                torch.save({'values': self.values, 'order': self.order,
                            'grad_enabled': self.grad_enabled}, stream)
                stream.flush()
                os.fsync(stream.fileno())
        except BaseException:
            raise
        with target.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        return {'file': target.name, 'sha256': digest, 'names': list(self.order),
                'grad_enabled': self.grad_enabled,
                'synchronizing': True, 'synthetic_only': True}


@contextmanager
def capture_initial_forward(model, *, rank, out, rng_provider):
    """Capture initial checkpoint forward only and restore every hook/alias."""
    layers = model.language_model.decoder.layers
    if len(layers) < 4:
        raise ValueError('capture requires at least four decoder layers')
    result = Capture(rank=rank, out=out, rng_provider=rng_provider)
    handles = []
    with ExitStack() as stack:
        try:
            for index in range(4):
                layer, router = layers[index], layers[index].mlp.router
                original = router.gating

                def gate(value, *, _original=original, _index=index):
                    logits = _original(value)
                    if result.initial_open:
                        result.put(f'router{_index}.logits', logits)
                    return logits

                stack.enter_context(patch.object(router, 'gating', gate))

                def router_output(_module, _args, value, *, _index=index):
                    if result.initial_open:
                        if not isinstance(value, (tuple, list)) or len(value) != 2:
                            raise TypeError('router must return probabilities and routing map')
                        result.put(f'router{_index}.probs', value[0])
                        result.put(f'router{_index}.map', value[1])

                handles.append(router.register_forward_hook(router_output))
                if index < 3:
                    def gdn_input(_module, args, *, _index=index):
                        if result.initial_open:
                            result.put(f'gdn{_index}.input', _first_tensor(args))

                    def gdn_output(_module, _args, value, *, _index=index):
                        if result.initial_open:
                            result.put(f'gdn{_index}.output', _first_tensor(value))

                    handles.append(layer.self_attention.register_forward_pre_hook(gdn_input))
                    handles.append(layer.self_attention.register_forward_hook(gdn_output))
            result.rng('pre_forward')
            yield result
        finally:
            for handle in reversed(handles):
                handle.remove()
