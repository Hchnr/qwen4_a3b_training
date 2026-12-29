"""Opt-in NVTX annotations for pinned Megatron MoE host launch sites.

Ranges annotate host code only. Nsight CUDA API correlation is needed to
connect GPU launches to them; actual GPU execution can finish later.
"""

from functools import wraps


_METHODS = ('route', 'preprocess', 'dispatch', 'routed_experts_compute',
            'shared_experts_compute', 'combine', 'postprocess')


def install_moe_nvtx(models, *, expected_layers=49, layer_type=None, range_factory=None):
    if len(models) != 1 or type(expected_layers) is not int or expected_layers < 1:
        raise ValueError('one model and a positive expected MoE layer count are required')
    if layer_type is None:
        from megatron.core.transformer.moe.moe_layer import MoELayer
        layer_type = MoELayer
    if range_factory is None:
        from torch.cuda.nvtx import range as range_factory
    layers = [(name, module) for name, module in models[0].named_modules() if isinstance(module, layer_type)]
    if len(layers) != expected_layers:
        raise ValueError(f'expected {expected_layers} MoE layers, found {len(layers)}')
    for name, module in layers:
        if not name or getattr(module, '_flash_moe_nvtx', False):
            raise ValueError('MoE layer is unnamed or already instrumented')
        if any(not callable(getattr(module, method, None)) for method in _METHODS):
            raise ValueError('MoE methods do not match the pinned profiler contract')

    def annotate(method, tag):
        @wraps(method)
        def wrapped(*args, **kwargs):
            with range_factory(tag):
                return method(*args, **kwargs)
        return wrapped

    for name, module in layers:
        for method in _METHODS:
            setattr(module, method, annotate(getattr(module, method), f'flash_moe/{name}/{method}'))
        module._flash_moe_nvtx = True
    return models
