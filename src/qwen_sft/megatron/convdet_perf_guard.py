"""Guard an opt-in causal-convolution performance comparison."""
import os

_active_value = None


def configure():
    global _active_value
    if os.environ.get('QWEN35_CONV_PERF_DIAG') != '1':
        return False
    import torch
    value = os.environ.get('CAUSAL_CONV1D_DETERMINISTIC')
    if value not in (None, '1') or torch.are_deterministic_algorithms_enabled():
        raise RuntimeError('convdet performance requires unset/1 extension flag and torch global false')
    if torch.cuda.is_initialized():
        raise RuntimeError('convdet performance must be checked before CUDA initialization')
    _active_value = value
    print(f"CONVDET_PERF rank={os.environ.get('RANK')} causal_conv={value!r} torch_global=False", flush=True)
    return True


def verify():
    if os.environ.get('QWEN35_CONV_PERF_DIAG') != '1':
        return
    import torch
    if os.environ.get('CAUSAL_CONV1D_DETERMINISTIC') != _active_value or torch.are_deterministic_algorithms_enabled():
        raise RuntimeError('convdet performance guard changed during training')
