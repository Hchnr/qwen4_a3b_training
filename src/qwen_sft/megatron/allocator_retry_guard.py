"""Opt-in comparison guard for CUDA allocator settings, no GPU allocations."""
import os

_active = None
_BASE = 'expandable_segments:True'
_ROUNDED = _BASE + ',roundup_power2_divisions:64'


def configure():
    global _active
    if os.environ.get('QWEN35_ALLOC_PERF_DIAG') != '1':
        return False
    import torch
    value = os.environ.get('PYTORCH_ALLOC_CONF')
    if value not in (_BASE, _ROUNDED) or os.environ.get('PYTORCH_CUDA_ALLOC_CONF') is not None:
        raise RuntimeError('unexpected allocator setting or overriding legacy alias')
    if torch.cuda.is_initialized() or torch.cuda.get_allocator_backend() != 'native':
        raise RuntimeError('requires native allocator before CUDA initialization')
    if torch._C._accelerator_getAllocatorSettings() != value:
        raise RuntimeError('torch parsed unexpected allocator settings')
    _active = value
    print(f"ALLOC_PERF rank={os.environ.get('RANK')} allocator={value} backend=native", flush=True)
    return True


def verify():
    if os.environ.get('QWEN35_ALLOC_PERF_DIAG') != '1':
        return
    import torch
    if (os.environ.get('PYTORCH_ALLOC_CONF') != _active or os.environ.get('PYTORCH_CUDA_ALLOC_CONF') is not None
            or torch._C._accelerator_getAllocatorSettings() != _active or torch.cuda.get_allocator_backend() != 'native'):
        raise RuntimeError('allocator settings changed during training')
