"""Explicit opt-in global determinism diagnostic; never a default recipe."""
import os


_FLAG='QWEN35_DETERMINISTIC_DIAG'
_CONV_FLAG='QWEN35_CONV_DETERMINISTIC_DIAG'
_CONV_ENV='CAUSAL_CONV1D_DETERMINISTIC'
_ALLOWED_WORKSPACE=(':4096:8', ':16:8')


def configure_deterministic_diagnostic(settings):
    mode=os.environ.get(_FLAG)
    conv=os.environ.get(_CONV_FLAG)
    if mode is None and conv is None:
        return False
    if mode not in (None, '1') or conv not in (None, '1'):
        raise ValueError('diagnostic flags must be unset or exactly 1')
    if mode and conv:
        raise ValueError('global and causal-conv diagnostic modes cannot be combined')
    p,t,m=settings.parallel,settings.train,settings.model
    if not (m.is_qwen35 and not m.text_only and m.trainable=='all' and p.torch_fsdp2
            and (p.tp,p.pp,p.cp,p.ep,p.etp)==(1,1,1,1,1) and t.precision=='bf16'
            and t.fp8 is None and not t.fp8_param and not t.optimizer_cpu_offload):
        raise ValueError('determinism diagnostic is restricted to the Qwen3.5 BF16 full-model DP recipe')
    if mode and os.environ.get('CUBLAS_WORKSPACE_CONFIG') not in _ALLOWED_WORKSPACE:
        raise ValueError('set a supported CUBLAS_WORKSPACE_CONFIG before starting Python')
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError('determinism diagnostic must be enabled before CUDA initialization')
    if mode:
        torch.use_deterministic_algorithms(True, warn_only=False)
    verify_deterministic_diagnostic()
    return True


def verify_deterministic_diagnostic():
    import torch
    if os.environ.get(_CONV_FLAG) == '1':
        valid = (os.environ.get(_FLAG) is None and os.environ.get(_CONV_ENV) == '1'
                 and not torch.are_deterministic_algorithms_enabled())
    else:
        valid = (os.environ.get(_FLAG) == '1' and os.environ.get(_CONV_FLAG) is None
                 and os.environ.get('CUBLAS_WORKSPACE_CONFIG') in _ALLOWED_WORKSPACE
                 and torch.are_deterministic_algorithms_enabled()
                 and not torch.is_deterministic_algorithms_warn_only_enabled())
    if not valid:
        raise RuntimeError('deterministic diagnostic settings changed during training')
