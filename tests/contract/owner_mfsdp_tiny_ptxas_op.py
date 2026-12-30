"""Actual synthetic BF16 grouped-RMSNorm Triton compile/numeric check, not MFU."""
import json
import os
import torch
from megatron.bridge.models.qwen.qwen4_exp.modeling import norms


def main():
    if os.environ.get('OWNER_SINGLE_OP_ENABLE') != '1' or torch.cuda.device_count() != 1:
        raise RuntimeError('single GPU synthetic-only opt-in required')
    torch.cuda.set_device(0)
    torch.manual_seed(73)
    groups, channels, rows = 4, 129, 17
    x = torch.randn(rows, groups * channels, device='cuda', dtype=torch.bfloat16).requires_grad_()
    weight = (torch.randn(groups * channels, device='cuda', dtype=torch.bfloat16) * .1).requires_grad_()
    dy = torch.randn_like(x)
    if not norms._can_use_triton(x, weight):
        raise RuntimeError('actual model grouped RMSNorm did not select Triton')
    calls = []
    class Witness:
        def __init__(self, original, name):
            self.original, self.name = original, name
        def __getitem__(self, grid):
            def invoke(*args, **kwargs):
                calls.append(self.name)
                return self.original[grid](*args, **kwargs)
            return invoke
    for name in ('_grouped_rmsnorm_fwd_kernel', '_grouped_rmsnorm_bwd_kernel', '_grouped_rmsnorm_dw_kernel'):
        setattr(norms, name, Witness(getattr(norms, name), name))
    y = norms.grouped_rmsnorm(x, weight, groups, 1e-6)
    gradients = torch.autograd.grad(y, (x, weight), dy)
    ref_x, ref_w = x.detach().clone().requires_grad_(), weight.detach().clone().requires_grad_()
    values = ref_x.float().reshape(rows, groups, channels)
    scale = torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
    ref_y = ((values * scale).flatten(-2) * (1 + ref_w.float())).to(x.dtype)
    ref_grads = torch.autograd.grad(ref_y, (ref_x, ref_w), dy)
    torch.cuda.synchronize()
    if calls != ['_grouped_rmsnorm_fwd_kernel', '_grouped_rmsnorm_bwd_kernel', '_grouped_rmsnorm_dw_kernel']:
        raise RuntimeError(f'unexpected kernel launches: {calls}')
    for actual, expected in zip((y, *gradients), (ref_y, *ref_grads), strict=True):
        torch.testing.assert_close(actual, expected, rtol=.02, atol=.02)
    print(json.dumps({'status': 'PASS', 'dtype': 'BF16', 'rows': rows, 'groups': groups,
                      'channels': channels, 'rtol': .02, 'atol': .02, 'kernels': calls,
                      'scope': 'single synthetic operator; no model weights or MFU'}), flush=True)


if __name__ == '__main__':
    main()
