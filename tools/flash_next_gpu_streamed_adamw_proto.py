"""Single-tensor GPU-streamed AdamW experiment, not a training optimizer.

FP32 master/moments stay on CPU; per bounded chunk all three arrays go to the
compute device, are updated using PyTorch fused AdamW, and return to CPU. BF16
weights and FP32 gradients stay on the compute device. This synchronous
prototype has no overlap, distributed checks, checkpoint/recovery or FSDP
integration. A mid-step error poisons the object. GPU mode requires pinned CPU
states and an idle/reserved device. No MFU can be inferred from its timings.
"""
import torch


class StreamedAdamWPrototype:
    def __init__(self, value, *, chunk_elements, lr=1e-3, betas=(0.9, 0.999),
                 eps=1e-8, weight_decay=0.01):
        if value.dtype != torch.bfloat16 or value.ndim != 1 or not value.is_contiguous() or not value.numel():
            raise ValueError('value must be a nonempty contiguous 1D BF16 tensor')
        if type(chunk_elements) is not int or chunk_elements <= 0:
            raise ValueError('chunk_elements must be positive')
        if value.device.type not in ('cpu', 'cuda'):
            raise ValueError('expected CPU or CUDA')
        self.value = value
        self.chunk = min(chunk_elements, value.numel())
        self.device = value.device
        pin = self.device.type == 'cuda'
        self.master = torch.empty(value.numel(), dtype=torch.float32, device='cpu', pin_memory=pin)
        self.master.copy_(value.float().cpu())
        self.m = torch.zeros(value.numel(), dtype=torch.float32, device='cpu', pin_memory=pin)
        self.v = torch.zeros(value.numel(), dtype=torch.float32, device='cpu', pin_memory=pin)
        self._stage = torch.nn.Parameter(torch.empty(self.chunk, dtype=torch.float32, device=self.device))
        self._grad = torch.zeros_like(self._stage)
        self._stage_m = torch.zeros_like(self._stage)
        self._stage_v = torch.zeros_like(self._stage)
        self._opt = torch.optim.AdamW([self._stage], lr=lr, betas=betas, eps=eps,
                                      weight_decay=weight_decay, fused=True)
        self._opt.state[self._stage] = {'step': torch.zeros((), dtype=torch.float32),
                                       'exp_avg': self._stage_m, 'exp_avg_sq': self._stage_v}
        self.steps = 0
        self.poisoned = False

    @torch.no_grad()
    def step(self, gradient):
        if self.poisoned:
            raise RuntimeError('partial update: reload from a complete checkpoint')
        if gradient is None:
            return False
        if (gradient.dtype != torch.float32 or gradient.device != self.device or
                gradient.shape != self.value.shape or not gradient.is_contiguous()):
            raise ValueError('gradient must match value shape/device and be contiguous FP32')
        try:
            for start in range(0, self.value.numel(), self.chunk):
                end = min(start + self.chunk, self.value.numel())
                n = end - start
                self._stage[:n].copy_(self.master[start:end], non_blocking=True)
                self._stage_m[:n].copy_(self.m[start:end], non_blocking=True)
                self._stage_v[:n].copy_(self.v[start:end], non_blocking=True)
                self._grad[:n].copy_(gradient[start:end])
                if n < self.chunk:
                    self._stage[n:].zero_(); self._stage_m[n:].zero_()
                    self._stage_v[n:].zero_(); self._grad[n:].zero_()
                self._stage.grad = self._grad
                self._opt.state[self._stage]['step'].fill_(self.steps)
                self._opt.step()
                self.master[start:end].copy_(self._stage[:n], non_blocking=True)
                self.m[start:end].copy_(self._stage_m[:n], non_blocking=True)
                self.v[start:end].copy_(self._stage_v[:n], non_blocking=True)
                self.value[start:end].copy_(self._stage[:n])
                # Prevent reuse of staging buffers or host visibility before the
                # current chunk's three D2H copies have actually completed.
                if self.device.type == 'cuda':
                    torch.cuda.current_stream(self.device).synchronize()
            self.steps += 1
            self._stage.grad = None
            return True
        except BaseException:
            self.poisoned = True
            raise
