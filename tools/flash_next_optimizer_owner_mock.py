"""CPU/Gloo correctness prototype, not an FSDP or production optimizer.

Each input rank has disjoint BF16 local weights and FP32 gradients. A second
ownership dimension splits each tensor over the group, updates FP32 AdamW
master/moments there, and returns BF16 weights to their original rank. This
prototype allocates full CPU communication buffers, exchanges Python metadata,
and provides no checkpointing, fault recovery, asynchronous overlap or CUDA.
"""
from dataclasses import dataclass
import torch
import torch.distributed as dist


@dataclass
class Parameter:
    name: str
    value: torch.Tensor
    lr: float
    weight_decay: float
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8


def _slice(n, owner, world):
    q, r = divmod(n, world)
    start = owner * q + min(owner, r)
    return start, start + q + int(owner < r)


class OwnerAdamWMock:
    """Synchronous reference for a nested optimizer-ownership layout."""
    def __init__(self, parameters, group=None):
        if not dist.is_initialized() or dist.get_backend(group) != 'gloo':
            raise ValueError('CPU mock requires an initialized Gloo group')
        self.group = group
        self.rank = dist.get_rank(group)
        self.world = dist.get_world_size(group)
        self.parameters = list(parameters)
        self._owner_state = {}
        local_error = None
        try:
            names = [p.name for p in self.parameters]
            if len(names) != len(set(names)) or not all(isinstance(x, str) and x for x in names):
                raise ValueError('parameter names must be unique nonempty strings')
            for p in self.parameters:
                if (p.value.device.type != 'cpu' or p.value.dtype != torch.bfloat16
                        or not p.value.is_contiguous()):
                    raise ValueError('parameters must be contiguous CPU BF16 tensors')
        except Exception as exc:
            local_error = str(exc)
        self._preflight(local_error)
        metadata = [dict(name=p.name, numel=p.value.numel(), lr=p.lr, weight_decay=p.weight_decay,
                         betas=p.betas, eps=p.eps) for p in self.parameters]
        self.specs = [None] * self.world
        dist.all_gather_object(self.specs, metadata, group=self.group)
        weights = self._send_origin_tensors([p.value.view(-1) for p in self.parameters], torch.bfloat16)
        for origin, tensors in enumerate(weights):
            for spec, tensor in zip(self.specs[origin], tensors, strict=True):
                if not tensor.numel():
                    continue
                master = torch.nn.Parameter(tensor.float().clone())
                optim = torch.optim.AdamW([master], lr=spec['lr'], betas=tuple(spec['betas']),
                                          eps=spec['eps'], weight_decay=spec['weight_decay'], fused=True)
                self._owner_state[origin, spec['name']] = (master, optim)

    def _preflight(self, error):
        errors = [None] * self.world
        dist.all_gather_object(errors, error, group=self.group)
        if any(errors):
            raise ValueError(f'owner mock preflight failed across group: {errors}')

    def _origin_counts(self, origin, owner):
        return [_slice(s['numel'], owner, self.world)[1] - _slice(s['numel'], owner, self.world)[0]
                for s in self.specs[origin]]

    def _exchange(self, chunks, output_counts, dtype):
        input_counts = [x.numel() for x in chunks]
        send = torch.cat(chunks) if chunks else torch.empty(0, dtype=dtype)
        recv = torch.empty(sum(output_counts), dtype=dtype)
        dist.all_to_all_single(recv, send, output_split_sizes=output_counts,
                               input_split_sizes=input_counts, group=self.group)
        return recv

    def _send_origin_tensors(self, values, dtype):
        chunks = []
        for owner in range(self.world):
            parts = []
            for spec, value in zip(self.specs[self.rank], values, strict=True):
                start, end = _slice(spec['numel'], owner, self.world)
                parts.append(value[start:end])
            chunks.append(torch.cat(parts) if parts else torch.empty(0, dtype=dtype))
        counts = [sum(self._origin_counts(origin, self.rank)) for origin in range(self.world)]
        recv = self._exchange(chunks, counts, dtype)
        decoded, offset = [], 0
        for origin in range(self.world):
            tensors = []
            for n in self._origin_counts(origin, self.rank):
                tensors.append(recv[offset:offset+n]); offset += n
            decoded.append(tensors)
        return decoded

    @torch.no_grad()
    def step(self, gradients):
        error = None
        try:
            if set(gradients) != {p.name for p in self.parameters}:
                raise ValueError('one gradient entry per parameter is required')
            for p in self.parameters:
                grad = gradients[p.name]
                if grad is not None and (grad.device.type != 'cpu' or grad.dtype != torch.float32
                                         or not grad.is_contiguous() or grad.shape != p.value.shape):
                    raise ValueError('gradients must match parameter shape and use contiguous CPU FP32')
        except Exception as exc:
            error = str(exc)
        self._preflight(error)
        active = {p.name: gradients[p.name] is not None for p in self.parameters}
        all_active = [None] * self.world
        dist.all_gather_object(all_active, active, group=self.group)
        payload = [gradients[p.name].view(-1) if active[p.name] else torch.zeros(p.value.numel())
                   for p in self.parameters]
        grads = self._send_origin_tensors(payload, torch.float32)
        for origin, tensors in enumerate(grads):
            for spec, tensor in zip(self.specs[origin], tensors, strict=True):
                key = (origin, spec['name'])
                if key not in self._owner_state:
                    continue
                master, optim = self._owner_state[key]
                master.grad = tensor.clone() if all_active[origin][spec['name']] else None
                optim.step()
                master.grad = None
        chunks = []
        for origin in range(self.world):
            parts = []
            for spec in self.specs[origin]:
                state = self._owner_state.get((origin, spec['name']))
                parts.append(state[0].detach().to(torch.bfloat16) if state is not None
                             else torch.empty(0, dtype=torch.bfloat16))
            chunks.append(torch.cat(parts) if parts else torch.empty(0, dtype=torch.bfloat16))
        counts = [sum(self._origin_counts(self.rank, owner)) for owner in range(self.world)]
        recv = self._exchange(chunks, counts, torch.bfloat16)
        offset = 0
        for owner in range(self.world):
            for p in self.parameters:
                start, end = _slice(p.value.numel(), owner, self.world)
                n = end - start
                p.value.view(-1)[start:end].copy_(recv[offset:offset+n])
                offset += n
