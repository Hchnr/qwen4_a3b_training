"""Grouped-FP32 AdamW ownership experiment; NOT a production FSDP optimizer.

The prototype runs on Gloo/CPU or NCCL/CUDA. It uses blocking Python metadata
collectives, full-sized communication buffers, and does not implement
checkpointing, recovery, bounded staging or integration with FSDP.
"""
import torch
import torch.distributed as dist

from tools.flash_next_optimizer_owner_mock import OwnerAdamWMock


class OwnerAdamWGroupedPrototype(OwnerAdamWMock):
    def __init__(self, parameters, *, device, group=None):
        if not dist.is_initialized():
            raise ValueError('requires an initialized process group')
        self.device = torch.device(device)
        backend = dist.get_backend(group)
        if (backend, self.device.type) not in (('gloo', 'cpu'), ('nccl', 'cuda')):
            raise ValueError('prototype requires Gloo/CPU or NCCL/CUDA')
        if self.device.type == 'cuda' and self.device.index != torch.cuda.current_device():
            raise ValueError('set the current CUDA device before NCCL metadata collectives')
        self.group = group
        self.rank = dist.get_rank(group)
        self.world = dist.get_world_size(group)
        self.parameters = list(parameters)
        self._owner_state = {}
        error = None
        try:
            names = [p.name for p in self.parameters]
            if not names or len(names) != len(set(names)) or not all(isinstance(n, str) and n for n in names):
                raise ValueError('parameter names must be nonempty and unique')
            for p in self.parameters:
                if p.value.device != self.device or p.value.dtype != torch.bfloat16 or not p.value.is_contiguous():
                    raise ValueError('parameters must be contiguous BF16 on the selected device')
        except Exception as exc:
            error = str(exc)
        self._preflight(error)
        metadata = [dict(name=p.name, numel=p.value.numel(), lr=p.lr, weight_decay=p.weight_decay,
                         betas=p.betas, eps=p.eps) for p in self.parameters]
        self.specs = [None] * self.world
        dist.all_gather_object(self.specs, metadata, group=self.group)
        weights = self._send_origin_tensors([p.value.view(-1) for p in self.parameters], torch.bfloat16)
        groups = {}
        for origin, tensors in enumerate(weights):
            for spec, tensor in zip(self.specs[origin], tensors, strict=True):
                if not tensor.numel():
                    continue
                master = torch.nn.Parameter(tensor.float().clone())
                key = (spec['lr'], spec['weight_decay'], tuple(spec['betas']), spec['eps'])
                groups.setdefault(key, []).append(master)
                self._owner_state[origin, spec['name']] = master
        grouped = [dict(params=params, lr=key[0], weight_decay=key[1], betas=key[2], eps=key[3])
                   for key, params in groups.items()]
        # Zero-sized ownership on a rank is possible for tiny test layouts.
        self._optimizer = torch.optim.AdamW(grouped, fused=True) if grouped else None

    def _exchange(self, chunks, output_counts, dtype):
        input_counts = [x.numel() for x in chunks]
        send = torch.cat(chunks) if chunks else torch.empty(0, dtype=dtype, device=self.device)
        recv = torch.empty(sum(output_counts), dtype=dtype, device=self.device)
        dist.all_to_all_single(recv, send, output_split_sizes=output_counts,
                               input_split_sizes=input_counts, group=self.group)
        return recv

    @torch.no_grad()
    def step(self, gradients):
        error = None
        try:
            if set(gradients) != {p.name for p in self.parameters}:
                raise ValueError('one gradient entry per parameter is required')
            for p in self.parameters:
                g = gradients[p.name]
                if g is not None and (g.device != self.device or g.dtype != torch.float32
                                      or not g.is_contiguous() or g.shape != p.value.shape):
                    raise ValueError('gradients must be contiguous FP32 on the selected device with matching shape')
        except Exception as exc:
            error = str(exc)
        self._preflight(error)
        active = {p.name: gradients[p.name] is not None for p in self.parameters}
        all_active = [None] * self.world
        dist.all_gather_object(all_active, active, group=self.group)
        payload = [gradients[p.name].view(-1) if active[p.name] else
                   torch.zeros(p.value.numel(), dtype=torch.float32, device=self.device)
                   for p in self.parameters]
        grads = self._send_origin_tensors(payload, torch.float32)
        for origin, tensors in enumerate(grads):
            for spec, tensor in zip(self.specs[origin], tensors, strict=True):
                master = self._owner_state.get((origin, spec['name']))
                if master is not None:
                    master.grad = tensor.clone() if all_active[origin][spec['name']] else None
        if self._optimizer is not None:
            self._optimizer.step()
            self._optimizer.zero_grad(set_to_none=True)
        chunks = []
        for origin in range(self.world):
            parts = []
            for spec in self.specs[origin]:
                master = self._owner_state.get((origin, spec['name']))
                parts.append(master.detach().bfloat16() if master is not None else
                             torch.empty(0, dtype=torch.bfloat16, device=self.device))
            chunks.append(torch.cat(parts))
        counts = [sum(self._origin_counts(self.rank, owner)) for owner in range(self.world)]
        recv = self._exchange(chunks, counts, torch.bfloat16)
        offset = 0
        from tools.flash_next_optimizer_owner_mock import _slice
        for owner in range(self.world):
            for p in self.parameters:
                start, end = _slice(p.value.numel(), owner, self.world)
                n = end - start
                p.value.view(-1)[start:end].copy_(recv[offset:offset+n])
                offset += n
