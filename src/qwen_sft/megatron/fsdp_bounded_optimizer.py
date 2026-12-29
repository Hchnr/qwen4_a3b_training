"""Experimental bounded-gradient CPU AdamW; not connected to production.

Split updates are not proven equivalent for all CPU vector widths and shard
sizes. The caller must perform the global finite/clip/skip decision first.
Partial failure invalidates this optimizer and requires process restart.
"""
import torch

from qwen_sft.megatron.fsdp_optimizer import CPUShardAdamW, _local, _transfer


class BucketedCPUShardAdamW(CPUShardAdamW):
    def __init__(self, *args, bucket_bytes=1 << 30, pageable_master=True,
                 progress=None, progress_bytes=4 << 30, **kwargs):
        super().__init__(*args, **kwargs)
        if type(bucket_bytes) is not int or bucket_bytes < 4 or bucket_bytes % 4:
            raise ValueError('bucket_bytes must be a positive FP32-aligned limit')
        self.bucket_bytes = bucket_bytes
        self.pageable_master = pageable_master
        self.poisoned = False
        self.peak_staging_bytes = 0
        self.progress = progress
        self.progress_bytes = progress_bytes
        self.allocated_bytes = {'master': 0, 'exp_avg': 0, 'exp_avg_sq': 0, 'grad_staging': 0}
        self._next_progress = {key: progress_bytes for key in self.allocated_bytes}

    def _record(self, phase, *, key=None, delta=0, **fields):
        if key is not None:
            self.allocated_bytes[key] += delta
            if self.allocated_bytes[key] < self._next_progress[key]:
                return
            self._next_progress[key] = self.allocated_bytes[key] + self.progress_bytes
        if self.progress is not None:
            self.progress({'phase': phase, 'allocated_bytes': dict(self.allocated_bytes), **fields})

    @torch.no_grad()
    def initialize(self, *, loading=False):
        if self.poisoned:
            raise RuntimeError('partial bucket update: reload the last complete checkpoint')
        if self._cpu_optimizer is not None:
            return
        try:
            self._initialize_unchecked(loading=loading)
        except BaseException:
            self.poisoned = True
            raise

    def _initialize_unchecked(self, *, loading=False):
        self._record('initialize_start', loading=loading, pageable_master=self.pageable_master)
        cpu_groups = []
        for group in self.param_groups:
            cpu_parameters = []
            for parameter in group['params']:
                local = _local(parameter)
                if not local.numel():
                    continue
                if local.dtype != torch.bfloat16 or not local.is_contiguous():
                    raise ValueError('CPU AdamW requires contiguous BF16 native FSDP weight shards')
                master = torch.empty(local.shape, dtype=torch.float32, device='cpu',
                                     pin_memory=local.is_cuda and not self.pageable_master)
                self._record('master_allocating', key='master', delta=master.numel() * master.element_size())
                if not loading:
                    _transfer(master, local)
                self.state[parameter]['master_param'] = master
                cpu_parameters.append(master)
            cpu_groups.append({**group, 'params': cpu_parameters})
        self._wait_for_transfers()
        self._cpu_optimizer = torch.optim.AdamW(cpu_groups, fused=True)
        for state in self.state.values():
            master = state['master_param']
            state['step'] = torch.zeros((), dtype=torch.float32, device='cpu')
            state['exp_avg'] = torch.zeros_like(master, pin_memory=False)
            self._record('first_moment_allocating', key='exp_avg', delta=master.numel() * master.element_size())
            state['exp_avg_sq'] = torch.zeros_like(master, pin_memory=False)
            self._record('second_moment_allocating', key='exp_avg_sq', delta=master.numel() * master.element_size())
            self._cpu_optimizer.state[master] = {key: state[key] for key in ('step', 'exp_avg', 'exp_avg_sq')}
        self._record('initialize_complete', loading=loading)

    @torch.no_grad()
    def step(self, closure=None):
        if self.poisoned:
            raise RuntimeError('partial bucket update: reload the last complete checkpoint')
        if closure is not None:
            raise ValueError('CPU AdamW does not support a step closure')
        # Check the entire local set before updating any bucket. Global finite
        # checks and clipping remain the caller's responsibility.
        for group in self.param_groups:
            for parameter in group['params']:
                grad = parameter.grad
                if grad is not None:
                    local = _local(grad)
                    if (local.dtype != torch.float32 or local.shape != _local(parameter).shape
                            or not local.is_contiguous()):
                        raise ValueError('CPU AdamW requires matching native FP32 gradient shards')
                    if local.numel() * 4 > self.bucket_bytes and (
                        group.get('amsgrad', False) or group.get('maximize', False)
                        or group.get('capturable', False) or group.get('differentiable', False)
                        or group.get('fused', True) is False
                    ):
                        raise ValueError('split CPU AdamW supports only ordinary fused AdamW')
        # Once initialization begins, any error can leave allocated states or
        # an in-flight transfer. Reject further use and checkpointing.
        self.initialize()
        self.poisoned = True
        cpu_groups = self._cpu_optimizer.param_groups
        originals = [group['params'] for group in cpu_groups]
        for source, target in zip(self.param_groups, cpu_groups, strict=True):
            for key in ('lr', 'weight_decay', 'betas', 'eps'):
                target[key] = source[key]
            target['params'] = []
        self._record('bucket_updates_start')
        try:
            for index, group in enumerate(self.param_groups):
                bucket, elements = [], 0

                def flush():
                    if not bucket:
                        return
                    pinned = any(_local(parameter.grad).is_cuda for parameter in bucket)
                    staging = torch.empty(elements, dtype=torch.float32, device='cpu', pin_memory=pinned)
                    self.peak_staging_bytes = max(self.peak_staging_bytes, staging.numel() * 4)
                    self.allocated_bytes['grad_staging'] = staging.numel() * 4
                    self._record('bucket_start', optimizer_group=index, staging_bytes=staging.numel() * 4)
                    masters, offset = [], 0
                    for parameter in bucket:
                        grad = _local(parameter.grad)
                        master = self.state[parameter]['master_param']
                        view = staging[offset:offset + grad.numel()].view(grad.shape)
                        _transfer(view, grad)
                        master.grad = view
                        masters.append(master)
                        offset += grad.numel()
                    self._wait_for_transfers()
                    cpu_groups[index]['params'] = masters
                    try:
                        self._cpu_optimizer.step()
                    finally:
                        cpu_groups[index]['params'] = []
                        for master in masters:
                            master.grad = None
                    for parameter, master in zip(bucket, masters, strict=True):
                        _transfer(_local(parameter), master)
                    self._wait_for_transfers()
                    self.allocated_bytes['grad_staging'] = 0
                    self._record('bucket_complete', optimizer_group=index)

                for parameter in group['params']:
                    if parameter.grad is None or parameter not in self.state:
                        continue
                    count = _local(parameter.grad).numel()
                    if count * 4 > self.bucket_bytes:
                        flush()
                        bucket, elements = [], 0
                        self._step_large_parameter(parameter, group)
                        continue
                    if bucket and (elements + count) * 4 > self.bucket_bytes:
                        flush()
                        bucket, elements = [], 0
                    bucket.append(parameter)
                    elements += count
                flush()
            self._record('bucket_updates_complete', peak_staging_bytes=self.peak_staging_bytes)
        finally:
            for group, original in zip(cpu_groups, originals, strict=True):
                group['params'] = original
            for state in self.state.values():
                state['master_param'].grad = None
        self.poisoned = False

    def _step_large_parameter(self, parameter, group):
        """Update slices with one shared logical Adam step and bounded staging."""
        state = self.state[parameter]
        master = state['master_param'].view(-1)
        grad = _local(parameter.grad).view(-1)
        model = _local(parameter).view(-1)
        avg, avg_sq = state['exp_avg'].view(-1), state['exp_avg_sq'].view(-1)
        cap = self.bucket_bytes // 4
        staging = torch.empty(cap, dtype=torch.float32, device='cpu', pin_memory=grad.is_cuda)
        self.peak_staging_bytes = max(self.peak_staging_bytes, staging.numel() * 4)
        self.allocated_bytes['grad_staging'] = staging.numel() * 4
        self._record('large_shard_start', staging_bytes=staging.numel() * 4)
        for start in range(0, grad.numel(), cap):
            end = min(start + cap, grad.numel())
            chunk = slice(start, end)
            scratch = staging[:end - start]
            _transfer(scratch, grad[chunk])
            self._wait_for_transfers()
            # Functional AdamW increments its step tensor on each call. Each
            # slice must see the same pre-update step; publish it only once.
            slice_step = state['step'].clone()
            beta1, beta2 = group['betas']
            torch.optim._functional.adamw(
                [master[chunk]], [scratch], [avg[chunk]], [avg_sq[chunk]], [], [slice_step],
                foreach=False, capturable=False, differentiable=False, fused=True,
                amsgrad=False, beta1=beta1, beta2=beta2, lr=group['lr'],
                weight_decay=group['weight_decay'], eps=group['eps'], maximize=False,
            )
            _transfer(model[chunk], master[chunk])
            self._wait_for_transfers()
        state['step'].add_(1)
        self.allocated_bytes['grad_staging'] = 0
        self._record('large_shard_complete')

    def local_checkpoint_state(self, names, *, loading):
        if self.poisoned:
            raise RuntimeError('partial bucket update cannot be checkpointed')
        try:
            return super().local_checkpoint_state(names, loading=loading)
        except BaseException:
            self.poisoned = True
            raise

    def state_dict(self):
        if self.poisoned:
            raise RuntimeError('partial bucket update cannot be checkpointed')
        return super().state_dict()

    def load_state_dict(self, state_dict):
        if self.poisoned:
            raise RuntimeError('partial bucket update cannot be restored in place')
        raise RuntimeError('bounded CPU AdamW requires rank-local checkpoint restoration')

    def load_local_checkpoint_state(self, states, names):
        if self.poisoned:
            raise RuntimeError('partial bucket update cannot be restored in place')
        try:
            return super().load_local_checkpoint_state(states, names)
        except BaseException:
            self.poisoned = True
            raise
