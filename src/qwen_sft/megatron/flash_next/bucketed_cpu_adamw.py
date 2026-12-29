"""Opt-in bounded-gradient CPU AdamW for frozen-Engram Flash-Next."""
import torch
import torch.distributed as dist

from qwen_sft.megatron.fsdp_optimizer import CPUShardAdamW, _local, _transfer
from .adamw_nvtx import AdamWAnnotations


class BucketedCPUShardAdamW(CPUShardAdamW):
    def __init__(self, *args, bucket_bytes=1 << 30, pageable_master=False,
                 progress=None, progress_bytes=4 << 30, synchronize_preflight=False,
                 overlap_transfers=False, **kwargs):
        super().__init__(*args, **kwargs)
        if type(bucket_bytes) is not int or bucket_bytes < 4 or bucket_bytes % 4:
            raise ValueError('bucket_bytes must be a positive FP32-aligned limit')
        if (type(pageable_master) is not bool or type(synchronize_preflight) is not bool
                or type(overlap_transfers) is not bool
                or type(progress_bytes) is not int or progress_bytes < 1):
            raise ValueError('invalid pageable master or progress interval')
        if overlap_transfers and pageable_master:
            raise ValueError('overlap requires pinned master parameters')
        self.bucket_bytes = bucket_bytes
        self.pageable_master = pageable_master
        self.synchronize_preflight = synchronize_preflight
        self.overlap_transfers = overlap_transfers
        self.poisoned = False
        self.pending_global_commit = False
        self.peak_staging_bytes = 0
        self._updated_since_report = 0
        self.updated_bytes = 0
        self.progress = progress
        self.progress_bytes = progress_bytes
        self.allocated_bytes = {'master': 0, 'exp_avg': 0, 'exp_avg_sq': 0, 'grad_staging': 0}
        self._next_progress = {key: progress_bytes for key in self.allocated_bytes}
        self._staging = None
        self._staging2 = None
        self._nvtx = AdamWAnnotations()

    def _build_overlap_buckets(self):
        from .cpu_adamw_overlap import Bucket, Shard

        result = []
        for index, group in enumerate(self.param_groups):
            bucket, elements = [], 0
            for parameter in group['params']:
                if parameter.grad is None or parameter not in self.state:
                    continue
                grad = _local(parameter.grad)
                if bucket and (elements + grad.numel()) * 4 > self.bucket_bytes:
                    result.append(Bucket(index, tuple(bucket)))
                    bucket, elements = [], 0
                bucket.append(Shard(_local(parameter), grad, self.state[parameter]['master_param']))
                elements += grad.numel()
            if bucket:
                result.append(Bucket(index, tuple(bucket)))
        return result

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
            raise RuntimeError('partial CPU AdamW operation: reload the last complete checkpoint')
        try:
            self._initialize(loading=loading)
        except Exception:
            self.poisoned = True
            raise

    def _initialize(self, *, loading=False):
        if self._cpu_optimizer is not None:
            return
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
        modes = [{key: group.get(key) for key in ('fused', 'foreach', 'differentiable', 'capturable')}
                 for group in self._cpu_optimizer.param_groups]
        self._record('initialize_complete', loading=loading, adamw_group_modes=modes)

    @torch.no_grad()
    def step(self, closure=None):
        # Check every rank before any state allocation or update. Global norm
        # validation and clipping remain the wrapper's responsibility.
        error = None
        overlap_buckets = None
        try:
            if self.poisoned or self.pending_global_commit:
                raise RuntimeError('partial bucket update: reload the last complete checkpoint')
            if closure is not None:
                raise ValueError('CPU AdamW does not support a step closure')
            for group in self.param_groups:
                for parameter in group['params']:
                    local = _local(parameter)
                    if local.numel() * 4 > self.bucket_bytes:
                        raise ValueError('one parameter shard exceeds the staging limit')
                    if local.numel() and (local.dtype != torch.bfloat16 or not local.is_contiguous()):
                        raise ValueError('CPU AdamW requires contiguous BF16 parameter shards')
                    grad = parameter.grad
                    if grad is not None:
                        grad = _local(grad)
                        if grad.dtype != torch.float32 or grad.shape != local.shape or not grad.is_contiguous():
                            raise ValueError('CPU AdamW requires matching contiguous FP32 gradient shards')
        except Exception as exc:
            error = exc
        if self.synchronize_preflight:
            if not dist.is_initialized():
                raise RuntimeError('bounded CPU optimizer requires an initialized WORLD group')
            failures = [None] * dist.get_world_size()
            with self._nvtx.span('world_shape_preflight'):
                dist.all_gather_object(failures, None if error is None else f'{type(error).__name__}: {error}')
            if any(failures):
                raise RuntimeError(f'bounded CPU optimizer preflight failed across WORLD: {failures}') from error
        elif error is not None:
            raise error
        error = None
        try:
            self.initialize()
            if self._staging is None and any(parameter.grad is not None for group in self.param_groups
                                             for parameter in group['params']):
                capacity = min(self.bucket_bytes // 4,
                               sum(_local(parameter).numel() for group in self.param_groups
                                   for parameter in group['params']))
                pinned = any(_local(parameter).is_cuda for group in self.param_groups for parameter in group['params'])
                self._staging = torch.empty(capacity, dtype=torch.float32, device='cpu', pin_memory=pinned)
                self.peak_staging_bytes = self._staging.numel() * 4
                self.allocated_bytes['grad_staging'] = self.peak_staging_bytes
                self._record('staging_allocated', staging_bytes=self.peak_staging_bytes, pinned=pinned)
            if self.overlap_transfers and self._staging is not None:
                if self._staging2 is None:
                    self._staging2 = torch.empty_like(self._staging, pin_memory=True)
                    self.peak_staging_bytes = (self._staging.numel() + self._staging2.numel()) * 4
                    self.allocated_bytes['grad_staging'] = self.peak_staging_bytes
                    self._record('overlap_staging_allocated', staging_bytes=self.peak_staging_bytes)
                from .cpu_adamw_overlap import _validate

                overlap_buckets = self._build_overlap_buckets()
                _validate(self._cpu_optimizer, overlap_buckets, [self._staging, self._staging2])
            self._record('bucket_updates_start')
        except Exception as exc:
            error = exc
        if self.synchronize_preflight:
            failures = [None] * dist.get_world_size()
            with self._nvtx.span('world_allocation_preflight'):
                dist.all_gather_object(failures, None if error is None else f'{type(error).__name__}: {error}')
            if any(failures):
                self.poisoned = True
                raise RuntimeError(f'bounded CPU optimizer allocation failed across WORLD: {failures}') from error
        elif error is not None:
            self.poisoned = True
            raise error
        cpu_groups = self._cpu_optimizer.param_groups
        originals = [group['params'] for group in cpu_groups]
        for source, target in zip(self.param_groups, cpu_groups, strict=True):
            for key in ('lr', 'weight_decay', 'betas', 'eps'):
                target[key] = source[key]
        self.poisoned = True
        self.pending_global_commit = self.synchronize_preflight
        if self.overlap_transfers:
            if overlap_buckets:
                from .cpu_adamw_overlap import _CudaRuntime, _execute

                def overlap_progress(bucket):
                    size = bucket.elements * 4
                    self._updated_since_report += size
                    self.updated_bytes += size
                    if self._updated_since_report >= self.progress_bytes:
                        self._record('buckets_progress', optimizer_group=bucket.group,
                                     updated_bytes=self.updated_bytes,
                                     peak_staging_bytes=self.peak_staging_bytes,
                                     h2d_may_be_pending=True)
                        self._updated_since_report = 0

                # Stronger than the baseline current-stream assumption: all
                # producer and reducer streams must finish before D2H begins.
                device = overlap_buckets[0].shards[0].weight.device
                with self._nvtx.span('producer_cuda_sync'):
                    torch.cuda.synchronize(device)
                runtime = _CudaRuntime(device)
                runtime.annotations = self._nvtx
                _execute(self._cpu_optimizer, overlap_buckets, [self._staging, self._staging2],
                         runtime, progress=overlap_progress,
                         annotations=self._nvtx)
            self._record('local_bucket_updates_complete', peak_staging_bytes=self.peak_staging_bytes,
                         world_committed=False)
            self.poisoned = False
            return
        for target in cpu_groups:
            target['params'] = []
        try:
            for index, group in enumerate(self.param_groups):
                bucket, elements = [], 0
                bucket_index = 0

                def flush():
                    nonlocal bucket_index
                    if not bucket:
                        return
                    staging = self._staging[:elements]
                    masters, offset = [], 0
                    with self._nvtx.span('d2h_enqueue', group=index, bucket=bucket_index):
                        for parameter in bucket:
                            grad = _local(parameter.grad)
                            master = self.state[parameter]['master_param']
                            view = staging[offset:offset + grad.numel()].view(grad.shape)
                            _transfer(view, grad)
                            master.grad = view
                            masters.append(master)
                            offset += grad.numel()
                    with self._nvtx.span('d2h_wait', group=index, bucket=bucket_index):
                        self._wait_for_transfers()
                    cpu_groups[index]['params'] = masters
                    try:
                        with self._nvtx.span('cpu_adam', group=index, bucket=bucket_index):
                            self._cpu_optimizer.step()
                    finally:
                        cpu_groups[index]['params'] = []
                        for master in masters:
                            master.grad = None
                    with self._nvtx.span('h2d_enqueue', group=index, bucket=bucket_index):
                        for parameter, master in zip(bucket, masters, strict=True):
                            _transfer(_local(parameter), master)
                    with self._nvtx.span('h2d_wait', group=index, bucket=bucket_index):
                        self._wait_for_transfers()
                    bucket_index += 1
                    self._updated_since_report += staging.numel() * 4
                    self.updated_bytes += staging.numel() * 4
                    if self._updated_since_report >= self.progress_bytes:
                        self._record('buckets_progress', optimizer_group=index,
                                     updated_bytes=self.updated_bytes,
                                     peak_staging_bytes=self.peak_staging_bytes)
                        self._updated_since_report = 0

                for parameter in group['params']:
                    if parameter.grad is None or parameter not in self.state:
                        continue
                    count = _local(parameter.grad).numel()
                    if bucket and (elements + count) * 4 > self.bucket_bytes:
                        flush()
                        bucket, elements = [], 0
                    bucket.append(parameter)
                    elements += count
                flush()
            self._record('local_bucket_updates_complete', peak_staging_bytes=self.peak_staging_bytes,
                         world_committed=False)
        finally:
            for group, original in zip(cpu_groups, originals, strict=True):
                group['params'] = original
            for state in self.state.values():
                state['master_param'].grad = None
        self.poisoned = False

    def local_checkpoint_state(self, names, *, loading):
        if self.poisoned or self.pending_global_commit:
            raise RuntimeError('partial bucket update cannot be checkpointed')
        return super().local_checkpoint_state(names, loading=loading)

    def state_dict(self):
        if self.poisoned or self.pending_global_commit:
            raise RuntimeError('partial bucket update cannot be checkpointed')
        return super().state_dict()

    def load_local_checkpoint_state(self, states, names):
        if self.poisoned or self.pending_global_commit:
            raise RuntimeError('partial CPU AdamW operation: reload in a fresh process')
        try:
            return super().load_local_checkpoint_state(states, names)
        except Exception:
            self.poisoned = True
            raise

    def confirm_global_commit(self):
        if self.poisoned or not self.pending_global_commit:
            raise RuntimeError('bounded optimizer has no successful pending update')
        self.pending_global_commit = False
