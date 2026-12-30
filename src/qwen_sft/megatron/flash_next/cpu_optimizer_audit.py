"""Bounded, read-only audit of the live Flash-Next CPU AdamW instance."""
import torch
from torch.distributed.tensor import DTensor

from qwen_sft.megatron.fsdp_optimizer import CPUShardAdamW


def _local(parameter):
    return parameter.to_local() if isinstance(parameter, DTensor) else parameter


def _sample(tensor):
    flat = _local(tensor).detach().reshape(-1)
    return flat[::max(1, flat.numel() // 256)][:256].to(device='cpu', dtype=torch.float32, copy=True)


class CPUOptimizerAudit:
    """Inspect live wrappers and at most 16 sampled shards per AdamW instance."""

    def __init__(self, optimizer, *, expected_bucket_bytes=None, expected_pageable_master=False,
                 expected_overlap_transfers=False):
        if type(expected_overlap_transfers) is not bool:
            raise ValueError('expected overlap mode must be boolean')
        if expected_bucket_bytes is not None:
            chain = getattr(optimizer, 'chained_optimizers', None)
            if chain is not None and len(chain) != 1:
                raise RuntimeError('bounded CPU optimizer requires exactly one optimizer wrapper per rank')
        pending, visited, owners, wrapper_owners = [optimizer], set(), [], {}
        while pending:
            current = pending.pop()
            if current is None or id(current) in visited:
                continue
            visited.add(id(current))
            if isinstance(current, CPUShardAdamW):
                owners.append(current)
            pending.extend(getattr(current, 'chained_optimizers', ()))
            child = getattr(current, 'optimizer', None)
            if isinstance(child, CPUShardAdamW) and type(current).__name__ == 'CPUFullyShardedOptimizer':
                wrapper_owners[id(child)] = current
            if child is not current:
                pending.append(child)
        if not owners:
            raise RuntimeError('Flash-Next requires the live CPUShardAdamW optimizer')
        if any(id(owner) not in wrapper_owners for owner in owners):
            raise RuntimeError('CPUShardAdamW requires the CPUFullyShardedOptimizer wrapper')
        if expected_bucket_bytes is not None:
            from .bucketed_cpu_adamw import BucketedCPUShardAdamW

            if (len(owners) != 1 or type(owners[0]) is not BucketedCPUShardAdamW
                    or owners[0].bucket_bytes != expected_bucket_bytes
                    or owners[0].pageable_master != expected_pageable_master
                    or owners[0].overlap_transfers != expected_overlap_transfers
                    or not owners[0].synchronize_preflight):
                raise RuntimeError('live bounded CPU optimizer differs from configured settings')
        self.owners = owners
        self.samples = []
        self.geometry = []
        for owner_index, owner in enumerate(owners):
            shards = [(parameter, _local(parameter).numel()) for group in owner.param_groups
                      for parameter in group['params']]
            if not shards:
                raise RuntimeError('CPUShardAdamW has no optimizer parameters')
            biggest, largest = max(shards, key=lambda item: item[1])
            names = getattr(wrapper_owners[id(owner)], '_param_to_fqn', {})
            self.geometry.append({'optimizer_index': owner_index, 'parameter_shards': len(shards),
                                  'local_shard_elements': sum(size for _, size in shards),
                                  'max_local_shard_elements': largest,
                                  'max_local_fp32_gradient_bytes': largest * 4,
                                  'max_shard_name': names.get(biggest)})
            if expected_bucket_bytes is not None and largest * 4 > expected_bucket_bytes:
                raise RuntimeError('optimizer local shard exceeds configured bucket bytes')
            # Prefer decay-bearing parameter shards; biases and inactive experts
            # may legitimately receive no update on a particular batch.
            groups = sorted(owner.param_groups, key=lambda group: bool(group.get('weight_decay', 0)), reverse=True)
            selected = 0
            for group in groups:
                for parameter in group['params']:
                    local = _local(parameter)
                    if local.numel() and local.dtype == torch.bfloat16:
                        self.samples.append((owner_index, owner, parameter))
                        selected += 1
                        if selected == 16:
                            break
                if selected == 16:
                    break
            if not selected:
                raise RuntimeError('CPUShardAdamW has no nonempty BF16 parameter shards')
        self.before = None

    def before_step(self):
        self.before = []
        for _, owner, parameter in self.samples:
            state = owner.state.get(parameter, {})
            master = state.get('master_param')
            # The fresh optimizer initializes lazily in its first step. Later
            # steps use its authoritative FP32 CPU master as the baseline.
            self.before.append((_sample(master if master is not None else parameter),
                                'fp32_cpu_master' if master is not None else 'bf16_model_shard'))

    def after_step(self):
        if self.before is None:
            raise RuntimeError('CPU optimizer audit has no pre-step baseline')
        results = []
        updated_owners = set()
        for (owner_index, owner, parameter), (before, before_source) in zip(self.samples, self.before, strict=True):
            state = owner.state.get(parameter, {})
            local = _local(parameter)
            for key in ('master_param', 'exp_avg', 'exp_avg_sq'):
                value = state.get(key)
                if (not isinstance(value, torch.Tensor) or value.device.type != 'cpu'
                        or value.dtype != torch.float32 or value.shape != local.shape):
                    raise RuntimeError(f'CPU AdamW {key} is not a matching FP32 CPU tensor')
            step = state.get('step')
            if not isinstance(step, torch.Tensor) or step.device.type != 'cpu' or step.numel() != 1:
                raise RuntimeError('CPU AdamW step must be a scalar CPU tensor')
            value = float(step.item())
            if not value.is_integer() or value < 0:
                raise RuntimeError('CPU AdamW step is invalid')
            if value > 0:
                updated_owners.add(owner_index)
            master = _sample(state['master_param'])
            first, second = _sample(state['exp_avg']), _sample(state['exp_avg_sq'])
            if not all(bool(torch.isfinite(x).all()) for x in (master, first, second)):
                raise RuntimeError('CPU AdamW sample contains non-finite values')
            results.append({'optimizer_index': owner_index, 'shard_shape': list(local.shape),
                            'master_device': 'cpu', 'master_dtype': 'torch.float32',
                            'moments_device': 'cpu', 'moments_dtype': 'torch.float32',
                            'step': int(value), 'baseline_source': before_source,
                            'sampled_values': master.numel(),
                            'master_changed_values': int(torch.count_nonzero(master != before)),
                            'first_moment_nonzero_values': int(torch.count_nonzero(first)),
                            'second_moment_nonzero_values': int(torch.count_nonzero(second))})
        if updated_owners != set(range(len(self.owners))):
            raise RuntimeError('No sampled shard advanced for one or more CPU AdamW optimizers')
        self.before = None
        return {'wrapper_class': 'CPUFullyShardedOptimizer', 'optimizer_class': type(self.owners[0]).__name__,
                'optimizer_instances': len(self.owners),
                'sampling_limit_per_optimizer': 16, 'samples': results}
