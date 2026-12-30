from types import SimpleNamespace

import pytest
import torch

pytest.importorskip('megatron.core')
from qwen_sft.megatron.flash_next.cpu_optimizer_audit import CPUOptimizerAudit
from qwen_sft.megatron.flash_next.bucketed_cpu_adamw import BucketedCPUShardAdamW
from qwen_sft.megatron.fsdp_optimizer import CPUShardAdamW


def make_optimizer():
    class Parameter(torch.nn.Parameter):
        @property
        def grad(self):
            return getattr(self, '_fsdp_grad', None)

        @grad.setter
        def grad(self, value):
            self._fsdp_grad = value

    parameter = Parameter(torch.tensor([1., 2., 3., 4.], dtype=torch.bfloat16))
    owner = CPUShardAdamW([{'params': [parameter], 'weight_decay': .1}],
                          lr=.001, weight_decay=.1, betas=(.9, .95), eps=1e-8)
    wrapper = type('CPUFullyShardedOptimizer', (), {})()
    wrapper.optimizer = owner
    return parameter, owner, SimpleNamespace(chained_optimizers=[wrapper])


def test_live_cpu_owner_step_and_master_moments_are_audited():
    parameter, owner, wrapper = make_optimizer()
    audit = CPUOptimizerAudit(wrapper)
    assert audit.geometry[0]['max_local_shard_elements'] == 4
    assert audit.geometry[0]['max_local_fp32_gradient_bytes'] == 16
    audit.before_step()
    parameter.grad = torch.ones(4, dtype=torch.float32)
    owner.step()
    result = audit.after_step()
    sample, = result['samples']
    assert result['wrapper_class'] == 'CPUFullyShardedOptimizer'
    assert result['optimizer_class'] == 'CPUShardAdamW'
    assert sample['master_device'] == sample['moments_device'] == 'cpu'
    assert sample['master_dtype'] == sample['moments_dtype'] == 'torch.float32'
    assert sample['step'] == 1 and sample['master_changed_values'] == 4
    assert sample['first_moment_nonzero_values'] == sample['second_moment_nonzero_values'] == 4
    assert sample['baseline_source'] == 'bf16_model_shard'
    audit.before_step()
    parameter.grad = torch.ones(4, dtype=torch.float32)
    owner.step()
    assert audit.after_step()['samples'][0]['baseline_source'] == 'fp32_cpu_master'


def test_rejects_wrong_wrapper_or_missing_optimizer():
    _, owner, _ = make_optimizer()
    with pytest.raises(RuntimeError, match='CPUFullyShardedOptimizer'):
        CPUOptimizerAudit(SimpleNamespace(optimizer=owner))
    with pytest.raises(RuntimeError, match='CPUShardAdamW'):
        CPUOptimizerAudit(SimpleNamespace())


def test_rejects_wrong_moment_dtype_and_unadvanced_optimizer():
    parameter, owner, wrapper = make_optimizer()
    audit = CPUOptimizerAudit(wrapper)
    audit.before_step()
    owner.initialize()
    with pytest.raises(RuntimeError, match='No sampled shard advanced'):
        audit.after_step()
    owner.state[parameter]['exp_avg'] = torch.zeros(4, dtype=torch.float64)
    with pytest.raises(RuntimeError, match='exp_avg'):
        audit.after_step()


def test_bucketed_live_instance_checks_sync_mode_and_largest_local_shard():
    parameter = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
    options = dict(lr=.001, weight_decay=.1, betas=(.9, .95), eps=1e-8)
    owner = BucketedCPUShardAdamW([parameter], bucket_bytes=16, synchronize_preflight=True, **options)
    wrapper = type('CPUFullyShardedOptimizer', (), {})()
    wrapper.optimizer = owner
    audit = CPUOptimizerAudit(wrapper, expected_bucket_bytes=16)
    with pytest.raises(RuntimeError, match='differs from configured settings'):
        CPUOptimizerAudit(wrapper, expected_bucket_bytes=16, expected_overlap_transfers=True)
    assert audit.geometry[0]['max_local_fp32_gradient_bytes'] == 16
    owner.bucket_bytes = 8
    with pytest.raises(RuntimeError, match='exceeds configured bucket'):
        CPUOptimizerAudit(wrapper, expected_bucket_bytes=8)
    owner.bucket_bytes = 16
    owner.synchronize_preflight = False
    with pytest.raises(RuntimeError, match='differs from configured settings'):
        CPUOptimizerAudit(wrapper, expected_bucket_bytes=16)
