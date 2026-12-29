"""Flash-Next table uses zero decay even through optimizer restoration."""

import pytest


def test_zero_decay_survives_optimizer_state_restore():
    torch = pytest.importorskip('torch')
    pytest.importorskip('megatron.core.optimizer')
    from megatron.core.optimizer.optimizer_config import OptimizerConfig
    from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
    from qwen_sft.megatron.host_engram import HostEngramOwner
    from qwen_sft.megatron.host_engram_optimizer import HostEngramOptimizer

    config = OptimizerConfig(optimizer='adam', lr=0.025, min_lr=0.01, bf16=True, weight_decay=0.1)
    owner = HostEngramOwner(torch.ones((4, 3), dtype=torch.bfloat16))
    opt = HostEngramOptimizer(owner, config, ep_group=None, reduction_device='cpu', zero_weight_decay=True)
    opt.reload_model_params()
    assert opt.param_groups[0]['weight_decay'] == opt.param_groups[0]['wd_mult'] == 0.0
    schedule = OptimizerParamScheduler(opt, init_lr=config.lr, max_lr=config.lr, min_lr=config.min_lr,
                                       lr_warmup_steps=0, lr_decay_steps=10, lr_decay_style='linear',
                                       start_wd=0.0, end_wd=0.2, wd_incr_steps=10, wd_incr_style='linear')
    schedule.step(5)
    assert opt.param_groups[0]['weight_decay'] == opt.param_groups[0]['wd_mult'] == 0.0
    opt.zero_grad()
    opt.step_with_ready_grads()
    assert torch.equal(owner.master, torch.ones_like(owner.master))
    state = opt.state_dict()
    clone = HostEngramOptimizer(HostEngramOwner(torch.zeros((4, 3), dtype=torch.bfloat16)), config,
                                ep_group=None, reduction_device='cpu', zero_weight_decay=True)
    clone.load_state_dict(state)
    assert clone.param_groups[0]['weight_decay'] == clone.param_groups[0]['wd_mult'] == 0.0
    invalid = dict(state, param_group={**state['param_group'], 'wd_mult': 1.0})
    with pytest.raises(ValueError, match='zero weight decay'):
        clone.load_state_dict(invalid)
