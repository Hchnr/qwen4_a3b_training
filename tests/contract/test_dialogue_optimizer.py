import os
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from qwen_sft.config import TrainingSettings
from qwen_sft.megatron.dialogue_optimizer import configure_dialogue_optimizer, _dialogue_overrides


@skipUnless(os.getenv("QWEN_MEGATRON_CPU_CONTRACT") == "1", "pinned Megatron CPU contract")
class DialogueOptimizerTest(TestCase):
    def test_megatron_groups_and_cosine_schedule(self):
        import torch
        from megatron.core.optimizer import OptimizerConfig, _get_param_groups, get_standard_config_overrides
        from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
        from megatron.training.config.training_config import SchedulerConfig

        train = TrainingSettings(
            global_batch_size=64, train_iters=1000, lr=2e-5, min_lr=2e-6, vision_lr=2e-6,
            adam_beta1=0.9, adam_beta2=0.95, adam_eps=1e-8, weight_decay=0.1,
            weight_decay_all_params=True, lr_decay_style="cosine",
        )
        config = OptimizerConfig(lr=train.lr, min_lr=train.min_lr, bf16=True)
        schedule = SchedulerConfig(override_opt_param_scheduler=True)
        configure_dialogue_optimizer(config, schedule, train)
        self.assertFalse(schedule.override_opt_param_scheduler)
        self.assertFalse(schedule.use_checkpoint_opt_param_scheduler)
        self.assertEqual((config.adam_beta1, config.adam_beta2, config.adam_eps), (0.9, 0.95, 1e-8))
        self.assertEqual((schedule.start_weight_decay, schedule.end_weight_decay), (0.1, 0.1))

        model = torch.nn.Module()
        model.language_model = torch.nn.Linear(3, 4)
        model.vision_model = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.LayerNorm(2))
        params = {id(p): name for name, p in model.named_parameters()}
        with TemporaryDirectory() as tmp:
            torch.distributed.init_process_group("gloo", init_method=f"file://{tmp}/pg", rank=0, world_size=1)
            try:
                defaults = get_standard_config_overrides(config)
                overrides = _dialogue_overrides(
                    [model], config, defaults, vision_lr=train.vision_lr, weight_decay_all_params=True,
                )
                groups = _get_param_groups([model], config, overrides)
                self.assertEqual(len(groups), 2)
                for group in groups:
                    names = {params[id(p)] for p in group["params"]}
                    prefix = "vision_model." if group["max_lr"] == train.vision_lr else "language_model."
                    self.assertEqual(names, {name for name in params.values() if name.startswith(prefix)})
                    self.assertEqual(group["wd_mult"], 1.0)
                optimizer = torch.optim.AdamW(groups, lr=config.lr)
                scheduler = OptimizerParamScheduler(
                    optimizer, init_lr=schedule.lr_warmup_init, max_lr=config.lr, min_lr=config.min_lr,
                    lr_warmup_steps=100, lr_decay_steps=1000, lr_decay_style=schedule.lr_decay_style,
                    start_wd=schedule.start_weight_decay, end_wd=schedule.end_weight_decay,
                    wd_incr_steps=1000, wd_incr_style=schedule.weight_decay_incr_style,
                )
                for steps in (50, 50, 450, 450):
                    scheduler.step(steps)
                    self.assertAlmostEqual(min(group["lr"] for group in optimizer.param_groups),
                                           0.1 * max(group["lr"] for group in optimizer.param_groups))
                self.assertAlmostEqual(max(group["lr"] for group in optimizer.param_groups), 2e-6)
                self.assertAlmostEqual(min(group["lr"] for group in optimizer.param_groups), 2e-7)
                self.assertTrue(all(group["weight_decay"] == 0.1 for group in optimizer.param_groups))
                self.assertEqual(get_standard_config_overrides(config), defaults)
            finally:
                torch.distributed.destroy_process_group()

    def test_resume_keeps_vision_group_at_one_tenth_of_language_lr(self):
        import torch
        from megatron.core.optimizer import OptimizerConfig
        from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
        from megatron.training.config.training_config import SchedulerConfig

        train = TrainingSettings(global_batch_size=896, train_iters=1070, lr=2e-5, min_lr=2e-7,
                                 vision_lr=2e-6, weight_decay=0.1, lr_decay_style="cosine")
        cfg = OptimizerConfig(lr=train.lr, min_lr=train.min_lr, bf16=True)
        policy = SchedulerConfig(override_opt_param_scheduler=True)
        configure_dialogue_optimizer(cfg, policy, train)
        self.assertFalse(policy.override_opt_param_scheduler)

        def create():
            groups = [{"params": [torch.nn.Parameter(torch.zeros(1))], "max_lr": lr,
                       "min_lr": lr * (cfg.min_lr / cfg.lr)} for lr in (train.lr, train.vision_lr)]
            optimizer = torch.optim.AdamW(groups, lr=cfg.lr)
            scheduler = OptimizerParamScheduler(
                optimizer, init_lr=policy.lr_warmup_init, max_lr=cfg.lr, min_lr=cfg.min_lr,
                lr_warmup_steps=100 * 896, lr_decay_steps=1070 * 896, lr_decay_style=policy.lr_decay_style,
                start_wd=0.1, end_wd=0.1, wd_incr_steps=1070 * 896, wd_incr_style="constant",
                override_opt_param_scheduler=policy.override_opt_param_scheduler,
                use_checkpoint_opt_param_scheduler=policy.use_checkpoint_opt_param_scheduler,
            )
            return optimizer, scheduler

        reference, first = create()
        first.step(600 * 896)
        restored, resumed = create()
        restored.load_state_dict(reference.state_dict())
        resumed.load_state_dict(first.state_dict())
        for step in (600, 601, 950, 1070):
            for scheduler in (first, resumed):
                scheduler.step(step * 896 - scheduler.num_steps)
            rates = [group["lr"] for group in restored.param_groups]
            self.assertEqual(rates, [group["lr"] for group in reference.param_groups])
            self.assertAlmostEqual(rates[1] / rates[0], 0.1)
