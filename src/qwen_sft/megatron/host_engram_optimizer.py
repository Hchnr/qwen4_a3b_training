"""Keep the EP-owned Engram parameters on CPU while using native optimizer scheduling."""

from weakref import ref

import torch
import torch.distributed as dist
from megatron.core.dist_checkpointing.mapping import ShardedTensor
from megatron.core.optimizer.optimizer import ChainedOptimizer, MegatronOptimizer


def clip_host_engram_gradients(native_clip, parameters, max_norm, total_norm, use_decoupled_grad=False):
    """Apply native clipping's coefficient to the isolated host child."""
    params = [parameters] if isinstance(parameters, torch.Tensor) else parameters
    owner_ref = getattr(params[0], "_qwen_sft_host_engram", None) if len(params) == 1 else None
    if owner_ref is None:
        return native_clip(parameters, max_norm, total_norm, use_decoupled_grad)

    if isinstance(total_norm, torch.Tensor):
        # Use the same division and single FP32 rounding as Megatron clips GPU shards with.
        numerator = torch.full_like(total_norm, max_norm) if total_norm.dtype == torch.float64 else max_norm
        coefficient = (numerator / (total_norm + 1.0e-6)).clamp_max_(1.0).float().item()
    else:
        coefficient = min(max_norm / (total_norm + 1.0e-6), 1.0)
    if coefficient != 1.0:
        owner_ref().scale_gradients(coefficient)


class HostEngramOptimizer(MegatronOptimizer):
    """One dense fused FP32 CPU AdamW shard in Megatron's optimizer chain."""

    requires_individual_grad_stats = True

    def __init__(self, owner, config, *, ep_group, reduction_device, zero_weight_decay=False):
        master, gradient, checkpoint_weight = owner.master, owner.gradient, owner.checkpoint_weight
        if any(tensor.device.type != "cpu" or tensor.shape != master.shape
               for tensor in (master, gradient, checkpoint_weight)):
            raise ValueError("Host Engram requires one CPU owner shard per tensor of the same shape")
        if (
            not isinstance(master, torch.nn.Parameter)
            or master.ndim != 2
            or master.dtype != torch.float32
            or gradient.dtype != torch.float32
            or checkpoint_weight.dtype != torch.bfloat16
        ):
            raise ValueError("Host Engram requires an FP32 master and gradient with a BF16 checkpoint weight")
        if config.optimizer != "adam" or not config.decoupled_weight_decay or not config.bf16:
            raise ValueError("Host Engram requires BF16 training with AdamW")
        if config.dsa_indexer_clip_grad is not None:
            raise ValueError("Host Engram requires a single global gradient clipping norm")

        self.zero_weight_decay = zero_weight_decay
        optimizer = torch.optim.AdamW(
            [master], lr=config.lr, weight_decay=0.0 if zero_weight_decay else config.weight_decay,
            betas=(config.adam_beta1, config.adam_beta2), eps=config.adam_eps, fused=True,
        )
        group = optimizer.param_groups[0]
        group.update(
            max_lr=config.decoupled_lr if config.decoupled_lr is not None else config.lr,
            min_lr=config.decoupled_min_lr if config.decoupled_min_lr is not None else config.min_lr,
            is_decoupled_lr=config.decoupled_lr is not None,
            default_config=config.decoupled_lr is None,
            lr_mult=1.0,
            wd_mult=0.0 if zero_weight_decay else 1.0,
        )
        super().__init__(optimizer, config)
        self.is_stub_optimizer = False
        self.owner = owner
        self.grad_stats_parallel_group = ep_group
        self._reduction_device = torch.device(reduction_device)
        self._loss_scale = torch.ones(1, device=self._reduction_device, dtype=torch.float32)
        self._global_norm = None
        master._qwen_sft_host_engram = ref(owner)

    def get_loss_scale(self):
        return self._loss_scale

    @torch.no_grad()
    def zero_grad(self, set_to_none=True):
        # Even an owner that received no routes must advance dense AdamW history.
        self.owner.clear_gradients()
        self.owner.master.grad = self.owner.gradient
        self._global_norm = None

    @torch.no_grad()
    def prepare_grads(self):
        norm_squared = torch.linalg.vector_norm(self.owner.touched_gradient()).square().to(self._reduction_device)
        if self.grad_stats_parallel_group is not None:
            dist.all_reduce(norm_squared, group=self.grad_stats_parallel_group)
        self._global_norm = norm_squared.sqrt_()
        return not bool(self._global_norm.isfinite().item())

    def get_grad_norm(self):
        if self._global_norm is None:
            raise RuntimeError("Prepare the host Engram gradients before reading their norm")
        return self._global_norm

    def has_grad_norm_group(self, grad_norm_group):
        # The Engram owner only participates in the ordinary, shared clipping norm.
        return False

    @torch.no_grad()
    def count_zeros(self):
        count = (self.owner.gradient.numel() - torch.count_nonzero(self.owner.touched_gradient())).to(
            self._reduction_device
        )
        if self.grad_stats_parallel_group is not None:
            dist.all_reduce(count, group=self.grad_stats_parallel_group)
        return count.item()

    @torch.no_grad()
    def step_with_ready_grads(self):
        self.optimizer.step()
        # Megatron aligns optimizer group counters when saving and loading the chain.
        self.param_groups[0]["step"] = int(self.optimizer.state[self.owner.master]["step"].item())
        return True

    def step(self):
        raise RuntimeError("Schedule the host Engram optimizer through Megatron's ChainedOptimizer")

    @torch.no_grad()
    def reload_model_params(self, state_dict=None):
        self.owner.master.copy_(self.owner.checkpoint_weight)

    def _moments(self):
        master = self.owner.master
        state = self.optimizer.state[master]
        if not state:
            state.update(step=torch.zeros((), dtype=torch.float32, device="cpu"),
                         exp_avg=torch.zeros_like(master), exp_avg_sq=torch.zeros_like(master))
        return state

    def state_dict(self):
        group = {key: value for key, value in self.param_groups[0].items() if key != "params"}
        state = self._moments()
        return {
            "param_group": group,
            "step": int(state["step"].item()),
            "master_param": self.owner.master.detach(),
            "exp_avg": state["exp_avg"],
            "exp_avg_sq": state["exp_avg_sq"],
        }

    def sharded_state_dict(self, model_sharded_state_dict, is_loading=False, metadata=None):
        state = self.state_dict()
        group = self.grad_stats_parallel_group
        ep_rank, ep_size = (group.rank(), group.size()) if group is not None else (0, 1)
        for key in ("master_param", "exp_avg", "exp_avg_sq"):
            state[key] = ShardedTensor.from_rank_offsets(
                f"host_engram.{key}", state[key], (0, ep_rank, ep_size),
            )
        return state

    @torch.no_grad()
    def load_state_dict(self, state_dict):
        expected = {"param_group", "step", "master_param", "exp_avg", "exp_avg_sq"}
        if state_dict.keys() != expected or type(state_dict["step"]) is not int or state_dict["step"] < 0:
            raise ValueError("Invalid host Engram optimizer checkpoint")
        step = state_dict["step"]
        group = state_dict["param_group"]
        if not isinstance(group, dict) or "params" in group or ("step" in group and group["step"] != step):
            raise ValueError("Invalid host Engram optimizer group in checkpoint")
        if self.zero_weight_decay and (group.get("weight_decay") != 0.0 or group.get("wd_mult") != 0.0):
            raise ValueError("Host Engram checkpoint violates zero weight decay")
        state = self._moments()
        shards = {"master_param": self.owner.master, "exp_avg": state["exp_avg"], "exp_avg_sq": state["exp_avg_sq"]}
        for key, dst in shards.items():
            source = state_dict[key]
            if (
                not isinstance(source, torch.Tensor)
                or source.shape != dst.shape
                or source.dtype != dst.dtype
                or source.device.type != "cpu"
            ):
                raise ValueError(f"Invalid host Engram owner shard for {key}")
        for key, dst in shards.items():
            if state_dict[key] is not dst:
                dst.copy_(state_dict[key])
        state["step"].fill_(step)
        self.param_groups[0].update(group)
        if step > 0:
            self.param_groups[0]["step"] = step
        else:
            self.param_groups[0].pop("step", None)


class FSDPHostEngramOptimizerChain(ChainedOptimizer):
    """Keep native FSDP optimizer state at the root of the DCP dictionary."""

    def sharded_state_dict(self, model_sharded_state_dict, is_loading=False, **kwargs):
        ordinary, host = self.chained_optimizers
        state = ordinary.sharded_state_dict(model_sharded_state_dict, is_loading, **kwargs)
        state["host_engram_owners"] = {str(dist.get_rank()): host.state_dict()}
        return state

    def load_state_dict(self, state_dict):
        ordinary, host = self.chained_optimizers
        state = state_dict.copy()
        host_state = state.pop("host_engram_owners")[str(dist.get_rank())]
        ordinary.load_state_dict(state)
        host.load_state_dict(host_state)
        self._synchronize_steps()
