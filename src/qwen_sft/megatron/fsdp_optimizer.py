"""FP32 CPU AdamW over the optimizer shards owned by native Megatron FSDP v2."""

import math

import torch
from torch.distributed.tensor import DTensor


_TRANSFER_ELEMENTS = 1 << 24
CPU_ADAMW_OWNER_KEY = "cpu_adamw_owners"
QWEN4_CPU_ADAMW_OWNER_KEY = "qwen4_cpu_adamw_owners"


def _local(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _transfer(dst, src):
    if dst.shape != src.shape or not dst.is_contiguous() or not src.is_contiguous():
        raise ValueError("CPU AdamW requires matching contiguous native optimizer shards")
    asynchronous = dst.device != src.device
    if src.dtype == dst.dtype or src.numel() <= _TRANSFER_ELEMENTS:
        dst.copy_(src, non_blocking=asynchronous)
        return
    flat_dst, flat_src = dst.view(-1), src.view(-1)
    for start in range(0, src.numel(), _TRANSFER_ELEMENTS):
        chunk = slice(start, start + _TRANSFER_ELEMENTS)
        flat_dst[chunk].copy_(flat_src[chunk], non_blocking=asynchronous)


class CPUShardAdamW(torch.optim.Optimizer):
    """Keep FP32 weights and moments on CPU while native FSDP owns GPU shards."""

    def __init__(self, groups, *, lr, weight_decay, betas, eps):
        defaults = dict(lr=lr, weight_decay=weight_decay, betas=betas, eps=eps)
        super().__init__(groups, defaults)
        self._cpu_optimizer = None
        self._grad_buffers = {}

    @torch.no_grad()
    def initialize(self, *, loading=False):
        if self._cpu_optimizer is not None:
            return
        cpu_groups = []
        for group in self.param_groups:
            cpu_parameters = []
            for parameter in group["params"]:
                local = _local(parameter)
                if not local.numel():
                    continue
                if local.dtype != torch.bfloat16 or not local.is_contiguous():
                    raise ValueError("CPU AdamW requires contiguous BF16 native FSDP weight shards")
                master = torch.empty(local.shape, dtype=torch.float32, device="cpu", pin_memory=local.is_cuda)
                if not loading:
                    _transfer(master, local)
                self.state[parameter]["master_param"] = master
                cpu_parameters.append(master)
            cpu_groups.append({**group, "params": cpu_parameters})
        self._wait_for_transfers()
        self._cpu_optimizer = torch.optim.AdamW(cpu_groups, fused=True)
        for shard_state in self.state.values():
            master = shard_state["master_param"]
            shard_state["step"] = torch.zeros((), dtype=torch.float32, device="cpu")
            shard_state["exp_avg"] = torch.zeros_like(master, pin_memory=False)
            shard_state["exp_avg_sq"] = torch.zeros_like(master, pin_memory=False)
            self._cpu_optimizer.state[master] = {
                key: shard_state[key] for key in ("step", "exp_avg", "exp_avg_sq")
            }

    def _wait_for_transfers(self):
        # One trainer process owns one CUDA device. Use its current stream, which also
        # orders native FSDP's gradient consumption and compute-weight refresh.
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.is_cuda:
                    torch.cuda.current_stream(parameter.device).synchronize()
                    return

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("CPU AdamW does not support a step closure")
        self.initialize()
        updated = []
        try:
            for group, cpu_group in zip(self.param_groups, self._cpu_optimizer.param_groups, strict=True):
                for key in ("lr", "weight_decay", "betas", "eps"):
                    cpu_group[key] = group[key]
                for parameter in group["params"]:
                    shard_state = self.state.get(parameter)
                    if shard_state is None or parameter.grad is None:
                        continue
                    grad = _local(parameter.grad)
                    if grad.dtype != torch.float32:
                        raise ValueError("CPU AdamW requires the native FP32 FSDP gradient shard")
                    master = shard_state["master_param"]
                    if parameter not in self._grad_buffers:
                        self._grad_buffers[parameter] = torch.empty_like(master, pin_memory=grad.is_cuda)
                    master.grad = self._grad_buffers[parameter]
                    updated.append((parameter, master))
                    _transfer(master.grad, grad)
            self._wait_for_transfers()
            self._cpu_optimizer.step()
        finally:
            for _, master in updated:
                master.grad = None
        for parameter, master in updated:
            _transfer(_local(parameter), master)
        self._wait_for_transfers()

    def local_checkpoint_state(self, names, *, loading):
        self.initialize(loading=loading)
        return {names[parameter]: state for parameter, state in self.state.items()}

    @torch.no_grad()
    def load_local_checkpoint_state(self, states, names):
        destination = self.local_checkpoint_state(names, loading=True)
        if states.keys() != destination.keys():
            raise ValueError("CPU AdamW checkpoint optimizer-shard names differ from the current rank")
        for name, fields in destination.items():
            restored = states[name]
            if restored.keys() != fields.keys():
                raise ValueError(f"Incomplete CPU AdamW state for {name}")
            for key, tensor in fields.items():
                value = restored[key]
                if tensor.shape != value.shape or tensor.dtype != value.dtype:
                    raise ValueError(f"CPU AdamW checkpoint shard layout differs for {name}/{key}")
                if tensor is not value:
                    tensor.copy_(value)


def make_cpu_fsdp_optimizer(native_cls, *, owner_key, load_owner_key,
                            optimizer_factory=CPUShardAdamW, enforce_global_finite=False):
    """Reuse native FSDP gradient checks, clipping, and parameter refresh."""

    class CPUFullyShardedOptimizer(native_cls):
        def __init__(self, optimizer, config, grad_scaler, init_state_fn, *, model_chunks):
            if len(model_chunks) != 1:
                raise ValueError("Native FSDP CPU AdamW requires one model chunk per rank")
            if config.optimizer != "adam" or not config.decoupled_weight_decay or config.optimizer_cpu_offload:
                raise ValueError("Native FSDP CPU-shard updates require the explicit AdamW adapter")
            if not config.use_precision_aware_optimizer or config.main_params_rounding != "nearest":
                raise ValueError("Native FSDP CPU AdamW requires FP32 optimizer gradients and nearest rounding")
            if enforce_global_finite and (not math.isfinite(config.clip_grad) or config.clip_grad <= 0
                                          or config.dsa_indexer_clip_grad is not None):
                raise ValueError('bounded CPU optimizer requires ordinary positive global clipping')
            if optimizer is not None:
                optimizer = optimizer_factory(
                    optimizer.param_groups, lr=config.lr, weight_decay=config.weight_decay,
                    betas=(config.adam_beta1, config.adam_beta2), eps=config.adam_eps,
                )
            super().__init__(optimizer, config, grad_scaler, None, model_chunks=model_chunks)
            self._finite_norm_verified = False

        def prepare_grads(self):
            self._finite_norm_verified = False
            return super().prepare_grads()

        def get_grad_norm(self):
            if enforce_global_finite:
                error = None
                try:
                    if self.get_grad_stats_parallel_group() is not torch.distributed.group.WORLD:
                        raise ValueError('bounded CPU optimizer requires WORLD gradient norm')
                except Exception as exc:
                    error = f'{type(exc).__name__}: {exc}'
                failures = [None] * torch.distributed.get_world_size()
                torch.distributed.all_gather_object(failures, error)
                if any(failures):
                    raise RuntimeError(f'gradient norm group failed across WORLD: {failures}')
            norm = super().get_grad_norm()
            if enforce_global_finite:
                from .flash_next.optimizer_guard import require_finite_global_norm

                require_finite_global_norm(norm)
                self._finite_norm_verified = True
            return norm

        def step_with_ready_grads(self):
            if not enforce_global_finite:
                return super().step_with_ready_grads()
            tokens = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(tokens, self._finite_norm_verified)
            if not all(token is True for token in tokens):
                self.optimizer.poisoned = True
                self._finite_norm_verified = False
                raise RuntimeError('bounded CPU optimizer requires a finite WORLD norm on every rank before updates')
            error, result = None, None
            try:
                result = super().step_with_ready_grads()
                if not result:
                    raise RuntimeError('native FSDP optimizer did not report a successful update')
                if self.optimizer.poisoned or not self.optimizer.pending_global_commit:
                    raise RuntimeError('bounded optimizer did not leave a valid pending update')
            except Exception as exc:
                error = exc
            finally:
                self._finite_norm_verified = False
            try:
                failures = [None] * torch.distributed.get_world_size()
                torch.distributed.all_gather_object(
                    failures, None if error is None else f'{type(error).__name__}: {error}')
                if any(failures):
                    raise RuntimeError(f'bounded CPU optimizer update failed across WORLD: {failures}') from error
                self.optimizer.confirm_global_commit()
            except Exception:
                self.optimizer.poisoned = True
                raise
            return result

        def local_master_weight(self, parameter):
            self.optimizer.initialize()
            state = self.optimizer.state.get(parameter)
            return None if state is None else state["master_param"]

        def sharded_state_dict(self, model_sharded_state_dict, is_loading=False, metadata=None):
            owner = str(torch.distributed.get_rank())
            state = self.optimizer.local_checkpoint_state(self._param_to_fqn, loading=is_loading)
            # The strict project resume contract retains topology. Rank-qualified keys
            # keep CPU shards disjoint in DCP; native model preprocessing still handles
            # GPU model DTensors, renamed expert keys, SwiGLU, and packed GDN projections.
            return {"state": {}, "param_to_group_meta": self._param_to_group_meta(),
                    (load_owner_key if is_loading else owner_key): {owner: state}}

        def load_state_dict(self, state_dict):
            owner = str(torch.distributed.get_rank())
            groups = self._param_groups_from_group_meta(state_dict["param_to_group_meta"])
            self.optimizer.load_local_checkpoint_state(
                state_dict[load_owner_key][owner], self._param_to_fqn,
            )
            for group, restored in zip(self.optimizer.param_groups, groups, strict=True):
                group.update({key: value for key, value in restored.items() if key != "params"})

    return CPUFullyShardedOptimizer
