"""Non-synchronizing host phase timers for the pinned Megatron training loop."""

from __future__ import annotations

import importlib
from contextlib import ExitStack
from functools import wraps
from time import perf_counter
from unittest.mock import patch


def _timed(recorder, function, phase):
    @wraps(function)
    def timed(*args, **kwargs):
        if not recorder.active:
            return function(*args, **kwargs)
        start = perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            recorder.record(phase, perf_counter() - start)

    return timed


class _MegatronPhaseTiming:
    def __init__(self, recorder):
        self.recorder = recorder
        self.stack = ExitStack()

    def __enter__(self):
        from megatron.training import training

        recorder = self.recorder
        original_train_step = training.train_step

        @wraps(original_train_step)
        def timed_train_step(
            forward_step_func,
            data_iterator,
            model,
            optimizer,
            opt_param_scheduler,
            config,
            forward_backward_func,
            *args,
            **kwargs,
        ):
            if not recorder.active:
                return original_train_step(
                    forward_step_func, data_iterator, model, optimizer, opt_param_scheduler,
                    config, forward_backward_func, *args, **kwargs,
                )
            optimizer_step = _timed(recorder, optimizer.step, "optimizer_step")
            forward_backward = _timed(recorder, forward_backward_func, "forward_backward")
            start = perf_counter()
            try:
                with patch.object(optimizer, "step", optimizer_step):
                    return original_train_step(
                        forward_step_func, data_iterator, model, optimizer, opt_param_scheduler,
                        config, forward_backward, *args, **kwargs,
                    )
            finally:
                recorder.record("native_train_step", perf_counter() - start)

        self.stack.enter_context(patch.object(training, "train_step", timed_train_step))
        self._patch_module("torch.cuda", "empty_cache", "empty_cache")
        self._wrap_callable("torch", "_fused_adamw_", self._time_fused_adamw)
        self._patch_class_method("megatron.core.optimizer.cpu_offloading.hybrid_optimizer",
                                 "HybridDeviceOptimizer", "_set_sub_optimizer_grads", "optimizer_enqueue_d2h")
        self._patch_class_method("qwen_sft.megatron.fsdp_optimizer", "CPUShardAdamW",
                                 "_wait_for_transfers", "fsdp_cpu_transfer_wait")
        self._patch_class_method("qwen_sft.megatron.fsdp_optimizer", "CPUShardAdamW",
                                 "step", self._time_cpu_shard_step)
        self._patch_class_method("qwen_sft.data.loader", "TransactionalLoader", "__next__", "dataloader_next")
        self._patch_class_method("qwen_sft.data.bfd", "BFDLoader", "__next__", "dataloader_next")
        self._patch_class_method("qwen_sft.megatron.batch_broadcast", "TensorParallelBatchIterator",
                                 "__next__", "tp_batch_delivery")
        self._patch_module("qwen_sft.megatron.provider", "check_tensor_parallel_batch", "tp_batch_check")
        return self

    def __exit__(self, exc_type, exc, traceback):
        return self.stack.__exit__(exc_type, exc, traceback)

    def _patch_module(self, module_name: str, attribute: str, phase: str) -> None:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            return
        target = getattr(module, attribute, None)
        if target is None:
            return
        self.stack.enter_context(patch.object(module, attribute, _timed(self.recorder, target, phase)))

    def _wrap_callable(self, module_name: str, attribute: str, wrapper_factory) -> None:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            return
        target = getattr(module, attribute, None)
        if target is None:
            return
        self.stack.enter_context(patch.object(module, attribute, wrapper_factory(target)))

    def _patch_class_method(self, module_name: str, class_name: str, method: str, phase: str | None = None,
                            wrapper_factory=None) -> None:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            return
        cls = getattr(module, class_name, None)
        target = getattr(cls, method, None) if cls is not None else None
        if target is None:
            return
        replacement = wrapper_factory(target) if wrapper_factory is not None else _timed(self.recorder, target, phase)
        self.stack.enter_context(patch.object(cls, method, replacement))

    def _time_fused_adamw(self, target):
        recorder = self.recorder

        @wraps(target)
        def timed(params, *args, **kwargs):
            if not recorder.active or not params or params[0].device.type != "cpu":
                return target(params, *args, **kwargs)
            start = perf_counter()
            try:
                return target(params, *args, **kwargs)
            finally:
                recorder.record("cpu_adamw_fused", perf_counter() - start)

        return timed

    def _time_cpu_shard_step(self, target):
        recorder = self.recorder

        @wraps(target)
        def timed(optimizer, *args, **kwargs):
            if not recorder.active or getattr(optimizer, "_cpu_optimizer", None) is None:
                return target(optimizer, *args, **kwargs)
            cpu_step = _timed(recorder, optimizer._cpu_optimizer.step, "fsdp_cpu_adamw_compute")
            start = perf_counter()
            try:
                with patch.object(optimizer._cpu_optimizer, "step", cpu_step):
                    return target(optimizer, *args, **kwargs)
            finally:
                recorder.record("fsdp_cpu_shard_step", perf_counter() - start)

        return timed


def megatron_phase_timing(recorder):
    """Context manager installing phase timers around the pinned Megatron loop."""
    return _MegatronPhaseTiming(recorder)
