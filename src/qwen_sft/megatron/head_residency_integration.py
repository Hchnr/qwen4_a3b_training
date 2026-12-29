"""Fail-closed, opt-in integration for the pinned Qwen3.5 head residency experiment."""
from contextlib import ExitStack, contextmanager
from functools import wraps
import math


def validate_isolated_horizon(iterations, environ):
    """Bound this branch to an explicitly authorized pilot or performance screen."""
    if environ.get('QWEN35_HEAD_RESIDENCY_PILOT') != '1':
        raise RuntimeError('Retained head requires explicit isolated pilot')
    if iterations in (1, 2, 3):
        if environ.get('QWEN35_HEAD_RESIDENCY_SCREEN24') is not None:
            raise RuntimeError('screen flag is only valid for 24 steps')
        return
    if iterations != 24 or environ.get('QWEN35_HEAD_RESIDENCY_SCREEN24') != '1':
        raise RuntimeError('Retained head requires explicit 24 step isolated screen')


class _OptimizerTransaction:
    """Protect one outer Megatron optimizer and its sole child/TE optimizer."""
    def __init__(self, guard, model, optimizer, child, raw):
        self.guard=guard;self.model=model;self.optimizer=optimizer;self.child=child;self.raw=raw
        self.buffer_cleared=False;self.zeroed=False;self.zero_inflight=False;self.child_step=False
        self.raw_step_count=0;self.child_step_count=0;self.closed=False
        guard.training_transaction=self
        self._install()

    def fail(self,message):
        self.guard.failed=True
        raise RuntimeError(f'head residency optimizer transaction: {message}')

    def _healthy(self):
        if self.closed or self.guard.failed:self.fail('closed or failed; rebuild model and optimizer')

    def before_forward(self):
        self._healthy()
        if not self.zeroed or self.zero_inflight:self.fail('forward requires a completed optimizer zero_grad')

    def before_buffer_zero(self):
        self._healthy()
        g=self.guard
        if self.buffer_cleared or self.zeroed or self.zero_inflight or g.pending or g.slot or g.ready or g.in_step:
            self.fail('zero_grad_buffer outside clean iteration boundary')

    def before_zero(self):
        self._healthy()
        g=self.guard
        if not self.buffer_cleared or self.zeroed or self.zero_inflight or g.pending or g.slot or g.ready or g.in_step:
            self.fail('zero_grad outside clean iteration boundary')
        self.zero_inflight=True

    def _patch(self,obj,name,wrapper):
        original=getattr(obj,name)
        @wraps(original)
        def guarded(*args,**kwargs):return wrapper(original,*args,**kwargs)
        setattr(obj,name,guarded)

    def _install(self):
        def buffer_zero(original,*args,**kwargs):
            self.before_buffer_zero()
            try:out=original(*args,**kwargs)
            except BaseException:self.guard.failed=True;raise
            self.buffer_cleared=True;return out
        def outer_zero(original,*args,**kwargs):
            self.before_zero()
            try:out=original(*args,**kwargs)
            except BaseException:self.guard.failed=True;raise
            finally:self.zero_inflight=False
            self.zeroed=True;return out
        def inner_zero(original,*args,**kwargs):
            self._healthy()
            if not self.zero_inflight:self.fail('inner zero_grad bypass')
            return original(*args,**kwargs)
        def forbidden_model_zero(_original,*_args,**_kwargs):
            self.fail('model.zero_grad is not supported')
        def outer_step(original,*args,**kwargs):
            self._healthy()
            if not self.zeroed:self.fail('step before zero_grad')
            self.guard.check_step();self.raw_step_count=0;self.child_step_count=0
            try:
                out=original(*args,**kwargs)
                if not isinstance(out,tuple) or len(out)!=3 or out[0] is not True:
                    self.fail('skipped, nonfinite, or malformed optimizer result')
                if self.raw_step_count!=1 or self.child_step_count!=1 or self.child_step:
                    self.fail('unexpected optimizer call topology')
            except BaseException:self.guard.failed=True;raise
            self.guard.finish_step();self.zeroed=False;self.buffer_cleared=False
            return out
        def outer_phase(original,*args,**kwargs):
            self._healthy()
            if not self.guard.in_step:self.fail('outer optimizer phase bypass')
            return original(*args,**kwargs)
        def checked_grad_norm(original,*args,**kwargs):
            self._healthy()
            if not self.guard.in_step:self.fail('gradient norm outside optimizer step')
            norm=original(*args,**kwargs)
            if not math.isfinite(float(norm)):
                self.fail('nonfinite gradient norm before clipping and update')
            return norm
        def child_step_ready(original,*args,**kwargs):
            self._healthy()
            if not self.guard.in_step or self.child_step:self.fail('child optimizer step bypass or reentry')
            self.child_step=True;self.child_step_count+=1
            try:return original(*args,**kwargs)
            except BaseException:self.guard.failed=True;raise
            finally:self.child_step=False
        def raw_step(original,*args,**kwargs):
            self._healthy()
            if not self.guard.in_step or not self.child_step:self.fail('TE optimizer step bypass')
            self.raw_step_count+=1
            if self.raw_step_count!=1:self.fail('repeated TE optimizer step')
            return original(*args,**kwargs)
        def forbidden_step(_original,*_args,**_kwargs):self.fail('direct child optimizer step is forbidden')
        self._patch(self.model,'zero_grad_buffer',buffer_zero)
        self._patch(self.model,'zero_grad',forbidden_model_zero)
        for module in self.model.module.modules():
            self._patch(module,'zero_grad',forbidden_model_zero)
        self._patch(self.optimizer,'zero_grad',outer_zero)
        self._patch(self.optimizer,'step',outer_step)
        self._patch(self.optimizer,'get_grad_norm',checked_grad_norm)
        for name in ('prepare_grads','step_with_ready_grads'):
            self._patch(self.optimizer,name,outer_phase)
        self._patch(self.child,'zero_grad',inner_zero)
        self._patch(self.child,'step',forbidden_step)
        self._patch(self.child,'prepare_grads',outer_phase)
        self._patch(self.child,'step_with_ready_grads',child_step_ready)
        self._patch(self.raw,'zero_grad',inner_zero)
        self._patch(self.raw,'step',raw_step)

    def check_train_step_result(self,result):
        self._healthy()
        if (not isinstance(result,tuple) or len(result)!=10 or result[1] or result[2] or result[3]
                or self.zeroed or self.buffer_cleared or self.guard.pending or self.guard.slot
                or self.guard.ready or self.guard.in_step):
            self.fail('rerun, skip, checkpoint, exit, or incomplete iteration')

    def close(self):
        self.closed=True;self.guard.failed=True


def validate_runtime_paths(config,callbacks):
    """Reject unsupported native save/eval/rerun paths before model construction."""
    from .callbacks import ActionTrainCallback
    checkpoint=config.checkpoint
    if checkpoint.save is not None or checkpoint.load is not None:
        raise ValueError('head residency forbids checkpoint save or resume')
    for name,value in vars(checkpoint).items():
        if ((name.startswith('save_') or name.startswith('non_persistent_save_')) and name.endswith('_interval')
                and name != 'save_interval' and value is not None):
            raise ValueError(f'head residency forbids diagnostic checkpoint interval {name}')
    if getattr(checkpoint,'ckpt_convert_save',None) is not None:
        raise ValueError('head residency forbids checkpoint conversion')
    if config.validation.eval_iters!=0 or str(config.rerun_state_machine.rerun_mode)!='disabled':
        raise ValueError('head residency forbids validation and rerun')
    if len(callbacks)!=1 or type(callbacks[0]) is not ActionTrainCallback:
        raise ValueError('head residency permits only the reviewed ActionTrainCallback')


def validate_initial_weights(config):
    """Require the actual FSDP pre-wrap checkpoint loader for this isolated pilot."""
    from functools import partial
    from pathlib import Path
    from .fsdp import prepare_fsdp_model
    from megatron.bridge.conversion.checkpoint import resolve_checkpoint_path

    hooks = [hook for hook in config.model.pre_wrap_hooks
             if isinstance(hook, partial) and hook.func is prepare_fsdp_model]
    if len(hooks) != 1 or hooks[0].keywords.get('init') is None:
        raise ValueError('head residency pilot requires exactly one initialized FSDP pre-wrap loader')
    if config.model.transformer.perform_initialization:
        raise ValueError('head residency pilot forbids random initialization')
    init = Path(hooks[0].keywords['init']).resolve(strict=True)
    if not init.is_dir() or not Path(resolve_checkpoint_path(init)).is_dir():
        raise ValueError('head residency pilot requires an existing Bridge checkpoint directory')


@contextmanager
def guarded_training_entry(guards):
    """Bind only after native setup returns; reject alternate training/checkpoint paths."""
    from unittest.mock import patch
    from megatron.training import training
    from megatron.core.num_microbatches_calculator import get_num_microbatches
    from megatron.core.optimizer.optimizer import ChainedOptimizer, FP32Optimizer
    from megatron.core.distributed.torch_fully_sharded_data_parallel import TorchFullyShardedDataParallel
    from transformer_engine.pytorch.optimizers import FusedAdam
    import torch.distributed as dist

    transactions=[];setup=training.setup_model_and_optimizer;step=training.train_step
    def setup_checked(*args,**kwargs):
        model,optim,scheduler=setup(*args,**kwargs)
        if len(model)!=1 or len(guards)!=1 or len(transactions)!=0 or dist.get_world_size()!=8 or get_num_microbatches()!=4:
            raise RuntimeError('head residency requires one model/optimizer, 8 ranks and GA4')
        wrapper=model[0];guard=guards[0]
        if type(wrapper) is not TorchFullyShardedDataParallel:
            raise RuntimeError('head residency requires the exact pinned Torch FSDP2 wrapper')
        if getattr(wrapper.module,'_q35_parameter_only_residency_guard',None) is not guard:
            raise RuntimeError('head residency guard not attached to model')
        if type(optim) is not ChainedOptimizer or len(optim.chained_optimizers)!=1:
            raise RuntimeError('head residency requires exactly one native ChainedOptimizer child')
        child=optim.chained_optimizers[0];raw=child.optimizer
        if not isinstance(child,FP32Optimizer) or not isinstance(raw,FusedAdam):
            raise RuntimeError('head residency requires FP32 shard wrapper and TE FusedAdam')
        if not getattr(raw,'store_param_remainders',False):
            raise RuntimeError('head residency requires FP32 master remainders')
        param,=guard.unit._get_fsdp_state()._fsdp_param_groups[0].fsdp_params
        if sum(p is param.sharded_param for p in child.get_parameters())!=1:
            raise RuntimeError('head shard must have exactly one optimizer owner')
        tx=_OptimizerTransaction(guard,wrapper,optim,child,raw);transactions.append(tx)
        return model,optim,scheduler
    def step_checked(*args,**kwargs):
        if len(transactions)!=1:raise RuntimeError('head residency optimizer is not bound')
        tx=transactions[0]
        try:
            result=step(*args,**kwargs);tx.check_train_step_result(result);return result
        except BaseException:tx.guard.failed=True;raise
    def forbidden(*_args,**_kwargs):
        for tx in transactions:tx.guard.failed=True
        raise RuntimeError('head residency forbids checkpoint or validation paths')
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(training,'setup_model_and_optimizer',setup_checked))
            stack.enter_context(patch.object(training,'train_step',step_checked))
            stack.enter_context(patch.object(training,'save_checkpoint',forbidden))
            stack.enter_context(patch.object(training,'save_grads',forbidden))
            stack.enter_context(patch.object(training,'evaluate',forbidden))
            stack.enter_context(patch.object(training,'evaluate_and_print_results',forbidden))
            yield
    finally:
        for guard in guards:guard.failed=True
        for tx in transactions:tx.close()
