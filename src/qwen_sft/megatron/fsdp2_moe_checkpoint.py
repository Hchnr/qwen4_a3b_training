"""Keep the expert and Engram owners distinct in fixed-topology torch DCP."""

from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.tensor import DTensor


_LAYOUT = "qwen4_fsdp2_mixed_mesh"


def _partition(tensor, *, rank, world, expert_slot, expert_dp):
    mesh = tensor.device_mesh
    ranks = tuple(mesh.mesh.flatten().tolist())
    if ranks == (rank,):
        # Engram optimizer state is a complete, owner-local tensor. The
        # corresponding model weight already has a WORLD view in its state hook.
        return f"owner_{rank}"
    if mesh.ndim == 1 and ranks == expert_dp:
        # Different EP lanes have the same local parameter names and EDP shard
        # offsets. DCP would treat these tensors as replicas under one key.
        return f"expert_{expert_slot}"
    if ranks != tuple(range(world)):
        raise ValueError("Unexpected DTensor mesh in the Qwen4 checkpoint")
    return None


def _map_partitions(template, value, select, *, reading=False):
    if isinstance(template, DTensor):
        key = select(template)
        if key is not None:
            return value[key] if reading else {key: value}
    elif isinstance(template, dict):
        return {key: _map_partitions(child, value[key], select, reading=reading)
                for key, child in template.items()}
    elif isinstance(template, (list, tuple)):
        return type(template)(_map_partitions(child, loaded, select, reading=reading)
                              for child, loaded in zip(template, value, strict=True))
    return value


def _state_dict(state, select, layout):
    if "optimizer" not in state or _LAYOUT in state:
        raise ValueError("Qwen4 FSDP2 needs a full native optimizer checkpoint")
    return {
        **state,
        "model": _map_partitions(state["model"], state["model"], select),
        "optimizer": _map_partitions(state["optimizer"], state["optimizer"], select),
        _LAYOUT: layout,
    }


def _restore(state, loaded, select, layout):
    if loaded.pop(_LAYOUT) != layout:
        raise ValueError("Qwen4 FSDP2 checkpoint topology differs from the current world")
    for key in ("model", "optimizer"):
        loaded[key] = _map_partitions(state[key], loaded[key], select, reading=True)
    state.clear()
    state.update(loaded)


def _training_state(state):
    return {"model", "iteration", "checkpoint_version"} <= state.keys()


def _checkpoint_layout():
    from megatron.core import parallel_state

    rank = dist.get_rank()
    world = dist.get_world_size()
    expert_slot = parallel_state.get_expert_model_parallel_rank()
    expert_world = parallel_state.get_expert_model_parallel_world_size()
    expert_dp = tuple(dist.get_process_group_ranks(parallel_state.get_expert_data_parallel_group()))
    if expert_world < 2 or len(expert_dp) < 2 or world != expert_world * len(expert_dp):
        raise ValueError("Qwen4 FSDP2 checkpoint requires complete EP and EDP groups")
    select = partial(_partition, rank=rank, world=world, expert_slot=expert_slot, expert_dp=expert_dp)
    return select, f"world={world};ep={expert_world};version=1"


@contextmanager
def qwen4_fsdp2_checkpoint():
    from megatron.core.optimizer.optimizer import ChainedOptimizer, Float16OptimizerWithFloat16Params

    save = dcp.save
    load = dcp.load_state_dict

    def save_mixed(state_dict, *args, **kwargs):
        if _training_state(state_dict):
            select, layout = _checkpoint_layout()
            state_dict = _state_dict(state_dict, select, layout)
        return save(state_dict, *args, **kwargs)

    def load_mixed(state_dict, *args, **kwargs):
        if not _training_state(state_dict):
            return load(state_dict, *args, **kwargs)
        select, layout = _checkpoint_layout()
        transformed = _state_dict(state_dict, select, layout)
        result = load(transformed, *args, **kwargs)
        _restore(state_dict, transformed, select, layout)
        return result

    def chained_state_dict(chained, is_loading=False):
        parts = chained.chained_optimizers
        if not parts or any(not isinstance(part, Float16OptimizerWithFloat16Params)
                            or part.is_stub_optimizer for part in parts):
            raise ValueError("Qwen4 FSDP2 DCP requires ordinary BF16 AdamW optimizer owners")
        # Native torch_dcp requests is_loading=True but the pinned chained
        # wrapper lacks that argument. Populate any lazy slots on both paths
        # so the saved checkpoint and load template have the same structure.
        states = [part.state_dict(is_loading=True) for part in parts]
        # FusedAdam creates this scalar on the first update. Torch DCP only
        # restores keys present in the load template, including bias-correction
        # steps. An optimizer that has never updated starts at step zero.
        for state in states:
            for group in state["optimizer"]["param_groups"]:
                group.setdefault("step", 0)
        return states if len(states) > 1 else states[0]

    with ExitStack() as stack:
        stack.enter_context(patch.object(dcp, "save", save_mixed))
        stack.enter_context(patch.object(dcp, "load_state_dict", load_mixed))
        stack.enter_context(patch.object(ChainedOptimizer, "state_dict", chained_state_dict))
        yield
