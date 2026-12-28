"""Opt-in, full-shard training diagnostics for the bounded 24K parity gate.

This writes raw diagnostic snapshots to a unique node-local directory. It does
not move model, optimizer, or gradient ownership off GPU and is not a benchmark.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset


_ALLOWED_DTYPES = {
    torch.bfloat16, torch.float32, torch.float64, torch.float16,
    torch.int16, torch.int32, torch.int64, torch.uint8, torch.bool,
}
_REQUIRED_STATE = frozenset(("exp_avg", "exp_avg_sq", "master_param"))
_CHUNK_ELEMENTS = 1 << 20


def validate_parity_settings(settings, *, world_size, directory, init, resume, no_checkpoint):
    """Fail before training for any geometry outside the bounded diagnostic."""
    root = Path(directory)
    p, s, t, d, m = settings.parallel, settings.sft, settings.train, settings.data, settings.model
    if not root.is_absolute() or str(root) == "/":
        raise ValueError("QWEN35_PARITY_DIR must be a non-root absolute path")
    geometry_24k = (s.pack_token_budget == 24576 and t.global_batch_size == 24 and t.micro_batch_size == 1
                    and t.decoder_retain_mlp_layers == 12 and not t.pair_fixed_packs)
    geometry_pair = (s.pack_token_budget == 16128 and t.global_batch_size == 32
                     and t.micro_batch_size == (2 if t.pair_fixed_packs else 1)
                     and t.decoder_retain_mlp_layers == 4 and not t.gdn_core_recompute_positions
                     and not t.vision_balance)
    if not (world_size == 8 and (p.tp, p.pp, p.cp, p.ep, p.etp) == (1, 1, 1, 1, 1)
            and p.torch_fsdp2 and not p.megatron_fsdp and m.is_qwen35 and not m.text_only
            and m.trainable == "all" and s.packing and s.fixed_length_padding
            and (geometry_24k or geometry_pair)
            and 1 <= t.train_iters <= 3 and t.precision == "bf16" and t.fp8 is None
            and not t.fp8_param and not t.optimizer_cpu_offload and t.torch_fsdp2_adam_master_remainders
            and not t.torch_fsdp2_bf16_adam_moments
            and d.mode == "fixed" and d.fixed_sources == (27, 30, 52) and d.fetch_cache
            and d.balance_fixed_packs and d.compact_pack_padding and d.precompute_mrope
            and d.host_vision_grid and d.host_vision_frame_offsets
            and t.compile and t.compile_static and t.compile_vision and t.compile_vision_units
            and t.activation_recompute
            and not t.decoder_retain_mlp_positions
            and t.recompute_retained_swiglu and t.recompute_retained_ffn_norm
            and t.gdn_flashqla and t.gdn_kernel_backend == "transformer_engine"
            and t.packed_gdn_metadata and t.packed_gdn_cuda_conv
            and t.masked_head_chunk_rows == 4096 and not t.supervised_output
            and t.torch_fsdp2_vision_stack and t.torch_fsdp2_accumulate_vision_layers
            and not t.decoder_retain_mixer_positions and not t.attention_core_recompute_positions
            and init is not None and not resume and no_checkpoint):
        raise ValueError("Full-shard parity is restricted to supported fresh BF16 Qwen3.5 FSDP2 diagnostic runs")
    return root


def _local(tensor):
    if isinstance(tensor, DTensor):
        tensor = tensor.to_local()
    if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or not tensor.is_contiguous():
        raise ValueError("Parity snapshots require contiguous strided tensors")
    if tensor.dtype not in _ALLOWED_DTYPES:
        raise ValueError(f"Unsupported parity tensor dtype: {tensor.dtype}")
    return tensor.detach()


def _layout(tensor, local, *, allow_local):
    """Record global shard coordinates so parameter order/rank changes cannot look equivalent."""
    if isinstance(tensor, DTensor):
        if (tensor.device_mesh.mesh.ndim != 1 or tensor.device_mesh.mesh.numel() != 8
                and not (allow_local and tensor.device_mesh.mesh.numel() == 1)):
            raise ValueError("Parity snapshots require the one-dimensional DP8 mesh")
        if len(tensor.placements) != 1 or not tensor.placements[0].is_shard(0):
            raise ValueError("Parity snapshots require an explicit dimension-zero FSDP shard")
        shape, offset = compute_local_shape_and_global_offset(
            tensor.shape, tensor.device_mesh, tensor.placements,
        )
        if tuple(shape) != tuple(local.shape):
            raise ValueError("FSDP local tensor does not match its global shard coordinates")
        return dict(global_shape=list(tensor.shape), global_offset=list(offset),
                    placements=[str(p) for p in tensor.placements],
                    mesh_ranks=tensor.device_mesh.mesh.cpu().tolist())
    if not allow_local:
        raise ValueError("Parity snapshots require DTensor FSDP shards")
    return dict(global_shape=list(local.shape), global_offset=[0] * local.ndim,
                placements=["test-local"], mesh_ranks=[0])


def _scalar(value):
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("Non-finite optimizer group scalar")
        return value
    if isinstance(value, (list, tuple)):
        return [_scalar(v) for v in value]
    if isinstance(value, torch.dtype):
        return str(value)
    raise ValueError(f"Unexpected optimizer group metadata type: {type(value).__name__}")


class FullModelParity:
    """Capture complete per-rank FSDP gradient, parameter and optimizer shards."""

    def __init__(self, model, optimizer, root, rank, steps, *, _allow_cpu_for_test=False):
        if type(rank) is not int or rank < 0 or type(steps) is not int or not 1 <= steps <= 3:
            raise ValueError("Invalid parity rank or diagnostic step count")
        self.model = model
        self.optimizer = optimizer
        self.rank, self.steps, self.step = rank, steps, 0
        self.allow_cpu = _allow_cpu_for_test
        self.named = {name: p for name, p in model.named_parameters() if p.requires_grad}
        if not self.named:
            raise ValueError("Full-shard parity requires trainable parameters")
        if len({id(p) for p in self.named.values()}) != len(self.named):
            raise ValueError("Duplicate named trainable parameters are unsupported")
        self.parts = tuple(getattr(optimizer, "chained_optimizers", (optimizer,)))
        self.opt_params = {}
        self.group_meta = []
        for part_index, part in enumerate(self.parts):
            inner = getattr(part, "optimizer", None)
            if inner is None:
                raise ValueError("Stub or unrecognized optimizer is unsupported")
            for group_index, group in enumerate(inner.param_groups):
                metadata = {str(k): _scalar(v) for k, v in group.items() if k != "params"}
                self.group_meta.append({"part": part_index, "group": group_index, "values": metadata})
                for parameter in group["params"]:
                    key = id(parameter)
                    if key in self.opt_params:
                        raise ValueError("Optimizer repeats a parameter")
                    self.opt_params[key] = (parameter, inner)
        ids = {id(p) for p in self.named.values()}
        if ids != self.opt_params.keys():
            raise ValueError(f"Model/optimizer parameter identity mismatch: model={len(ids)} optimizer={len(self.opt_params)}")
        self.root = Path(root)
        if not self.root.is_absolute() or str(self.root) == "/":
            raise ValueError("Parity root must be a non-root absolute path")
        self.root.mkdir(parents=True, exist_ok=True)
        self.directory = self.root / f"rank-{rank:05d}"
        self.directory.mkdir(exist_ok=False)
        self._prepare = optimizer.prepare_grads
        self._step = optimizer.step_with_ready_grads
        self.installed = False

    def _write(self, stage, tensors, *, metadata=None):
        if not stage or "/" in stage or ".." in stage:
            raise ValueError("Invalid parity stage")
        entries = []
        binary = self.directory / f"{stage}.bin"
        manifest = self.directory / f"{stage}.json"
        with binary.open("xb") as stream, torch.no_grad():
            for name, tensor in sorted(tensors):
                value = _local(tensor)
                layout = _layout(tensor, value, allow_local=self.allow_cpu)
                if value.device.type != "cuda" and not self.allow_cpu:
                    raise ValueError(f"Parity tensor unexpectedly off GPU: {name}")
                flat = value.reshape(-1)
                offset = stream.tell()
                digest = hashlib.sha256()
                for start in range(0, flat.numel(), _CHUNK_ELEMENTS):
                    raw = flat[start:start + _CHUNK_ELEMENTS].view(torch.uint8).to("cpu", copy=True).numpy().tobytes()
                    stream.write(raw)
                    digest.update(raw)
                entries.append(dict(name=name, dtype=str(value.dtype), shape=list(value.shape),
                                    numel=value.numel(), offset=offset, nbytes=stream.tell()-offset,
                                    sha256=digest.hexdigest(), **layout))
        with manifest.open("x") as stream:
            json.dump(dict(version=1, rank=self.rank, step=self.step, stage=stage, binary=binary.name,
                           entries=entries, metadata=metadata or {}), stream, indent=2, allow_nan=False)
            stream.write("\n")

    def _parameters(self):
        return [(name, p) for name, p in self.named.items()]

    def _gradients(self):
        tensors = []
        for name, p in self.named.items():
            grad = getattr(p, "decoupled_grad", None)
            if grad is None or grad.dtype != torch.float32:
                raise ValueError(f"Missing FP32 decoupled optimizer gradient for {name}")
            tensors.append((name, grad))
        return tensors

    def _optimizer_state(self):
        tensors = []
        scalars = {}
        for name, parameter in self.named.items():
            inner = self.opt_params[id(parameter)][1]
            state = inner.state.get(parameter)
            if state is None or not _REQUIRED_STATE.issubset(state):
                raise ValueError(f"Missing TE Adam moments or master remainder for {name}")
            for key, value in sorted(state.items()):
                entry = f"{name}::{key}"
                if isinstance(value, torch.Tensor):
                    tensors.append((entry, value))
                else:
                    scalars[entry] = _scalar(value)
            if state["exp_avg"].dtype != torch.float32 or state["exp_avg_sq"].dtype != torch.float32:
                raise ValueError(f"Expected FP32 Adam moments for {name}")
            if parameter.dtype == torch.bfloat16:
                if state["master_param"].dtype != torch.int16:
                    raise ValueError(f"Expected an int16 master remainder for BF16 parameter {name}")
            elif parameter.dtype == torch.float32:
                if state["master_param"].dtype != torch.float32:
                    raise ValueError(f"Expected an FP32 master for FP32 parameter {name}")
            else:
                raise ValueError(f"Unexpected optimizer parameter dtype for {name}: {parameter.dtype}")
        self.group_meta = []
        for part_index, part in enumerate(self.parts):
            for group_index, group in enumerate(part.optimizer.param_groups):
                self.group_meta.append({"part": part_index, "group": group_index,
                                        "values": {str(k): _scalar(v) for k, v in group.items() if k != "params"}})
        return tensors, dict(groups=self.group_meta, scalars=scalars)

    def install(self):
        if self.installed:
            raise RuntimeError("Parity hooks already installed")
        self._write("initial-weights", self._parameters())
        owner = self

        def prepare():
            result = owner._prepare()
            if result:
                raise RuntimeError("Optimizer reported nonfinite gradients")
            owner.step += 1
            if owner.step > owner.steps:
                raise RuntimeError("Parity probe saw too many optimizer steps")
            owner._write(f"step-{owner.step:03d}-grad", owner._gradients())
            return result

        def step():
            if not 1 <= owner.step <= owner.steps:
                raise RuntimeError("Optimizer step was not preceded by gradient capture")
            success = owner._step()
            if not success:
                raise RuntimeError("Optimizer rejected the diagnostic update")
            owner._write(f"step-{owner.step:03d}-weights", owner._parameters())
            states, metadata = owner._optimizer_state()
            owner._write(f"step-{owner.step:03d}-optimizer", states, metadata=metadata)
            return success

        self.optimizer.prepare_grads = prepare
        self.optimizer.step_with_ready_grads = step
        self.installed = True

    def close(self):
        if not self.installed or self.step != self.steps:
            raise RuntimeError(f"Parity probe did not complete all updates: {self.step}/{self.steps}")
        self.optimizer.prepare_grads = self._prepare
        self.optimizer.step_with_ready_grads = self._step
        self.installed = False
        with (self.directory / "complete.json").open("x") as stream:
            json.dump(dict(version=1, rank=self.rank, steps=self.steps), stream)
            stream.write("\n")
