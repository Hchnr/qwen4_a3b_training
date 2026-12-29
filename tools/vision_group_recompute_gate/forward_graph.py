"""Isolated CUDA Graph candidate for the no-grad half of each native vision checkpoint."""

from contextlib import contextmanager
from dataclasses import replace
from functools import wraps
from unittest.mock import patch

import torch


_GROUP_SIZE = 3
_GROUPS = 9


class ParameterSnapshot:
    """Copy native unsharded BF16 parameters into persistent donor storage."""

    def __init__(self, donor, layers=_GROUPS * _GROUP_SIZE):
        self.destination = dict(donor.named_parameters())
        self.buffers = dict(donor.named_buffers())
        self.generation = None
        self.refreshes = 0
        if len(donor) != layers or len(self.destination) != layers * 12:
            raise ValueError("Expected all trainable Qwen3.5 visual layer parameters")
        self.bytes = sum(x.numel() * x.element_size() for x in self.destination.values())

    @torch.no_grad()
    def refresh(self, source, generation):
        if type(generation) is not int or generation < 0:
            raise ValueError("Expected an explicit nonnegative optimizer iteration")
        if self.generation == generation:
            return
        if self.generation is not None and generation <= self.generation:
            raise RuntimeError("Vision graph received a stale optimizer iteration")
        live = dict(source.named_parameters())
        if live.keys() != self.destination.keys() or dict(source.named_buffers()).keys() != self.buffers.keys():
            raise RuntimeError("Vision graph donor module topology differs from the native vision layers")
        from torch.distributed.tensor import DTensor

        native = []
        for name, target in self.destination.items():
            param = live[name]
            if (isinstance(param, DTensor) or param.dtype != torch.bfloat16 or param.shape != target.shape
                    or param.device != target.device or param.stride() != target.stride()
                    or param.untyped_storage().nbytes() < param.numel() * param.element_size()
                    or torch._C._is_alias_of(target, param)):
                raise RuntimeError(f"Vision graph requires a live, independent BF16 FSDP parameter: {name}")
            native.append(param.detach())
        torch._foreach_copy_(tuple(self.destination.values()), tuple(native))
        # Named buffers are immutable for the guarded BF16 layer classes. Never
        # silently substitute a donor's different buffers after a capture.
        if self.generation is None:
            for name, tensor in source.named_buffers():
                if not torch.equal(tensor, self.buffers[name]):
                    raise RuntimeError(f"Visual layer's donor buffer differs: {name}")
        self.generation = generation
        self.refreshes += 1


@torch.compiler.disable
def _native_group(layers, x, rope, packed):
    for layer in layers:
        x, context = layer(x, attention_mask=None, context=None, context_mask=None, rotary_pos_emb=rope,
                           attention_bias=None, inference_context=None, packed_seq_params=packed, padding_mask=None)
        if context is not None:
            raise RuntimeError("Expected vision self-attention without a context output")
    return x


class _LayoutGraphs:
    def __init__(self, hidden, rope, packed):
        self.hidden = torch.empty_like(hidden)
        self.rope = torch.empty_like(rope)
        self.offsets = torch.empty_like(packed.cu_seqlens_q)
        self.packed = replace(packed, cu_seqlens_q=self.offsets, cu_seqlens_kv=self.offsets)
        self.result = torch.empty_like(hidden)
        self.pool = torch.cuda.graph_pool_handle()
        self.stream = torch.cuda.Stream(device=hidden.device)
        self.graphs = []

    def _capture(self, layers):
        from megatron.core.tensor_parallel.random import _get_recompute_rng_states, _replay_rng_states

        current = torch.cuda.current_stream(self.hidden.device)
        self.stream.wait_stream(current)
        with _replay_rng_states(*_get_recompute_rng_states()):
            with torch.cuda.stream(self.stream):
                _native_group(layers, self.hidden, self.rope, self.packed)
                _native_group(layers, self.hidden, self.rope, self.packed)
            current.wait_stream(self.stream)

        graph = torch.cuda.CUDAGraph()
        with _replay_rng_states(*_get_recompute_rng_states()):
            with torch.cuda.graph(graph, pool=self.pool, stream=self.stream):
                output = _native_group(layers, self.hidden, self.rope, self.packed)
                if output.shape != self.result.shape or output.dtype != self.result.dtype:
                    raise RuntimeError("Captured vision checkpoint shape changed")
                self.result.copy_(output)
        self.graphs.append(graph)

    def replay(self, index, layers, hidden, rope, packed):
        self.hidden.copy_(hidden)
        if index == 0:
            self.rope.copy_(rope)
            self.offsets.copy_(packed.cu_seqlens_q)
        if index == len(self.graphs):
            self._capture(layers)
        self.graphs[index].replay()
        # No graph-owned allocation may become a saved Megatron tensor.
        return self.result.clone(), None


def _layout_key(hidden, rope, packed, host_frames):
    if (packed is None or packed.qkv_format != "thd" or packed.pad_between_seqs is not False
            or packed.cu_seqlens_q is not packed.cu_seqlens_kv or packed.cu_seqlens_q is None
            or packed.cu_seqlens_q_padded is not None or packed.cu_seqlens_kv_padded is not None
            or type(packed.max_seqlen_q) is not int or packed.max_seqlen_q != packed.max_seqlen_kv
            or hidden.ndim != 3 or hidden.shape[1:] != (1, 1152) or hidden.dtype != torch.bfloat16
            or rope is None or not isinstance(rope, torch.Tensor) or rope.requires_grad
            or rope.shape != (hidden.size(0), 1, 1, 72) or not rope.is_contiguous()
            or not hidden.is_contiguous() or packed.cu_seqlens_q.dtype != torch.int32
            or packed.cu_seqlens_q.device != hidden.device or rope.device != hidden.device):
        return None
    if (not host_frames or packed.cu_seqlens_q.numel() != len(host_frames)+1
            or sum(host_frames) != hidden.size(0) or max(host_frames) != packed.max_seqlen_q):
        return None
    return (hidden.device, host_frames, rope.dtype, torch.is_autocast_enabled("cuda"),
            torch.get_autocast_dtype("cuda"), torch.is_autocast_cache_enabled())


class VisionForwardGraphs:
    """Keep native checkpoint dispatch and backwards, substituting only initial execution."""

    def __init__(self, native, donor, *, generation, frames, group_observer=None):
        self.native = native
        self.donor = donor
        self.generation = generation
        self.frames = frames
        self.group_observer = group_observer
        self.snapshot = ParameterSnapshot(donor)
        self.layouts = {}
        self.hits = self.fallbacks = 0
        cfg = native.config
        if (len(native.layers) != _GROUPS * _GROUP_SIZE or cfg.recompute_num_layers != _GROUP_SIZE
                or cfg.recompute_granularity != "full" or cfg.recompute_method != "uniform"
                or cfg.hidden_dropout or cfg.attention_dropout or cfg.fp8 or cfg.cuda_graph_impl != "none"
                or cfg.sequence_parallel or native.deepstack_visual_indexes):
            raise ValueError("Expected native BF16 group3 visual checkpoints without dropout or SP")

    @contextmanager
    def install(self):
        from megatron.core import tensor_parallel

        previous_checkpoint = tensor_parallel.checkpoint
        previous_forward = self.native._checkpointed_forward

        @wraps(previous_forward)
        @torch.compiler.disable
        def forward(**kwargs):
            hidden, rope, packed = (kwargs[key] for key in ("hidden_states", "rotary_pos_emb", "packed_seq_params"))
            if any(value is not None and value is not False for key, value in kwargs.items()
                   if key not in ("hidden_states", "rotary_pos_emb", "packed_seq_params")):
                return previous_forward(**kwargs)
            key = _layout_key(hidden, rope, packed, self.frames())
            if key is None or key not in self.layouts and len(self.layouts) >= 3:
                self.fallbacks += 1
                return previous_forward(**kwargs)
            shard_group, = self.native._get_fsdp_state()._fsdp_param_groups
            if not shard_group.is_unsharded:
                raise RuntimeError("Visual FSDP must have unsharded the original model before graph dispatch")
            self.snapshot.refresh(self.native.layers, self.generation())
            if key not in self.layouts:
                self.layouts[key] = _LayoutGraphs(hidden, rope, packed)
            runner = self.layouts[key]
            index = 0

            def checkpoint(native_group, distribute, *args, **options):
                nonlocal index
                if distribute or options or index >= _GROUPS or (len(args) != 7) or args[4] is not rope:
                    raise RuntimeError("Native group3 vision checkpoint signature changed")
                group = index
                index += 1
                start = group * _GROUP_SIZE

                def initial_or_recompute(*inputs):
                    if torch.is_grad_enabled():
                        return native_group(*inputs)
                    if self.group_observer is not None:
                        self.group_observer(group, "before", None)
                    result = runner.replay(group, self.donor[start:start + _GROUP_SIZE], inputs[0], rope, packed)
                    self.hits += 1
                    if self.group_observer is not None:
                        self.group_observer(group, "after", result[0])
                    return result

                return previous_checkpoint(initial_or_recompute, distribute, *args)

            with patch.object(tensor_parallel, "checkpoint", checkpoint):
                result = previous_forward(**kwargs)
            if index != _GROUPS:
                raise RuntimeError("Native vision checkpoint grouping changed")
            return result

        with patch.object(self.native, "_checkpointed_forward", forward):
            yield self
