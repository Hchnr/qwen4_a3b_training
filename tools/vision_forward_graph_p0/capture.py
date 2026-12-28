"""Disposable diagnostic only: one no-grad native TE layer per CUDA graph.

Observable checks cannot prove the absence of hidden TE side effects. This
must never be installed in a training model or reported as a correctness pass.
"""

import copy

import torch

from preflight import ParameterLease, reject_aliases, thd_key


def _observe(layer, device):
    # Intentionally report only state that is observable; TE may have hidden
    # state outside named_buffers and the CUDA RNG tracker.
    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker

    def rng_state(value):
        if isinstance(value, torch.Generator):
            return value.get_state().clone()
        if type(value) is torch.Tensor:
            return value.clone()
        raise RuntimeError("unsupported Megatron RNG tracker state")
    return (torch.random.get_rng_state().clone(), torch.cuda.get_rng_state(device).clone(),
            {name: value.detach().clone() for name, value in layer.named_buffers()},
            {name: rng_state(value) for name, value in get_cuda_rng_tracker().get_states().items()})


def _bitwise_equal(left, right):
    # torch.equal treats equal NaN bit patterns as unequal. Compare exact
    # representation instead; never turn a numerical tolerance into a pass.
    if left.dtype != right.dtype or left.device != right.device or left.shape != right.shape:
        return False
    return torch.equal(left.contiguous().reshape(-1).view(torch.uint8),
                       right.contiguous().reshape(-1).view(torch.uint8))


def _observed_diff(before, after):
    def changed(left, right):
        return sorted(name for name in left.keys() | right.keys()
                      if name not in left or name not in right or not _bitwise_equal(left[name], right[name]))
    nonfinite = sorted(name for name in before[2].keys() | after[2].keys()
                       if any(value is not None and (value.is_floating_point() or value.is_complex())
                              and not bool(torch.isfinite(value).all())
                              for value in (before[2].get(name), after[2].get(name))))
    return {"torch_cpu_rng_changed": not _bitwise_equal(before[0], after[0]),
            "torch_cuda_rng_changed": not _bitwise_equal(before[1], after[1]),
            "named_buffers_changed": changed(before[2], after[2]),
            "named_buffers_nonfinite": nonfinite,
            "megatron_rng_tracker_changed": changed(before[3], after[3])}


def _require_same_observed(before, after, stage):
    import json

    diff = _observed_diff(before, after)
    if any(diff.values()):
        raise RuntimeError(f"observable RNG or module buffer changed during {stage}: {json.dumps(diff, sort_keys=True)}")


class CapturedLayer:
    """Independent per-microbatch graph/pool; retains all borrowed parameters."""

    def __init__(self, layer, native, hidden, kwargs, *, offsets, layer_index):
        if torch.is_grad_enabled() or hidden.device.type != "cuda":
            raise RuntimeError("capture only the CUDA no-grad checkpoint forward")
        if len(offsets) < 2:
            raise RuntimeError("THD frame boundaries required")
        packed = kwargs.get("packed_seq_params")
        rope = kwargs.get("rotary_pos_emb")
        if packed is None or packed.qkv_format != "thd" or type(rope) is not torch.Tensor:
            raise RuntimeError("the actual native THD metadata and RoPE are mandatory")
        if any(value is not None for key, value in kwargs.items() if key not in ("packed_seq_params", "rotary_pos_emb")):
            raise RuntimeError("unsupported native forward arguments")
        self.key = thd_key(device=hidden.device, dtype=hidden.dtype, hidden=hidden.shape[-1],
                           offsets=offsets, max_seqlen=packed.max_seqlen_q,
                           rope_shape=tuple(rope.shape), layer_start=layer_index, layer_count=1)
        if tuple(packed.cu_seqlens_q.cpu().tolist()) != offsets or tuple(packed.cu_seqlens_kv.cpu().tolist()) != offsets:
            raise RuntimeError("native cu_seqlens disagrees with host THD boundaries")
        if packed.max_seqlen_kv != packed.max_seqlen_q:
            raise RuntimeError("asymmetric THD sequence lengths unsupported")
        self.layer, self.native = layer, native
        self.parameters = ParameterLease(layer.named_parameters())
        self.x = torch.empty_like(hidden)
        self.rope = torch.empty_like(rope)
        self.offsets = torch.empty_like(packed.cu_seqlens_q)
        self.output = torch.empty_like(hidden)
        reject_aliases(self.x, self.rope, self.offsets, self.output)
        for buffer in (self.x, self.rope, self.offsets, self.output):
            for parameter in self.parameters.original.values():
                if torch._C._is_alias_of(buffer, parameter):
                    raise RuntimeError("graph buffer aliases a live parameter")
        self._copy_inputs(hidden, rope, packed)
        static_packed = copy.copy(packed)
        static_packed.cu_seqlens_q = self.offsets
        static_packed.cu_seqlens_kv = self.offsets
        static_kwargs = dict(kwargs, packed_seq_params=static_packed, rotary_pos_emb=self.rope)
        torch.cuda.synchronize(hidden.device)
        before = _observe(layer, hidden.device)
        # Warmup and capture execute native kernels multiple times, so this is
        # allowed only on disposable models and must be checked independently.
        for _ in range(2):
            result = native(self.x, **static_kwargs)
            if type(result) is not tuple or len(result) != 2 or result[1] is not None:
                raise RuntimeError("unexpected native vision layer outputs")
        torch.cuda.synchronize(hidden.device)
        _require_same_observed(before, _observe(layer, hidden.device), "warmup")
        self.parameters.verify(layer.named_parameters())
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            result = native(self.x, **static_kwargs)
            if type(result) is not tuple or len(result) != 2 or result[1] is not None:
                raise RuntimeError("unexpected captured vision layer outputs")
            if result[0].shape != self.output.shape or result[0].dtype != self.output.dtype:
                raise RuntimeError("unexpected captured output signature")
            self.output.copy_(result[0])
        torch.cuda.synchronize(hidden.device)
        _require_same_observed(before, _observe(layer, hidden.device), "capture")
        self.parameters.verify(layer.named_parameters())

    def _copy_inputs(self, hidden, rope, packed):
        self.x.copy_(hidden)
        self.rope.copy_(rope)
        self.offsets.copy_(packed.cu_seqlens_q)

    def replay(self, hidden, kwargs, offsets):
        packed = kwargs["packed_seq_params"]
        rope = kwargs["rotary_pos_emb"]
        key = thd_key(device=hidden.device, dtype=hidden.dtype, hidden=hidden.shape[-1], offsets=offsets,
                      max_seqlen=packed.max_seqlen_q, rope_shape=tuple(rope.shape),
                      layer_start=self.key.layer_start, layer_count=1)
        if key != self.key or tuple(hidden.shape) != tuple(self.x.shape):
            raise RuntimeError("graph signature changed")
        if (packed.qkv_format != "thd" or packed.max_seqlen_kv != packed.max_seqlen_q
                or tuple(packed.cu_seqlens_q.cpu().tolist()) != offsets
                or tuple(packed.cu_seqlens_kv.cpu().tolist()) != offsets):
            raise RuntimeError("runtime THD frame boundaries changed")
        self.parameters.verify(self.layer.named_parameters())
        self._copy_inputs(hidden, rope, packed)
        before = _observe(self.layer, hidden.device)
        self.graph.replay()
        torch.cuda.synchronize(hidden.device)
        _require_same_observed(before, _observe(self.layer, hidden.device), "replay")
        self.parameters.verify(self.layer.named_parameters())
        return self.output, None
