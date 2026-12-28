"""Experimental one-layer CUDA graph with explicit RNG accounting.

This runs on disposable models only. Observable RNG equivalence cannot
establish the absence of opaque TE side effects or training correctness.
"""

import copy

import torch

from capture import _observe, _observed_diff, _require_same_observed
from preflight import ParameterLease, reject_aliases, thd_key
from rng_trace import CUDAState, transition


class RNGCapturedLayer:
    def __init__(self, layer, native, hidden, kwargs, *, offsets, layer_index, record):
        if torch.is_grad_enabled() or hidden.device.type != "cuda":
            raise RuntimeError("capture only a CUDA no-grad checkpoint forward")
        packed, rope = kwargs.get("packed_seq_params"), kwargs.get("rotary_pos_emb")
        if packed is None or packed.qkv_format != "thd" or type(rope) is not torch.Tensor:
            raise RuntimeError("native THD metadata and RoPE are required")
        if any(value is not None for key, value in kwargs.items() if key not in ("packed_seq_params", "rotary_pos_emb")):
            raise RuntimeError("unsupported native forward arguments")
        self.key = thd_key(device=hidden.device, dtype=hidden.dtype, hidden=hidden.shape[-1], offsets=offsets,
                           max_seqlen=packed.max_seqlen_q, rope_shape=tuple(rope.shape),
                           layer_start=layer_index, layer_count=1)
        self._check_thd(packed, offsets)
        self.layer, self.record = layer, record
        self.rng = CUDAState(hidden.device)
        self.parameters = ParameterLease(layer.named_parameters())
        self.x, self.rope = torch.empty_like(hidden), torch.empty_like(rope)
        self.offsets, self.output = torch.empty_like(packed.cu_seqlens_q), torch.empty_like(hidden)
        reject_aliases(self.x, self.rope, self.offsets, self.output)
        for buf in (self.x, self.rope, self.offsets, self.output):
            if any(torch._C._is_alias_of(buf, param) for param in self.parameters.original.values()):
                raise RuntimeError("graph buffer aliases a live parameter")
        self._copy_inputs(hidden, rope, packed)
        static_packed = copy.copy(packed)
        static_packed.cu_seqlens_q = static_packed.cu_seqlens_kv = self.offsets
        static_kwargs = dict(kwargs, packed_seq_params=static_packed, rotary_pos_emb=self.rope)
        torch.cuda.synchronize(hidden.device)
        original_rng = self.rng.take()
        original_observed = _observe(layer, hidden.device)
        for iteration in range(2):
            before = self.rng.take()
            result = native(self.x, **static_kwargs)
            self._check_output(result)
            torch.cuda.synchronize(hidden.device)
            after = self.rng.take()
            record("extra_warmup", iteration, transition(self.rng.describe(before), self.rng.describe(after)))
        self.rng.restore(original_rng)
        _require_same_observed(original_observed, _observe(layer, hidden.device), "warmup_rollback")
        self.parameters.verify(layer.named_parameters())
        before = self.rng.take()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            result = native(self.x, **static_kwargs)
            self._check_output(result)
            self.output.copy_(result[0])
        torch.cuda.synchronize(hidden.device)
        after = self.rng.take()
        record("extra_capture", None, transition(self.rng.describe(before), self.rng.describe(after)))
        self.rng.restore(original_rng)
        _require_same_observed(original_observed, _observe(layer, hidden.device), "capture_rollback")
        self.parameters.verify(layer.named_parameters())

    def _check_output(self, result):
        if (type(result) is not tuple or len(result) != 2 or result[1] is not None
                or result[0].shape != self.output.shape or result[0].dtype != self.output.dtype):
            raise RuntimeError("unexpected native vision layer output")

    @staticmethod
    def _check_thd(packed, offsets):
        if (packed.qkv_format != "thd" or packed.max_seqlen_kv != packed.max_seqlen_q
                or tuple(packed.cu_seqlens_q.cpu().tolist()) != offsets
                or tuple(packed.cu_seqlens_kv.cpu().tolist()) != offsets):
            raise RuntimeError("runtime THD frame boundaries changed")

    def _copy_inputs(self, hidden, rope, packed):
        self.x.copy_(hidden)
        self.rope.copy_(rope)
        self.offsets.copy_(packed.cu_seqlens_q)

    def replay(self, hidden, kwargs, offsets):
        packed, rope = kwargs["packed_seq_params"], kwargs["rotary_pos_emb"]
        key = thd_key(device=hidden.device, dtype=hidden.dtype, hidden=hidden.shape[-1], offsets=offsets,
                      max_seqlen=packed.max_seqlen_q, rope_shape=tuple(rope.shape),
                      layer_start=self.key.layer_start, layer_count=1)
        if key != self.key or tuple(hidden.shape) != tuple(self.x.shape):
            raise RuntimeError("graph signature changed")
        self._check_thd(packed, offsets)
        self.parameters.verify(self.layer.named_parameters())
        self._copy_inputs(hidden, rope, packed)
        observed = _observe(self.layer, hidden.device)
        before = self.rng.take()
        self.graph.replay()
        torch.cuda.synchronize(hidden.device)
        after = self.rng.take()
        self.record("logical_graph_replay", None, transition(self.rng.describe(before), self.rng.describe(after)))
        diff = _observed_diff(observed, _observe(self.layer, hidden.device))
        if diff["named_buffers_changed"] or diff["named_buffers_nonfinite"]:
            raise RuntimeError(f"named buffers changed during graph replay: {diff}")
        self.parameters.verify(self.layer.named_parameters())
        return self.output, None
