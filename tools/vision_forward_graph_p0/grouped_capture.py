"""Disposable three-layer no-grad CUDA graph with explicit checkpoint boundaries.

Opaque TE side effects and production correctness are not established. This
module is used only by the isolated empirical diagnostic, never by training.
"""

import copy

import torch

from capture import _bitwise_equal, _observe, _require_same_observed
from preflight import reject_aliases, thd_key
from rng_trace import CUDAState, transition


def check_packed_metadata(packed, device):
    allowed = {"qkv_format", "cu_seqlens_q", "cu_seqlens_kv", "max_seqlen_q", "max_seqlen_kv", "pad_between_seqs"}
    if any(value is not None for name, value in vars(packed).items() if name not in allowed):
        raise RuntimeError("unsupported additional packed-sequence metadata")
    q, kv = packed.cu_seqlens_q, packed.cu_seqlens_kv
    if (packed.qkv_format != "thd" or packed.pad_between_seqs is not False
            or type(q) is not torch.Tensor or type(kv) is not torch.Tensor
            or q.device != device or kv.device != device or q.dtype != torch.int32 or kv.dtype != torch.int32
            or not torch._C._is_alias_of(q, kv)):
        raise RuntimeError("unsupported native THD offsets or layout")


class GroupedCapture:
    def __init__(self, layers, natives, hidden, kwargs, *, offsets, clock, record):
        if len(layers) != 3 or len(natives) != 3 or torch.is_grad_enabled() or hidden.device.type != "cuda":
            raise RuntimeError("only three CUDA no-grad native layers are supported")
        packed, rope = kwargs.get("packed_seq_params"), kwargs.get("rotary_pos_emb")
        if packed is None or packed.qkv_format != "thd" or type(rope) is not torch.Tensor:
            raise RuntimeError("native THD metadata and RoPE required")
        if any(value is not None for name, value in kwargs.items() if name not in ("packed_seq_params", "rotary_pos_emb")):
            raise RuntimeError("unsupported grouped native forward inputs")
        if hidden.ndim != 3 or hidden.shape[1] != 1 or rope.device != hidden.device:
            raise RuntimeError("unsupported vision hidden or RoPE layout")
        check_packed_metadata(packed, hidden.device)
        self.key = thd_key(device=hidden.device, dtype=hidden.dtype, hidden=hidden.shape[-1], offsets=offsets,
                           max_seqlen=packed.max_seqlen_q, rope_shape=tuple(rope.shape), layer_start=0, layer_count=3)
        self.layers, self.natives, self.record = tuple(layers), tuple(natives), record
        self.rng = CUDAState(hidden.device)
        self.leases = [clock.lease(layer.named_parameters()) for layer in layers]
        self.x, self.rope = torch.empty_like(hidden), torch.empty_like(rope)
        self.offsets = torch.empty_like(packed.cu_seqlens_q)
        self.outputs = [torch.empty_like(hidden) for _ in layers]
        self.before_inputs = [torch.empty_like(hidden) for _ in layers]
        self.after_inputs = [torch.empty_like(hidden) for _ in layers]
        owned_buffers = (self.x, self.rope, self.offsets, *self.outputs, *self.before_inputs, *self.after_inputs)
        reject_aliases(*owned_buffers)
        for buffer in owned_buffers:
            if any(torch._C._is_alias_of(buffer, param) for layer in layers for param in layer.parameters()):
                raise RuntimeError("group buffer aliases a live parameter")
        self.validate_context(hidden, kwargs, offsets, first=True)
        self._copy_inputs(hidden, rope, packed)
        static = copy.copy(packed)
        static.cu_seqlens_q = static.cu_seqlens_kv = self.offsets
        static_kwargs = dict(kwargs, packed_seq_params=static, rotary_pos_emb=self.rope)
        torch.cuda.synchronize(hidden.device)
        origin = self.rng.take()
        observed = [_observe(layer, hidden.device) for layer in layers]

        # Native dry-run records each real checkpoint boundary's RNG state.
        # It is additional work on a disposable model and cannot prove absence
        # of opaque Python/TE side effects.
        self.before, self.after, self.expected = [], [], []
        current = self.x
        for index, native in enumerate(self.natives):
            before = self.rng.take()
            input_copy = current.detach().clone()
            result = native(current, **static_kwargs)
            self._check_result(result, current)
            torch.cuda.synchronize(hidden.device)
            if not torch.equal(current, input_copy):
                raise RuntimeError("native dry-run modified a group boundary input")
            after = self.rng.take()
            self.before.append(before)
            self.after.append(after)
            self.expected.append(result[0].detach().clone())
            record("extra_native_dryrun", index, transition(self.rng.describe(before), self.rng.describe(after)))
            current = result[0]
        self.rng.restore(origin)
        self._check_observed(observed, "dryrun_rollback")

        for warmup in range(2):
            before = self.rng.take()
            current = self.x
            for native in self.natives:
                result = native(current, **static_kwargs)
                self._check_result(result, current)
                current = result[0]
            torch.cuda.synchronize(hidden.device)
            after = self.rng.take()
            record("extra_group_warmup", warmup, transition(self.rng.describe(before), self.rng.describe(after)))
            self.rng.restore(origin)
            self._check_observed(observed, "warmup_rollback")

        before = self.rng.take()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            current = self.x
            boundaries = [self.x]
            for index, native in enumerate(self.natives):
                self.before_inputs[index].copy_(current)
                result = native(current, **static_kwargs)
                self._check_result(result, current)
                self.after_inputs[index].copy_(current)
                if any(torch._C._is_alias_of(result[0], value) for value in boundaries):
                    raise RuntimeError("group output aliases an earlier boundary")
                if any(torch._C._is_alias_of(result[0], param)
                       for layer in self.layers for param in layer.parameters()):
                    raise RuntimeError("group output aliases a parameter")
                self.outputs[index].copy_(result[0])
                current = result[0]
                boundaries.append(current)
        torch.cuda.synchronize(hidden.device)
        after = self.rng.take()
        record("extra_group_capture", None, transition(self.rng.describe(before), self.rng.describe(after)))
        self.rng.restore(origin)
        self._check_observed(observed, "capture_rollback")
        self._verify_leases()

    @staticmethod
    def _check_result(result, input_tensor):
        if (type(result) is not tuple or len(result) != 2 or result[1] is not None
                or type(result[0]) is not torch.Tensor or result[0].shape != input_tensor.shape
                or result[0].dtype != input_tensor.dtype):
            raise RuntimeError("unexpected grouped native output")
        if torch._C._is_alias_of(result[0], input_tensor):
            raise RuntimeError("grouped native output aliases its input")

    def _check_observed(self, before, stage):
        for layer, original in zip(self.layers, before, strict=True):
            _require_same_observed(original, _observe(layer, self.x.device), stage)

    def _verify_leases(self):
        for lease, layer in zip(self.leases, self.layers, strict=True):
            lease.verify(layer.named_parameters())

    def _copy_inputs(self, hidden, rope, packed):
        self.x.copy_(hidden)
        self.rope.copy_(rope)
        self.offsets.copy_(packed.cu_seqlens_q)

    def validate_context(self, hidden, kwargs, offsets, *, first=False):
        packed, rope = kwargs["packed_seq_params"], kwargs["rotary_pos_emb"]
        if any(value is not None for name, value in kwargs.items() if name not in ("packed_seq_params", "rotary_pos_emb")):
            raise RuntimeError("unsupported grouped native forward inputs")
        check_packed_metadata(packed, hidden.device)
        key = thd_key(device=hidden.device, dtype=hidden.dtype, hidden=hidden.shape[-1], offsets=offsets,
                      max_seqlen=packed.max_seqlen_q, rope_shape=tuple(rope.shape), layer_start=0, layer_count=3)
        if (key != self.key or tuple(hidden.shape) != tuple(self.x.shape)
                or packed.qkv_format != "thd" or packed.max_seqlen_kv != packed.max_seqlen_q
                or tuple(packed.cu_seqlens_q.cpu().tolist()) != offsets
                or tuple(packed.cu_seqlens_kv.cpu().tolist()) != offsets):
            raise RuntimeError("grouped runtime frame signature changed")
        if not first:
            if not torch.equal(rope, self.rope):
                raise RuntimeError("RoPE changed between checkpoint boundaries")
            self._verify_leases()

    def replay(self, hidden, kwargs, offsets, *, check_reference=True):
        # Invalidated epoch must fail before metadata access or CUDA launch.
        self._verify_leases()
        self.validate_context(hidden, kwargs, offsets, first=True)
        self._copy_inputs(hidden, kwargs["rotary_pos_emb"], kwargs["packed_seq_params"])
        observed = [_observe(layer, hidden.device) for layer in self.layers]
        before = self.rng.take()
        if self.rng.describe(before) != self.rng.describe(self.before[0]):
            raise RuntimeError("group replay did not start at the logical layer-0 RNG state")
        self.graph.replay()
        torch.cuda.synchronize(hidden.device)
        after = self.rng.take()
        self.record("group_replay", None, transition(self.rng.describe(before), self.rng.describe(after)))
        if self.rng.describe(after) != self.rng.describe(self.after[-1]):
            raise RuntimeError("group replay RNG differs from three native forwards")
        # TE named buffers must not mutate; RNG intentionally advances.
        self.rng.restore(before)
        self._check_observed(observed, "group_replay_rollback")
        self.rng.restore(after)
        self._verify_leases()
        if any(not _bitwise_equal(a, b) for a, b in zip(self.before_inputs, self.after_inputs, strict=True)):
            raise RuntimeError("captured group modified a checkpoint-boundary input")
        if check_reference and any(not _bitwise_equal(a, b) for a, b in zip(self.outputs, self.expected, strict=True)):
            raise RuntimeError("group replay differs from native dry-run layer boundary")
        return tuple(self.outputs)
