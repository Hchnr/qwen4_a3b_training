"""Experimental replay-only FlashQLA state reuse. Disabled unless explicitly opted in.

This is not validated for training. In particular, the Hopper forward and
prepare-h kernels implement different numerical recurrences; see the GPU gate.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import hashlib
import os
from pathlib import Path

import torch

_IN_CORE = ContextVar("qwen35_flashqla_checkpoint_core", default=False)
_ENV = "QWEN35_EXPERIMENT_FLASHQLA_REPLAY_H"
_HASHES = {
    "__init__.py": "5a78f87556c18261431f48f1f7e0104d99c1c26cad2d11a217be104bc69f2b29",
    "cp/context.py": "8559283a1d14acdf0d550dbfa7778be80d2afb0fd558a6e2529a224cdd80f3f1",
    "cp/preprocess.py": "52261962adccb3e97cabf3f23c758a554793c86e52bad72d45262273fb7db41e",
    "hopper/fused_fwd.py": "6c777456454290d05f5f4d986b901c3950a32fe5dae96863db85a86eeb318481",
    "hopper/prepare_h.py": "d2559f9f290cb510399b9a058726805af1a42fe12e6a5040e2ec635cf9059513",
}


@contextmanager
def replay_core_scope():
    token = _IN_CORE.set(True)
    try:
        yield
    finally:
        _IN_CORE.reset(token)


def enabled_for_replay():
    if os.environ.get(_ENV) != "1" or not _IN_CORE.get():
        return False
    from megatron.core.activation_policy.recompute.checkpointing import is_activation_recomputing
    return bool(is_activation_recomputing())


@lru_cache(maxsize=1)
def _kernel():
    import flash_qla.ops.gated_delta_rule.chunk as chunk

    if chunk.compute_version != "9.0" or chunk.CHUNK_SIZE != 64:
        raise RuntimeError("Experimental replay-h is restricted to the pinned SM90 FlashQLA")
    root = Path(chunk.__file__).resolve().parent
    for path, expected in _HASHES.items():
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Unrecognized FlashQLA source for replay-h: {path}")
    return chunk


class _ReplayH(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, q, k, v, g, beta, cu_seqlens):
        if not enabled_for_replay():
            raise RuntimeError("Replay-h can only run during the scoped GDN checkpoint replay")
        if not q.is_cuda or torch.cuda.get_device_capability(q.device) != (9, 0):
            raise RuntimeError("Replay-h requires SM90")
        q, k, v, g, beta, cu_seqlens = (t.contiguous() for t in (q, k, v, g, beta, cu_seqlens))
        chunk = _kernel()
        with torch.cuda.device(q.device):
            cp = chunk._auto_intra_cp_context(k, v, cu_seqlens, False, True)
            if cp.is_inter or cp.is_intra or cp.is_zigzag or cp.cu_seqlens is not cu_seqlens:
                raise RuntimeError("Replay-h requires raw THD offsets and no context parallelism")
            scale = k.shape[-1] ** -0.5
            g_sum, a, out, h, final, cp_cache = chunk.chunk_gated_delta_rule_fwd(
                q=q, k=k, v=v, g=g, beta=beta, scale=scale, initial_state=None,
                cu_seqlens=cu_seqlens, output_final_state=False, output_h=True,
                auto_cp=False, state_v_first=False, enable_fwd_cp_cache=False,
                cp_context=cp, is_train=True,
            )
        if final is not None or cp_cache is not None or h is None or h.dtype != k.dtype:
            raise RuntimeError("Unexpected FlashQLA replay-h state")
        # Everything belongs exclusively to this invocation's autograd node.
        ctx.save_for_backward(q, k, v, g_sum, beta, a, cu_seqlens, h)
        ctx.scale = scale
        return out.to(q.dtype)

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, do):
        q, k, v, g, beta, a, cu_seqlens, h = ctx.saved_tensors
        chunk = _kernel()
        with torch.cuda.device(q.device):
            dq, dk, dv, dg, db, dh0 = chunk.fused_gdr_bwd(
                q=q, k=k, v=v, a=a, g=g, b=beta, do=do.contiguous(), dht=None,
                h=h, scale=ctx.scale, cu_seqlens=cu_seqlens, state_v_first=False,
                output_dh0=False,
            )
            if dh0 is not None:
                raise RuntimeError("Unexpected state gradient")
            if k.shape[-2] < v.shape[-2]:
                dq = chunk.group_reduce_vector(dq, k.shape[-2])
                dk = chunk.group_reduce_vector(dk, k.shape[-2])
            if dg.dtype != torch.float32:
                raise RuntimeError("Expected FP32 gate gradient")
            dg = chunk.chunk_local_cumsum(dg, chunk_size=a.shape[-1], reverse=True,
                                          cu_seqlens=cu_seqlens, zero_last_chunk=True)
        return dq.to(q), dk.to(k), dv.to(v), dg.to(g), db.to(beta), None


def replay_h_gdn(q, k, v, g, beta, cu_seqlens):
    if not enabled_for_replay() or not torch.is_grad_enabled():
        raise RuntimeError("Replay-h requires a grad-enabled scoped checkpoint replay")
    if (not q.is_cuda or q.ndim != 4 or q.shape[0] != 1 or q.shape[2:] != (16, 128)
        or k.shape != q.shape or v.shape != (*q.shape[:2], 32, 128)
        or g.shape != v.shape[:3] or beta.shape != g.shape
        or any(t.dtype != torch.bfloat16 for t in (q, k, v))
        or g.dtype != torch.float32 or beta.dtype != torch.float32
        or cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2 or cu_seqlens.dtype != torch.int32
        or any(t.device != q.device for t in (k, v, g, beta, cu_seqlens))):
        raise ValueError("Replay-h requires the packed THD BF16 Qwen3.5 SM90 recurrence")
    return _ReplayH.apply(q, k, v, g, beta, cu_seqlens), None
