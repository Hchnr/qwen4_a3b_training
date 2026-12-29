"""Fuse the packed BF16 FlashQLA Q/K gradient reduction and FLA L2 Jacobian."""

import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_l2norm_backward(dq, dk, y, rstd, output, tokens, ROWS: tl.constexpr = 64):
    family = tl.program_id(1)
    start = tl.program_id(0) * ROWS
    row = start + tl.arange(0, ROWS)
    column = tl.arange(0, 128)
    valid = row < tokens * 16
    token = row // 16
    head = row % 16
    # Both raw gradients carry two BF16 value heads per original Q/K head.
    expanded = ((token * 32 + 2 * head) * 128)[:, None] + column[None, :]
    if family == 0:
        gradient = dq
    else:
        gradient = dk
    first = tl.load(gradient + expanded, valid[:, None], other=0.0).to(tl.float32)
    second = tl.load(gradient + expanded + 128, valid[:, None], other=0.0).to(tl.float32)
    # FlashQLA materializes the FP32 sum in BF16 before FLA reads it.
    dy = (first + second).to(tl.bfloat16).to(tl.float32)

    packed = token * 32 + family * 16 + head
    offset = (packed * 128)[:, None] + column[None, :]
    inverse = tl.load(rstd + packed, valid, other=0.0).to(tl.float32)
    normalized = tl.load(y + offset, valid[:, None], other=0.0).to(tl.float32)
    # FLA's D=128 L2norm gradient uses this expression and row reduction.
    dot = tl.sum(dy * normalized, 1)
    dx = dy * inverse[:, None] - dot[:, None] * normalized * inverse[:, None]
    tl.store(output + offset, dx, valid[:, None])


def _reduce_and_normalize(dq, dk, y, rstd):
    if (dq.shape != y.shape or dk.shape != y.shape or dq.dtype != torch.bfloat16 or dk.dtype != dq.dtype
            or y.dtype != dq.dtype or rstd.shape != y.shape[:-1] or rstd.dtype != torch.float32
            or not all(t.is_contiguous() and t.device == dq.device for t in (dq, dk, y, rstd))):
        raise RuntimeError("Expected contiguous packed BF16 FlashQLA head gradients and FP32 inverse norms")
    tokens = y.shape[1]
    output = torch.empty_like(y)
    _grouped_l2norm_backward[(triton.cdiv(tokens * 16, 64), 2)](
        dq, dk, y, rstd, output, tokens, num_warps=8,
    )
    return output


def _normalize_qk(qk):
    from fla.modules.norm.l2norm import l2norm_fwd

    normalized, rstd = l2norm_fwd(qk)
    q, k = normalized.chunk(2, dim=2)
    return q.contiguous(), k.contiguous(), normalized, rstd


class _PackedFlashQLAGroupedQK(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, qk, v, g, beta, cu_seqlens, is_train):
        from flash_qla.ops.gated_delta_rule import chunk

        with torch.cuda.device(qk.device):
            q, k, normalized, rstd = _normalize_qk(qk)
            cumulative, a, output, _, final_state, cp_cache = chunk.chunk_gated_delta_rule_fwd(
                q, k, v, g, beta, scale=128 ** -0.5, cu_seqlens=cu_seqlens,
                output_final_state=False, output_h=False, auto_cp=False,
                enable_fwd_cp_cache=False, is_train=is_train,
            )
        if final_state is not None or cp_cache is not None:
            raise RuntimeError("Unexpected state in packed FlashQLA QK forward")
        ctx.save_for_backward(q, k, v, cumulative, beta, a, cu_seqlens, normalized, rstd)
        return output

    @staticmethod
    @torch.autograd.function.once_differentiable
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, dout):
        from flash_qla.ops.gated_delta_rule import chunk

        q, k, v, cumulative, beta, a, cu_seqlens, normalized, rstd = ctx.saved_tensors
        with torch.cuda.device(q.device):
            h, _, _ = chunk.fused_gdr_h(
                k=k, v=v, a=a, g=cumulative, b=beta, cu_seqlens=cu_seqlens,
                output_final_state=False, output_h=True,
            )
            dq, dk, dv, dg, dbeta, dh0 = chunk.fused_gdr_bwd(
                q=q, k=k, v=v, a=a, g=cumulative, b=beta, do=dout.contiguous(), dht=None,
                h=h, scale=128 ** -0.5, cu_seqlens=cu_seqlens, output_dh0=False,
            )
            if dh0 is not None or dg.dtype != torch.float32:
                raise RuntimeError("Unexpected FlashQLA QK gradient state")
            dqk = _reduce_and_normalize(dq, dk, normalized, rstd)
            dg = chunk.chunk_local_cumsum(
                dg, chunk_size=a.shape[-1], reverse=True, cu_seqlens=cu_seqlens, zero_last_chunk=True,
            )
        return dqk, dv.to(v), dg.to(cumulative), dbeta.to(beta), None, None


@torch.compiler.disable
def packed_flashqla_grouped_qk(qk, v, g, beta, cu_seqlens, is_train):
    if (not qk.is_cuda or qk.ndim != 4 or qk.shape[0] != 1 or qk.shape[2:] != (32, 128)
            or qk.dtype != torch.bfloat16 or v.shape != qk.shape or v.dtype != qk.dtype
            or g.shape != qk.shape[:-1] or beta.shape != g.shape or g.dtype != torch.float32
            or beta.dtype != g.dtype or cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2
            or cu_seqlens.dtype != torch.int32
            or not all(t.is_contiguous() and t.device == qk.device for t in (qk, v, g, beta, cu_seqlens))):
        raise ValueError("Fused FlashQLA QK backward expects contiguous DP-only BF16 packed GDN inputs")
    prepared = getattr(cu_seqlens, "_flash_qla_prepared_varlen", None)
    context = getattr(prepared, "cp_context", None)
    if context is not None and (context.is_intra or context.is_inter or context.cu_seqlens is not cu_seqlens):
        raise ValueError("Fused FlashQLA QK backward requires the original context-parallel-free offsets")

    if torch.is_grad_enabled():
        return _PackedFlashQLAGroupedQK.apply(qk, v, g, beta, cu_seqlens, is_train)

    from flash_qla import chunk_gated_delta_rule

    q, k, _, _ = _normalize_qk(qk)
    output, _ = chunk_gated_delta_rule(
        q, k, v, g, beta, cu_seqlens=cu_seqlens, auto_cp=False, is_train=is_train,
    )
    return output
