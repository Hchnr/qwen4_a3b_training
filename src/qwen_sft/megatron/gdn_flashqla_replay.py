"""Reuse FlashQLA's forward state inside one packed GDN replay."""

import torch


class _ReplayChunk(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, q, k, v, g, beta, cu_seqlens):
        from flash_qla.ops.gated_delta_rule import chunk

        scale = k.shape[-1] ** -0.5
        with torch.cuda.device(q.device):
            cumulative_g, a, out, h, final_state, cp_cache = chunk.chunk_gated_delta_rule_fwd(
                q, k, v, g, beta, scale=scale, cu_seqlens=cu_seqlens, output_final_state=False,
                output_h=True, auto_cp=False, state_v_first=False, enable_fwd_cp_cache=False, is_train=True,
            )
        if (final_state is not None or cp_cache is not None or h is None or h.ndim != 5
                or h.shape[0] != 1 or h.shape[1] == 0 or h.shape[2:] != (32, 128, 128) or h.dtype != k.dtype
                or h.device != k.device or not h.is_contiguous() or torch._C._is_alias_of(out, h)):
            raise RuntimeError("Unexpected packed SM90 FlashQLA replay state")
        ctx.save_for_backward(q, k, v, cumulative_g, beta, a, h, cu_seqlens)
        return out.to(q.dtype)

    @staticmethod
    @torch.autograd.function.once_differentiable
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, dout):
        from flash_qla.ops.gated_delta_rule import chunk

        q, k, v, g, beta, a, h, cu_seqlens = ctx.saved_tensors
        with torch.cuda.device(q.device):
            # Match chunk_gated_delta_rule_bwd with CP disabled, no dht or dh0,
            # and the existing BF16 state layout. The replay already wrote h.
            dq, dk, dv, dg, db, dh0 = chunk.fused_gdr_bwd(
                q=q, k=k, v=v, a=a, g=g, b=beta, do=dout.contiguous(), dht=None, h=h,
                scale=k.shape[-1] ** -0.5, cu_seqlens=cu_seqlens, state_v_first=False, output_dh0=False,
            )
            if dh0 is not None or dg.dtype != torch.float32:
                raise RuntimeError("Unexpected packed SM90 FlashQLA replay gradient")
            dq = chunk.group_reduce_vector(dq, k.shape[-2])
            dk = chunk.group_reduce_vector(dk, k.shape[-2])
            dg = chunk.chunk_local_cumsum(
                dg, chunk_size=a.shape[-1], reverse=True, cu_seqlens=cu_seqlens, zero_last_chunk=True,
            )
        return dq.to(q), dk.to(k), dv.to(v), dg.to(g), db.to(beta), None


def replay_flashqla_chunk(q, k, v, g, beta, cu_seqlens):
    # The pinned FlashQLA input guard compacts these tensors and selects their
    # device. Require the packed offsets to stay the same object for host metadata.
    if not cu_seqlens.is_contiguous():
        raise ValueError("FlashQLA replay requires the original contiguous packed offsets")
    prepared = getattr(cu_seqlens, "_flash_qla_prepared_varlen", None)
    cp_context = getattr(prepared, "cp_context", None)
    if cp_context is not None and (cp_context.is_inter or cp_context.is_intra or cp_context.cu_seqlens is not cu_seqlens):
        raise ValueError("FlashQLA replay state requires the original context-parallel-free offsets")
    return _ReplayChunk.apply(q.contiguous(), k.contiguous(), v.contiguous(), g.contiguous(), beta.contiguous(),
                              cu_seqlens)
