"""Explicit layer and checkpoint output plumbing for a packed decoder stack.

This helper is a prospective stack component, not a replacement for the pinned
HybridStack. The model adapter must retain its PLE preparation, visual/mRoPE
state, final mixer, FSDP wrapping, RNG tracker and any parallel group setup.
"""

import torch


def run_layers_with_qsa(layers, hidden_states, *, qsa_layer_indices, attention_mask,
                        rotary_pos_emb, packed_seq_params, segment_lengths,
                        valid_lengths=None, input_ids=None, checkpoint_indices=(),
                        checkpoint_fn=None, non_recomputable_indices=(1,), query_chunk=64,
                        mtp=False):
    """Run layers through __call__, returning hidden and a tuple of KL scalars.

    Indices are zero-based. checkpoint_fn accepts (function, hidden_tensor) and
    returns the function's tensor or tensor tuple. The actual training adapter
    must provide a Megatron-compatible checkpoint implementation with RNG state.
    """
    layers = tuple(layers)
    qsa = set(qsa_layer_indices)
    recompute = set(checkpoint_indices)
    non_recomputable = set(non_recomputable_indices)
    if (any(type(i) is not int or i < 0 or i >= len(layers) for i in qsa | recompute)
            or recompute & non_recomputable or (recompute and checkpoint_fn is None)):
        raise ValueError('invalid QSA or activation checkpoint layer indices')
    losses = []
    for index, layer in enumerate(layers):
        is_qsa = index in qsa

        def run_one(hidden, layer=layer, is_qsa=is_qsa):
            kwargs = dict(attention_mask=attention_mask, rotary_pos_emb=rotary_pos_emb,
                          packed_seq_params=packed_seq_params, input_ids=input_ids)
            if is_qsa:
                kwargs.update(segment_lengths=segment_lengths, valid_lengths=valid_lengths,
                              query_chunk=query_chunk, mtp=mtp)
                return layer(hidden, **kwargs)
            output, context = layer(hidden, **kwargs)
            if context is not None:
                raise ValueError('the stack adapter does not support cross-attention context')
            return output

        result = checkpoint_fn(run_one, hidden_states) if index in recompute else run_one(hidden_states)
        if is_qsa:
            hidden_states, kl_sum = result
            if not isinstance(kl_sum, torch.Tensor) or kl_sum.ndim != 0:
                raise ValueError('QSA layer must return a scalar KL sum')
            losses.append(kl_sum)
        else:
            hidden_states = result
    return hidden_states, tuple(losses)
