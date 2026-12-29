"""Project QSA decoder layer with explicit auxiliary-loss return.

The class is intentionally not installed into the native model builder yet.
"""

from megatron.bridge.models.qwen.qwen4_exp.modeling.layer_specs import Qwen4ExpHybridLayer
from megatron.bridge.models.qwen.qwen4_exp.modeling.model import Qwen4ExpTransformerLayer

def qsa_layer_forward(layer, hidden_states, *, attention_mask, rotary_pos_emb,
                      packed_seq_params, segment_lengths, valid_lengths=None,
                      input_ids=None, mtp=False, query_chunk=64):
    """Run a non-PLE QSA layer's native mHC, BDA and MLP with explicit KL."""
    if layer.per_layer_embedding is not None:
        raise ValueError('the QSA layer adapter does not support a PLE layer')
    input_norm, residual, attn_state = layer._run_input_layernorm(hidden_states)
    result = layer.self_attention(input_norm, attention_mask, rotary_pos_emb=rotary_pos_emb,
                                   packed_seq_params=packed_seq_params, segment_lengths=segment_lengths,
                                   valid_lengths=valid_lengths, mtp=mtp, query_chunk=query_chunk)
    if not isinstance(result, tuple) or len(result) != 3:
        raise TypeError('Flash-Next QSA attention must return its KL explicitly')
    output, bias, kl_sum = result
    hidden, context = layer.attention_bda_and_cross_attention(
        (output, bias), residual, context=None, context_mask=None,
        inference_context=None, attn_state=attn_state)
    if context is not None:
        raise ValueError('Flash-Next QSA does not support cross-attention context')
    output = layer._forward_mlp(hidden, None, padding_mask=None,
                                packed_seq_params=packed_seq_params, input_ids=input_ids)
    return output, kl_sum


class _FlashNextQSAForward:
    def forward(self, hidden_states, /, attention_mask=None, rotary_pos_emb=None,
                packed_seq_params=None, segment_lengths=None, valid_lengths=None,
                input_ids=None, mtp=False, query_chunk=64, **kwargs):
        if segment_lengths is None or any(value is not None for value in kwargs.values()):
            raise ValueError('Flash-Next QSA layer requires packed metadata and training-only arguments')
        return qsa_layer_forward(self, hidden_states, attention_mask=attention_mask,
                                 rotary_pos_emb=rotary_pos_emb, packed_seq_params=packed_seq_params,
                                 segment_lengths=segment_lengths, valid_lengths=valid_lengths,
                                 input_ids=input_ids, mtp=mtp, query_chunk=query_chunk)


class FlashNextQSALayer(_FlashNextQSAForward, Qwen4ExpHybridLayer):
    """Use the native hybrid-layer constructor and propagate KL explicitly."""


class FlashNextQSAMTPLayer(_FlashNextQSAForward, Qwen4ExpTransformerLayer):
    """Use the native complete-layer constructor for the separate MTP block."""
