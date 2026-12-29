"""Small structural VL+MTP model for the project forward contract."""

import os
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@pytest.mark.skipif(os.environ.get('QWEN_MEGATRON_CPU_CONTRACT') != '1', reason='requires pinned Megatron')
def test_project_vl_forward_preserves_visual_and_mtp_gradients(monkeypatch):
    from qwen_sft.megatron.flash_next import vl_model
    from qwen_sft.megatron.flash_next.mtp import MTPInputFusion
    from qwen_sft.megatron.flash_next.mtp_decoder import MTPAdapter, MTPDecoder

    class Layer(nn.Module):
        def __init__(self, qsa):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.99))
            self.qsa = qsa
            self.per_layer_embedding = None
        def forward(self, hidden, **kwargs):
            out = hidden * self.weight
            if self.qsa:
                assert kwargs['valid_lengths'] in ((8, 7), (15, 0))
                return out, (hidden - 0.3).square().mean() * self.weight
            return out, None

    class PLE:
        def __init__(self):
            self.calls = []
        def prepare(self, ids, offsets, group):
            self.calls.append((ids.clone(), offsets.clone(), group))

    class Embed(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(20, 4)
        def forward(self, *, input_ids, position_ids):
            return self.emb(input_ids).transpose(0, 1).contiguous()

    class Mixer(nn.Module):
        def forward(self, hidden):
            return hidden.reshape(*hidden.shape[:-1], 4, 4).mean(-2)

    class MTPLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.9))
        def forward(self, hidden, **kwargs):
            assert kwargs['mtp'] is True and kwargs['segment_lengths'] in ((8, 8), (15, 1))
            assert kwargs['valid_lengths'] in ((8, 7), (15, 0))
            return hidden * self.weight, (hidden - 0.1).square().mean() * self.weight

    class Language(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
                                          context_parallel_size=1, sequence_parallel=False,
                                          enable_mhc_connections=False, mhc_num_residual_streams=4,
                                          mtp_num_layers=None, fine_grained_activation_offloading=False,
                                          moe_paged_stash=False)
            self.share_embeddings_and_output_weights = False
            self.embedding = Embed()
            self.decoder = nn.Module()
            self.decoder.layers = nn.ModuleList([Layer(True) for _ in range(13)])
            self.decoder.layers[1] = Layer(False)
            self.ple = PLE()
            self.decoder.layers[1].per_layer_embedding = self.ple
            self.decoder.final_norm = Mixer()
            self.output_layer = nn.Linear(4, 20, bias=False)
            self.rotary_pos_emb = SimpleNamespace(position_ids=None, packed_seq_params=None)
            self.pg_collection = SimpleNamespace(cp='cp-group')
            self.flash_qsa_layer_indices = tuple(i for i in range(13) if i != 1)
            self.flash_checkpoint_indices = (0, 2)
            self.flash_checkpoint_fn = lambda fn, x: checkpoint(fn, x, use_reentrant=False)
        def compute_language_model_loss(self, labels, logits):
            return F.cross_entropy(logits[:, 0].float(), labels[0], reduction='none').unsqueeze(0)
        def forward(self, input_ids, position_ids, attention_mask, **kwargs):
            return vl_model.flash_language_forward(self, input_ids, position_ids, attention_mask, **kwargs)

    class Vision(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_embed = nn.Linear(3, 4, bias=False)
            self.proj = self.patch_embed
            self.merger = nn.Identity()
        def forward(self, *, hidden_states, grid_thw):
            return self.merger(self.patch_embed(hidden_states.to(self.proj.weight.dtype))), None

    class VL(nn.Module):
        def __init__(self):
            super().__init__()
            self.model_config = SimpleNamespace(sequence_parallel=False, vision_config={'spatial_merge_size': 2},
                                                image_token_id=19, video_token_id=18, vision_start_token_id=17)
            self.language_model = Language()
            self.vision_model = Vision()
            self.mtp = MTPAdapter(MTPInputFusion(4), MTPDecoder(MTPLayer(), Mixer(), qsa_auxiliary=True))
        def forward(self, input_ids, **kwargs):
            return vl_model.flash_vl_forward(self, input_ids, **kwargs)

    monkeypatch.setattr(vl_model, 'resolve_cp_group', lambda group, _: group)
    monkeypatch.setattr(vl_model, '_rotary_embedding', lambda language, decoder, packed, infer: torch.zeros(16, 1, 1, 2))
    monkeypatch.setattr(vl_model, '_project_logits', lambda language, hidden, weight, gather: language.output_layer(hidden))
    monkeypatch.setattr(vl_model, 'reorganize_inputs', lambda **kw: (
        kw['pixel_values'], kw['image_grid_thw'], kw['input_ids'].eq(19)))
    monkeypatch.setattr(vl_model, 'get_rope_index', lambda *args, **kwargs: (torch.zeros(3, 1, 16, dtype=torch.long), None))
    model = VL()
    ids = torch.tensor([[2, 19, 4, 5, 6, 7, 8, 9, 10, 19, 11, 12, 13, 14, 15, 0]])
    labels = torch.tensor([[0, 0, 0, 5, 6, 7, 8, 9, 0, 0, 11, 12, 13, 14, 15, 0]])
    pixels = torch.randn(2, 3, requires_grad=True)
    offsets = torch.tensor([0, 8, 16], dtype=torch.int32)
    packed = SimpleNamespace(qkv_format='thd', cu_seqlens_q=offsets, cu_seqlens_kv=offsets,
                             cu_seqlens_q_padded=None, cu_seqlens_kv_padded=None, local_cp_size=None)
    shifted_embeddings = []
    hook = model.mtp.fusion.register_forward_pre_hook(lambda module, args: shifted_embeddings.append(args[1].detach().clone()))
    output = model(ids, labels=labels, pixel_values=pixels, image_grid_thw=torch.ones(1, 3, dtype=torch.long),
                   packed_seq_params=packed, flash_metadata={'segment_lengths': (8, 8), 'valid_lengths': (8, 7)})
    hook.remove()
    assert output.ce.shape == output.mtp.shape == (1, 16)
    assert len(output.qsa_sums) == 13 and output.qsa_queries == (9,) * 12 + (7,)
    assert model.language_model.ple.calls[0][2] == 'cp-group'
    assert model.language_model.rotary_pos_emb.position_ids is None
    assert torch.equal(shifted_embeddings[0][7], torch.zeros_like(shifted_embeddings[0][7]))
    assert torch.equal(shifted_embeddings[0][14:], torch.zeros_like(shifted_embeddings[0][14:]))
    # Original image at token 1 is the MTP next-input feature at position 0.
    torch.testing.assert_close(shifted_embeddings[0][0, 0], model.vision_model.proj(pixels)[0])
    loss = output.ce.sum() + output.mtp.sum() + sum(output.qsa_sums)
    loss.backward()
    assert pixels.grad.abs().sum() > 0 and model.vision_model.proj.weight.grad.abs().sum() > 0
    assert model.language_model.output_layer.weight.grad.abs().sum() > 0
    assert all(layer.weight.grad is not None for layer in model.language_model.decoder.layers)
    assert all(p.grad is not None for p in model.mtp.parameters())

    # Compare the real project VL/language forward with the opt-in module
    # capture enabled. The vision and shared head modules are genuine calls.
    from qwen_sft.megatron.flash_next.mfu_runtime import FlashRuntimeAudit, capture_forward
    baseline_grads = {name: parameter.grad.detach().clone() for name, parameter in model.named_parameters()
                      if parameter.grad is not None}
    baseline_pixels_grad = pixels.grad.detach().clone()
    model.zero_grad(set_to_none=True)
    pixels.grad = None
    ticks = iter((1., 2.))
    audit = FlashRuntimeAudit('/unused', 1, rank=0, world_size=1, dp_rank=0, dp_size=1,
                              synchronize=lambda: None, clock=lambda: next(ticks))
    audit.begin(1)
    with capture_forward(audit):
        sampled = model(ids, labels=labels, pixel_values=pixels, image_grid_thw=torch.ones(1, 3, dtype=torch.long),
                        packed_seq_params=packed, flash_metadata={'segment_lengths': (8, 8), 'valid_lengths': (8, 7)})
    audit.end()
    for x, y in zip((output.ce, output.mtp, *output.qsa_sums),
                    (sampled.ce, sampled.mtp, *sampled.qsa_sums), strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    (sampled.ce.sum() + sampled.mtp.sum() + sum(sampled.qsa_sums)).backward()
    torch.testing.assert_close(pixels.grad, baseline_pixels_grad, rtol=0, atol=0)
    for name, parameter in model.named_parameters():
        if name in baseline_grads:
            torch.testing.assert_close(parameter.grad, baseline_grads[name], rtol=0, atol=0)
        else:
            assert parameter.grad is None
    calls = audit.module_calls
    assert [call['path'] for call in calls] == ['vision_patch', 'vision_merger', 'lm_head', 'mtp_head']
    assert [(c['input_shape'], c['output_shape']) for c in calls] == [
        ([2, 3], [2, 4]), ([2, 4], [2, 4]), ([16, 1, 4], [16, 1, 20]), ([16, 1, 4], [16, 1, 20])]
    assert [c['head_input_rows_from_call_shape'] for c in calls] == [None, None, 16, 16]
    assert all(c['recompute'] == 'unknown' and c['capture_scope'] == 'sampled_model_forward' for c in calls)
    assert not audit.module_observation_errors
    assert not model.vision_model.patch_embed._forward_hooks and not model.vision_model.merger._forward_hooks
    assert not model.language_model.output_layer._forward_hooks

    with pytest.raises(ValueError, match='image inputs'):
        model(ids, labels=labels, pixel_values=None, image_grid_thw=None,
              packed_seq_params=packed, flash_metadata={'segment_lengths': (8, 8), 'valid_lengths': (8, 7)})
    with pytest.raises(ValueError, match='packed offsets'):
        model(ids, labels=labels, pixel_values=pixels, image_grid_thw=torch.ones(1, 3, dtype=torch.long),
              packed_seq_params=packed, flash_metadata={'segment_lengths': (7, 9), 'valid_lengths': (7, 8)})

    # Exercise the real project VL/language forward through its production
    # forward-step adapter, not just a stand-in that accepts arbitrary kwargs.
    # A single collated sample can have no explicit segment lengths; its
    # trailing padding must become a separate, zero-valid THD segment.
    from qwen_sft.megatron.flash_next.forward_step import flash_next_forward_step
    from qwen_sft.megatron.flash_next.update_batch import batch_loss_counts

    model.zero_grad(set_to_none=True)
    mask = torch.tensor([[0., 0., 0., 1., 1., 1., 1., 1., 0., 0., 1., 1., 1., 1., 1., 0.]])
    batch = SimpleNamespace(input_ids=ids, labels=labels, loss_mask=mask,
                            lengths=SimpleNamespace(physical=15), segment_lengths=(), position_ids=None,
                            pixel_values=pixels.detach(), image_grid_thw=torch.ones(1, 3, dtype=torch.long))
    counts = batch_loss_counts(batch)
    assert counts.qsa == (12,) * 12 + (11,)
    result, loss_fn = flash_next_forward_step(iter([batch]), model,
                                              update_buffer=SimpleNamespace(global_counts=counts))
    numerator, tokens, _ = loss_fn(result)
    assert tokens.item() == int(mask.sum()) and result.qsa_queries == counts.qsa
    numerator.backward()
    assert model.vision_model.proj.weight.grad.abs().sum() > 0
    assert model.language_model.output_layer.weight.grad.abs().sum() > 0
    assert all(layer.weight.grad is not None for layer in model.language_model.decoder.layers)
    assert all(p.grad is not None for p in model.mtp.parameters())

    # Same complete native adapter and global denominators with opt-in fixed
    # slots. Compare the actual masked objective and every parameter gradient;
    # unmasked loss values deliberately differ and are not the SFT objective.
    reference_grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    reference_numerator = numerator.detach().clone()
    model.zero_grad(set_to_none=True)
    head_rows = []
    hook = model.language_model.output_layer.register_forward_pre_hook(
        lambda module, args: head_rows.append(args[0].shape[0]))
    try:
        compact, compact_loss_fn = flash_next_forward_step(
            iter([batch]), model, update_buffer=SimpleNamespace(global_counts=counts),
            supervised_head_slots=12)
        compact_numerator, compact_tokens, _ = compact_loss_fn(compact)
        compact_numerator.backward()
    finally:
        hook.remove()
    assert head_rows == [12, 12]
    assert compact_tokens.item() == tokens.item()
    torch.testing.assert_close(compact_numerator, reference_numerator, rtol=1e-6, atol=1e-6)
    for name, parameter in model.named_parameters():
        if name in reference_grads:
            torch.testing.assert_close(parameter.grad, reference_grads[name], rtol=1e-5, atol=1e-6)
        else:
            assert parameter.grad is None

