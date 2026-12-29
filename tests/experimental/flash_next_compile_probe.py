#!/usr/bin/env python3
"""CPU-only TorchDynamo probe of the pinned project VL/language forward.

Layers and several runtime dependencies are toy stand-ins. No GPU kernels,
FSDP, TE, real QSA attention or optimizer are executed. Backend returns the FX
graph unchanged; graph counts and breaks are diagnostic, not throughput.
"""
import copy
import argparse
import json
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from torch._dynamo.testing import CompileCounter
from torch._dynamo.utils import counters
from torch.utils.checkpoint import checkpoint

from qwen_sft.megatron.flash_next import vl_model
from qwen_sft.megatron.flash_next.mtp import MTPInputFusion
from qwen_sft.megatron.flash_next.mtp_decoder import MTPAdapter, MTPDecoder
from qwen_sft.megatron.flash_next.mtp_shift_vectorized import make_next_input_valid, shift_mtp_inputs_masked

_probe_next_valid = None
_use_vectorized_shift = False


def _vectorized_shift_for_probe(embeddings, labels, loss_mask, segment_lengths, *, valid_lengths):
    # Probe-only stand-in for metadata staged ahead of the compiled forward.
    return shift_mtp_inputs_masked(embeddings, labels, loss_mask, _probe_next_valid)


class Layer(nn.Module):
    def __init__(self, qsa):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.99))
        self.qsa = qsa
        self.per_layer_embedding = None

    def forward(self, hidden, **kwargs):
        out = hidden * self.weight
        if self.qsa:
            return out, (hidden - 0.3).square().mean() * self.weight
        return out, None


class PLE:
    def prepare(self, ids, offsets, group):
        pass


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
        self.decoder.layers[1].per_layer_embedding = PLE()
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


def execute(model, ids, labels, pixels, lengths, valid):
    global _probe_next_valid
    model.zero_grad(set_to_none=True)
    if _use_vectorized_shift:
        _probe_next_valid = make_next_input_valid(lengths, valid, device=ids.device)
    offsets = torch.tensor([0, lengths[0], sum(lengths)], dtype=torch.int32)
    packed = SimpleNamespace(qkv_format='thd', cu_seqlens_q=offsets, cu_seqlens_kv=offsets,
                             cu_seqlens_q_padded=None, cu_seqlens_kv_padded=None, local_cp_size=None)
    pixels = pixels.clone().requires_grad_(True)
    output = model(ids, labels=labels, pixel_values=pixels,
                   image_grid_thw=torch.ones(1, 3, dtype=torch.long), packed_seq_params=packed,
                   flash_metadata={'segment_lengths': lengths, 'valid_lengths': valid})
    values = (output.ce, output.mtp, *output.qsa_sums)
    sum(value.sum() for value in values).backward()
    return ([value.detach().clone() for value in values],
            {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None},
            pixels.grad.detach().clone())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--eager-packed-validation', action='store_true',
                        help='experimentally isolate packed offset validation from tracing')
    parser.add_argument('--vectorized-mtp-shift', action='store_true',
                        help='use a probe-only globally staged fixed-shape MTP mask')
    args = parser.parse_args()
    global _use_vectorized_shift
    _use_vectorized_shift = args.vectorized_mtp_shift
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    torch.manual_seed(321)
    vl_model.resolve_cp_group = lambda group, _: group
    vl_model._rotary_embedding = lambda language, decoder, packed, infer: torch.zeros(16, 1, 1, 2)
    vl_model._project_logits = lambda language, hidden, weight, gather: language.output_layer(hidden)
    vl_model.reorganize_inputs = lambda **kw: (kw['pixel_values'], kw['image_grid_thw'], kw['input_ids'].eq(19))
    vl_model.get_rope_index = lambda *args, **kwargs: (torch.zeros(3, 1, 16, dtype=torch.long), None)
    if args.eager_packed_validation:
        vl_model._packed_lengths = torch.compiler.disable(vl_model._packed_lengths)
    if args.vectorized_mtp_shift:
        vl_model.shift_mtp_inputs = _vectorized_shift_for_probe
    ids = torch.tensor([[2, 19, 4, 5, 6, 7, 8, 9, 10, 19, 11, 12, 13, 14, 15, 0]])
    labels = torch.tensor([[0, 0, 0, 5, 6, 7, 8, 9, 0, 0, 11, 12, 13, 14, 15, 0]])
    pixels = torch.randn(2, 3)
    eager = VL()
    candidate = copy.deepcopy(eager)
    torch._dynamo.reset()
    counters.clear()
    counter = CompileCounter()
    candidate.language_model.compile(backend=counter, dynamic=False, fullgraph=False)
    steps = []
    cases = [((8, 8), (8, 7)), ((8, 8), (8, 7)), ((15, 1), (15, 0)), ((8, 8), (8, 7))]
    for lengths, valid in cases:
        before = counter.frame_count
        expected = execute(eager, ids, labels, pixels, lengths, valid)
        actual = execute(candidate, ids, labels, pixels, lengths, valid)
        assert expected[1].keys() == actual[1].keys()
        for x, y in zip(expected[0], actual[0], strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        for key in expected[1]:
            torch.testing.assert_close(expected[1][key], actual[1][key], rtol=0, atol=0)
        torch.testing.assert_close(expected[2], actual[2], rtol=0, atol=0)
        steps.append({'segment_lengths': lengths, 'valid_lengths': valid, 'new_fx_graphs': counter.frame_count-before,
                      'total_fx_graphs': counter.frame_count})
    print(json.dumps({'scope': 'toy CPU modules; pinned project VL/language/shift/checkpoint forward',
                      'backend': 'torch._dynamo.testing.CompileCounter returns eager FX; dynamic=False, fullgraph=False',
                      'eager_packed_validation': args.eager_packed_validation,
                      'vectorized_mtp_shift': args.vectorized_mtp_shift,
                      'steps': steps, 'graph_breaks': dict(counters['graph_break']),
                      'stats': dict(counters['stats']), 'outputs_and_parameter_pixel_gradients_match': True,
                      'limitations': 'No real QSA/TE/FSDP, GPU, Inductor, production route or throughput; graph counts are diagnostic.'},
                     indent=2))


if __name__ == '__main__':
    main()
