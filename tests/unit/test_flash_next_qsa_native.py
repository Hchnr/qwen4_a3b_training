from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from qwen_sft.megatron.flash_next.qsa_native import qsa_core_with_aux, selected_blocks_from_native


class _Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(4))

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * self.weight


class _Indexer(nn.Module):
    def __init__(self):
        super().__init__()
        self.n_heads, self.kv_heads, self.head_dim = 2, 1, 4
        self.compress_ratio, self.token_budget = 4, 8
        self.rotary_interleaved = False
        self.config = SimpleNamespace(apply_rotary_pos_emb_in_fp32=False,
                                      context_parallel_size=1, tensor_model_parallel_size=1)
        self.index_qk_proj = nn.Linear(6, 12, bias=False)
        self.q_layernorm, self.k_layernorm = _Norm(), _Norm()


class _Core(nn.Module):
    softmax_scale = 0.5

    def __init__(self, selection):
        super().__init__()
        self._selection = selection

    def set_selection(self, selection):
        self._selection = selection

    def forward(self, q, k, v, mask, **kwargs):
        assert self._selection is not None
        return (q + k.repeat_interleave(2, dim=1) + v.repeat_interleave(2, dim=1)).flatten(1)


class _DenseQSASelection:
    pass


def selection_for(lengths, budget=2):
    bits, docs, positions = [], [], []
    for doc, length in enumerate(lengths):
        for pos in range(length):
            candidates = (pos + 1) // 4
            chosen = list(range(min(candidates, budget)))
            if candidates > budget:
                chosen = [0, candidates - 1]
            bits.append(sum(1 << x for x in chosen))
            docs.append(doc)
            positions.append(pos)
    return SimpleNamespace(doc_ids=torch.tensor([docs]), positions=torch.tensor([positions]),
                           selected_bits=torch.tensor(bits, dtype=torch.uint8), bits_per_row=1,
                           compress_ratio=4, key_doc_ids=None, key_positions=None, cp_layout=None)


def test_decode_dense_and_native_selection_and_reject_corruption():
    lengths = [12, 8]
    native = selection_for(lengths)
    ids = selected_blocks_from_native(native, lengths, lengths, block_size=4, budget=2, device=torch.device('cpu'))
    assert ids[0][11].tolist() == [0, 2]
    assert ids[0][2].tolist() == [-1, -1]
    dense = selected_blocks_from_native(_DenseQSASelection(), [8], [8], block_size=4, budget=2, device=torch.device('cpu'))
    assert dense[0][-1].tolist() == [0, 1]
    with pytest.raises(ValueError, match='dense'):
        selected_blocks_from_native(_DenseQSASelection(), [12], [12], block_size=4, budget=2, device=torch.device('cpu'))
    native.selected_bits[0] = 1
    with pytest.raises(ValueError, match='noncausal'):
        selected_blocks_from_native(native, lengths, lengths, block_size=4, budget=2, device=torch.device('cpu'))


def test_core_aux_explicit_checkpoint_outputs_match_gradients():
    torch.manual_seed(81)
    indexer = _Indexer()
    selection = selection_for([12, 8])
    core = _Core(selection)
    hidden = torch.randn(20, 1, 6, requires_grad=True)
    freqs = torch.randn(20, 1, 1, 2)
    q = torch.randn(20, 2, 4, requires_grad=True)
    k = torch.randn(20, 1, 4, requires_grad=True)
    v = torch.randn(20, 1, 4, requires_grad=True)
    packed = SimpleNamespace(qkv_format='thd', local_cp_size=None)

    def invoke(q, k, v, hidden, freqs):
        result = qsa_core_with_aux(core_attention=core, indexer=indexer, selection=selection, hidden_states=hidden,
                                   rotary_pos_emb=freqs, query=q, key=k, value=v,
                                   attention_mask=None, packed_seq_params=packed,
                                   segment_lengths=[12, 8], query_chunk=3)
        assert (result.valid_queries, result.pruned_queries) == (14, 1)
        return result.attention_output, result.kl_sum

    params = (q, k, v, *indexer.parameters())
    out, kl = invoke(q, k, v, hidden, freqs)
    expected = torch.autograd.grad(out.square().sum() + kl, params)
    out2, kl2 = checkpoint(invoke, q, k, v, hidden, freqs, use_reentrant=False)
    core._selection = None  # Simulate another microbatch changing the mutable native slot.
    observed = torch.autograd.grad(out2.square().sum() + kl2, params)
    torch.testing.assert_close(out, out2)
    torch.testing.assert_close(kl, kl2)
    for a, b in zip(expected, observed, strict=True):
        torch.testing.assert_close(a, b)
    assert all(g.abs().sum() > 0 for g in observed[3:])
    assert hidden.grad is None
    indexer.requires_grad_(False)
    with pytest.raises(ValueError, match='unfrozen'):
        invoke(q, k, v, hidden, freqs)


def test_qsa_sampling_preserves_actual_forward_and_gradient(tmp_path):
    from qwen_sft.megatron.flash_next.mfu_runtime import FlashRuntimeAudit, capture_forward

    torch.manual_seed(82)
    indexer, selection = _Indexer(), selection_for([12, 8])
    core = _Core(selection)
    hidden = torch.randn(20, 1, 6, requires_grad=True)
    freqs = torch.randn(20, 1, 1, 2)
    q = torch.randn(20, 2, 4, requires_grad=True)
    k = torch.randn(20, 1, 4, requires_grad=True)
    v = torch.randn(20, 1, 4, requires_grad=True)
    packed = SimpleNamespace(qkv_format='thd', local_cp_size=None)

    def run():
        return qsa_core_with_aux(core_attention=core, indexer=indexer, selection=selection, hidden_states=hidden,
                                 rotary_pos_emb=freqs, query=q, key=k, value=v, attention_mask=None,
                                 packed_seq_params=packed, segment_lengths=[12, 8], query_chunk=3)

    params = (q, k, v, *indexer.parameters())
    baseline = run()
    bg = torch.autograd.grad(baseline.attention_output.square().sum() + baseline.kl_sum, params)
    ticks = iter((1., 2.))
    audit = FlashRuntimeAudit(tmp_path, 1, rank=0, world_size=1, dp_rank=0, dp_size=1,
                              synchronize=lambda: None, clock=lambda: next(ticks))
    audit.begin(1)
    with capture_forward(audit):
        sampled = run()
    sg = torch.autograd.grad(sampled.attention_output.square().sum() + sampled.kl_sum, params)
    audit.end()
    torch.testing.assert_close(baseline.attention_output, sampled.attention_output, rtol=0, atol=0)
    torch.testing.assert_close(baseline.kl_sum, sampled.kl_sum, rtol=0, atol=0)
    for x, y in zip(bg, sg, strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    assert len(audit.qsa) == 1 and audit.qsa[0]['kl_queries'] == sampled.valid_queries
    assert audit.qsa[0]['main_attention_backend'] == 'UNOBSERVED'
    assert audit.qsa[0]['indexer_input_rows'] == 20
    assert audit.qsa[0]['selection_type'] == 'SimpleNamespace'


def test_packed_dense_selection_preserves_kl_and_indexer_gradients():
    # 4-token blocks, 2-block budget; segment max 11 means every visible
    # complete block is selected. The third segment represents padding.
    torch.manual_seed(83)
    lengths, valid = [11, 9, 2], [11, 9, 0]
    indexer, native = _Indexer(), selection_for(lengths)
    core = _Core(native)
    hidden = torch.randn(sum(lengths), 1, 6, requires_grad=True)
    freqs = torch.randn(sum(lengths), 1, 1, 2)
    q = torch.randn(sum(lengths), 2, 4, requires_grad=True)
    k = torch.randn(sum(lengths), 1, 4, requires_grad=True)
    v = torch.randn(sum(lengths), 1, 4, requires_grad=True)
    packed = SimpleNamespace(qkv_format='thd', local_cp_size=None)

    def run(selection):
        return qsa_core_with_aux(core_attention=core, indexer=indexer, selection=selection,
                                 hidden_states=hidden, rotary_pos_emb=freqs, query=q, key=k, value=v,
                                 attention_mask=None, packed_seq_params=packed, segment_lengths=lengths,
                                 valid_lengths=valid, query_chunk=3)
    params = (q, k, v, *indexer.parameters())
    reference = run(native)
    expected = torch.autograd.grad(reference.attention_output.square().sum() + reference.kl_sum, params)
    candidate = run(_DenseQSASelection())
    actual = torch.autograd.grad(candidate.attention_output.square().sum() + candidate.kl_sum, params)
    torch.testing.assert_close(reference.attention_output, candidate.attention_output, rtol=0, atol=0)
    torch.testing.assert_close(reference.kl_sum, candidate.kl_sum, rtol=0, atol=0)
    assert (reference.valid_queries, reference.pruned_queries) == (candidate.valid_queries, candidate.pruned_queries)
    for lhs, rhs in zip(expected, actual, strict=True):
        torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)
    assert all(g.abs().sum() > 0 for g in actual[3:])
