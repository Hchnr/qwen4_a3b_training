from types import SimpleNamespace

import torch

from qwen_sft.megatron.flash_next.qsa_packed_shortcut import all_blocks_selected, bind_validated_offsets


def layout(lengths):
    offsets = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    return SimpleNamespace(cu_seqlens_q=offsets, cu_seqlens_kv=offsets,
                           cu_seqlens_q_padded=None, cu_seqlens_kv_padded=None)


def test_all_physical_segments_including_padding_must_fit():
    indexer = SimpleNamespace(compress_ratio=4, block_topk=512)
    config = SimpleNamespace(qsa_force_sparse=False)
    lengths = (2051, 2045)
    packed = layout(lengths)
    assert not all_blocks_selected(packed, lengths, indexer, config)
    bind_validated_offsets(packed, lengths)
    assert all_blocks_selected(packed, lengths, indexer, config)
    assert not all_blocks_selected(packed, (2052, 2044), indexer, config)
    longer = layout((2052, 2044))
    bind_validated_offsets(longer, (2052, 2044))
    assert not all_blocks_selected(longer, (2052, 2044), indexer, config)
    assert not all_blocks_selected(packed, lengths, indexer, SimpleNamespace(qsa_force_sparse=True))


def test_stale_or_replaced_or_padded_offsets_never_use_shortcut():
    indexer = SimpleNamespace(compress_ratio=4, block_topk=512)
    config = SimpleNamespace(qsa_force_sparse=False)
    lengths = (1500, 1500, 1096)
    for change in ('mutate', 'replace', 'pad'):
        packed = layout(lengths)
        bind_validated_offsets(packed, lengths)
        assert all_blocks_selected(packed, lengths, indexer, config)
        if change == 'mutate':
            packed.cu_seqlens_q.add_(1)
        elif change == 'replace':
            packed.cu_seqlens_kv = packed.cu_seqlens_kv.clone()
        else:
            packed.cu_seqlens_q_padded = packed.cu_seqlens_q
        assert not all_blocks_selected(packed, lengths, indexer, config)
