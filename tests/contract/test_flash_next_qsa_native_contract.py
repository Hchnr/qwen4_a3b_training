"""Check QSA bitset extraction against the pinned selector and attention mask."""

import os

import pytest
import torch


@pytest.mark.skipif(os.environ.get('QWEN_MEGATRON_CPU_CONTRACT') != '1', reason='requires pinned Megatron')
@pytest.mark.parametrize('lengths,budget', [([12, 8], 2), ([8, 5], 2)])
def test_pinned_bitset_is_decoded_without_reselecting(lengths, budget):
    from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import QSASelection, build_qsa_dense_mask
    from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa_selection import select_document_blocks
    from qwen_sft.megatron.flash_next.qsa_native import selected_blocks_from_native

    torch.manual_seed(98)
    total = sum(lengths)
    num_blocks = max(lengths) // 4
    docs = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
    positions = torch.cat([torch.arange(n) for n in lengths])
    q = torch.randn(total, 2, 4)
    keys = torch.randn(len(lengths), num_blocks, 4)
    valid_blocks = torch.arange(num_blocks)[None, :] < torch.tensor(lengths)[:, None] // 4
    bits, all_selected = select_document_blocks(q, keys, valid_blocks, docs, positions,
                                                compress_ratio=4, block_topk=budget)
    byte_count = bits.shape[1]
    selection = QSASelection(doc_ids=docs[None, :], positions=positions[None, :],
                             selected_bits=bits.flatten(), bits_per_row=byte_count,
                             bits_per_row_t=torch.tensor(byte_count), compress_ratio=4,
                             all_selected=all_selected)
    unpacked = selected_blocks_from_native(selection, lengths, lengths, block_size=4,
                                            budget=budget, device=q.device)
    mask = build_qsa_dense_mask(selection, total)[0]
    offset = 0
    for doc, length in enumerate(lengths):
        for position in range(length):
            selected = set(unpacked[doc][position].tolist()) - {-1}
            for block in range((position + 1) // 4):
                assert bool(mask[offset + position, offset + block * 4]) == (block in selected)
            assert mask[offset + position, :offset].sum().item() == 0
        offset += length
