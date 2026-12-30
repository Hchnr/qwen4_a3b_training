"""Analytic counters for a verified dense QSA sentinel; CPU-only prototype.

This module does not select experts or change model execution. It is intended
to compare accounting against explicitly expanded causal block IDs before a
guarded runtime integration is considered. Callers must independently verify
the exact native dense-selection sentinel and its document boundaries.
"""
from __future__ import annotations


def dense_geometry(valid_lengths, *, block_size, budget_blocks, query_chunk, mtp=False):
    if (not isinstance(valid_lengths, (tuple, list)) or not valid_lengths
            or any(type(n) is not int or n < 0 for n in valid_lengths)
            or type(block_size) is not int or block_size < 1
            or type(budget_blocks) is not int or budget_blocks < 1
            or type(query_chunk) is not int or query_chunk < 1 or type(mtp) is not bool):
        raise ValueError('invalid dense QSA geometry')
    if any(n // block_size > budget_blocks for n in valid_lengths):
        raise ValueError('dense sentinel does not cover all blocks')
    counts = {'useful_main_queries': 0, 'useful_candidate_block_pairs_from_lengths': 0,
              'kl_queries': 0, 'kl_candidate_score_cells': 0,
              'kl_selected_block_pairs': 0, 'kl_teacher_token_pairs': 0,
              'useful_main_selected_block_pairs': 0, 'useful_main_visible_token_pairs': 0}
    for real in valid_lengths:
        end = max(0, real - int(mtp))
        full, remainder = divmod(end, block_size)
        # Sum floor((position + 1) / block_size) across positions 0..end-1.
        selected = block_size * full * (full - 1) // 2 + full * (remainder + 1)
        visible = end * (end + 1) // 2
        skipped = min(end, block_size - 1)
        skipped_visible = skipped * (skipped + 1) // 2
        counts['useful_main_queries'] += end
        counts['useful_candidate_block_pairs_from_lengths'] += selected
        counts['useful_main_selected_block_pairs'] += selected
        counts['useful_main_visible_token_pairs'] += visible
        counts['kl_queries'] += max(0, end - block_size + 1)
        counts['kl_selected_block_pairs'] += selected
        counts['kl_teacher_token_pairs'] += visible - skipped_visible
        for start in range(block_size - 1, end, query_chunk):
            stop = min(end, start + query_chunk)
            counts['kl_candidate_score_cells'] += (stop - start) * (stop // block_size)
    return counts
