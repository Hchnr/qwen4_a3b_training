"""Memory-mapped Qwen4 chat records with independently shifted targets."""

from dataclasses import replace
import hashlib

import numpy as np
import torch
import torch.distributed as dist

from qwen_sft.sft.collate import TokenBatch, collate_microbatch
from qwen_sft.sft.conversation import SequenceLengths
from .action58 import _batch_trace
from .loader import Fetched, TransactionalLoader
from .schedule import SourceSchedule


def text_sample(pairs):
    ids, targets = torch.tensor(pairs, dtype=torch.long).T
    mask = targets.ne(-100)
    answer = int(mask.sum())
    if not answer or ids.min() < 0 or targets[mask].min() < 0:
        raise ValueError("Invalid text token or missing assistant supervision")
    return TokenBatch(
        ids[None], targets.masked_fill(~mask, 0)[None], mask.float()[None],
        torch.empty((0, 1536)), torch.empty((0, 3), dtype=torch.long),
        SequenceLengths(len(ids) - answer, answer, 0, len(ids)),
    )


def pack_text(samples, budget, limit):
    batch = collate_microbatch(samples, padding_length=budget, max_segment_length=limit)
    positions = torch.cat([torch.arange(n) for n in batch.segment_lengths])
    return replace(batch, position_ids=positions.view(1, 1, -1).expand(3, 1, -1).contiguous())


def build_text_loader(settings, runtime, dp_group):
    data, sft = settings.data, settings.sft
    records = np.memmap(data.text_path, mode="r", dtype="<i4").reshape(-1, 2)
    digest = hashlib.sha256(records).hexdigest()
    if digest != data.text_sha256:
        raise ValueError("Text shard checksum mismatch")
    starts = np.flatnonzero(records[:, 0] == -1)
    lengths = np.diff(np.append(starts, len(records))) - 1
    if (not len(starts) or starts[0] != 0 or not np.array_equal(lengths, records[starts, 1])
            or lengths.min() < 1 or lengths.max() > sft.max_sequence_length):
        raise ValueError("Invalid text shard offsets or conversation length")

    def fetch(candidate):
        start = starts[candidate.index] + 1
        batch = text_sample(records[start:start + lengths[candidate.index]])
        key = hashlib.sha256(f"{digest}:{candidate.index}".encode()).hexdigest()
        return Fetched(batch, key, 0, dict(_batch_trace(batch), camera_valid=[], state_dims=0,
                                          action_rows=0, action_scalars=0), batch.lengths.physical)

    def collate(samples):
        batch = pack_text([s.batch for s in samples], sft.sequence_length, sft.max_sequence_length)
        trace = dict(samples[0].trace)
        trace.update(_batch_trace(batch), num_questions=len(samples), padding_tokens=batch.padding_tokens,
                     physical_sequence_length=sft.sequence_length, segment_lengths=batch.segment_lengths)
        return batch, trace

    dp = dist.get_world_size(dp_group)
    blocks = np.column_stack((np.arange(len(starts)), np.ones(len(starts), dtype=np.int64)))
    runtime.loader = TransactionalLoader(
        SourceSchedule([1], seed=data.seed, mode="weighted"), [blocks], fetch,
        dp_rank=dist.get_rank(dp_group), dp_size=dp, grad_accumulation=settings.gradient_accumulation(dp),
        fingerprints={"run": settings.fingerprint, "text": digest}, physical_workers=data.physical_workers,
        prefetch_limit=data.prefetch_limit, pack_token_budget=sft.pack_token_budget, collate=collate,
    )
    if data.text_pack_lookahead:
        from .text_packing import PackedTextSharder

        # Text records have one logical stream per DP rank. Reordering the
        # index mapping keeps delivered positions and checkpoint cursors monotonic.
        runtime.loader._sharders[0] = PackedTextSharder(
            runtime.loader._sharders[0], lengths, sft.pack_token_budget, data.text_pack_lookahead,
        )
    return runtime.loader
