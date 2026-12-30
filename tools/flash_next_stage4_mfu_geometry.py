"""Geometry-only bridge for no-save research MFU audit; not a trainer.

The source replay record remains nonserializable.  This adapter derives only
batch geometry and a new trial-local slot number from the actual staged
TokenBatch; it never serializes source occurrences, labels, image pixels, or
their hashes.  The caller must commit the session successfully *before*
passing these records to FlashRuntimeAudit.commit().
"""
from dataclasses import dataclass

import torch

from qwen_sft.megatron.flash_next.mfu_runtime import FlashRuntimeAudit
from qwen_sft.megatron.flash_next.update_batch import batch_loss_counts
from tools.flash_next_stage4_no_save_replay import NoSaveReplaySession, _Pending


@dataclass(frozen=True)
class ReplayGeometryRecord:
    """Public geometry only; global_id is a new, contiguous experiment slot."""

    global_id: int
    sequence_length: int
    physical_sequence_length: int
    supervised_tokens: int

    def to_record(self):
        return {'global_id': self.global_id, 'sequence_length': self.sequence_length,
                'physical_sequence_length': self.physical_sequence_length,
                'padding_tokens': self.physical_sequence_length - self.sequence_length,
                'supervised_tokens': self.supervised_tokens}


def capture_pending_geometry(session):
    """Validate all pending microbatches and return geometry-only records.

    This local function does not vote, commit, write files or publish success.
    A distributed callback must agree on local validation errors across the
    relevant ranks before any rank proceeds to coordinated commit.
    """
    if not isinstance(session, NoSaveReplaySession) or session._closed:
        raise ValueError('requires an open no-save research session')
    loader, buffer = session.loader, session.buffer
    ga = loader.grad_accumulation
    if (buffer.loader is not loader or buffer.global_counts is None or buffer.cursor != ga
            or len(buffer.batches) != ga or len(loader.pending) != ga):
        raise ValueError('research update is not fully staged and consumed')
    records = []
    for slot, (batch, pending) in enumerate(zip(buffer.batches, loader.pending, strict=True)):
        if not isinstance(pending, _Pending) or pending.rank != loader.dp_rank:
            raise ValueError('research pending record does not match rank')
        if not isinstance(batch.input_ids, torch.Tensor) or batch.input_ids.shape != (1, loader.physical):
            raise ValueError('research batch shape differs from fixed geometry')
        counts = batch_loss_counts(batch)
        physical, actual = int(batch.input_ids.numel()), batch.lengths.physical
        step_slot = loader.iteration * ga + slot
        expected_trace = {'sequence_length': actual, 'physical_sequence_length': physical,
                          'supervised_tokens': counts.ce}
        if pending.global_id != step_slot or pending.trace != expected_trace:
            raise ValueError('research record differs from actual batch geometry')
        records.append(ReplayGeometryRecord(step_slot, actual, physical, counts.ce))
    return tuple(records)


def commit_audited_update(session, audit, *, optimizer_succeeded, router_record):
    """Coordinate geometry validation, local commit and existing runtime audit.

    The caller must already have validated finite loss, grad norm, and every
    applicable native loss, visual and router condition.  On any local or peer
    error this session is closed; model/optimizer mutations cannot be undone.
    Audit files are explicitly INCOMPLETE and may exist on only some ranks if
    a peer fails while writing: a partial set is never a global success marker.
    All ranks must call this function in the same order using a bounded group.
    """
    if not isinstance(session, NoSaveReplaySession):
        raise ValueError('requires a no-save research session')

    def agree_or_abort(local_error):
        try:
            if not session._agree(local_error):
                raise RuntimeError('peer rejected research update')
        except Exception:
            try:
                session.abort()
            except Exception:
                pass
            raise RuntimeError('research update failed; no retry or recovery') from None

    local_error, records = False, None
    try:
        if (type(optimizer_succeeded) is not bool or not optimizer_succeeded
                or not isinstance(audit, FlashRuntimeAudit)
                or getattr(audit, 'iteration', None) != session.loader.iteration + 1):
            raise ValueError('research step has not passed its local checks')
        records = capture_pending_geometry(session)
    except Exception:
        local_error = True
    agree_or_abort(local_error)
    session.commit(optimizer_succeeded=True)

    local_error, payload = False, None
    try:
        payload = audit.commit(records, router_record)
    except Exception:
        local_error = True
    agree_or_abort(local_error)
    return payload
