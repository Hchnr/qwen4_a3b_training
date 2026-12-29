from types import SimpleNamespace

import pytest
import torch

from qwen_sft.data.loader import Fetched, TransactionalLoader
from qwen_sft.data.schedule import SourceSchedule
from qwen_sft.megatron.flash_next.update_batch import LossCounts, UpdateBatchBuffer, batch_loss_counts


def batch(mask, physical, segments=()):
    return SimpleNamespace(input_ids=torch.zeros((1, len(mask)), dtype=torch.long),
                           loss_mask=torch.tensor([mask], dtype=torch.float32),
                           lengths=SimpleNamespace(physical=physical), segment_lengths=segments,
                           pixel_values=torch.ones((4, 8)), image_grid_thw=torch.tensor([[1, 2, 2]]))


def make_loader(batches, ga=3):
    def fetch(candidate):
        return Fetched(batches[candidate.global_id % len(batches)], str(candidate.global_id), 0, {})
    return TransactionalLoader(SourceSchedule([1], seed=7), [[(i * 10, 10) for i in range(8)]], fetch,
                               dp_rank=0, dp_size=1, grad_accumulation=ga, fingerprints={'test': 'v1'})


def test_counts_independent_documents_and_padding():
    b = batch([0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0], 7, (4, 3, 3, 2))
    assert batch_loss_counts(b, trunk_qsa_layers=2) == LossCounts(5, 4, (1, 1, 0))
    assert batch_loss_counts(batch([0, 1, 0, 0], 2), trunk_qsa_layers=1) == LossCounts(1, 1, (0, 0))
    assert batch_loss_counts(batch([1] * 4096, 4096), trunk_qsa_layers=1) == LossCounts(4096, 4095, (4093, 4092))


def test_stages_exact_ga_and_commits_only_at_update_boundary():
    batches = [batch([0, 1, 1, 1, 0], 4, (4, 1)), batch([1, 0, 1, 0, 0], 4, (4, 1))]
    loader = make_loader(batches)
    buffer = UpdateBatchBuffer(loader, accumulation=3, dp_group=None, reduction_device='cpu', trunk_qsa_layers=1)
    count = buffer.begin_update()
    assert count == LossCounts(8, 7, (3, 0))
    assert len(loader.pending) == 3 and loader.iteration == 0
    with pytest.raises(RuntimeError, match='during a staged update'):
        buffer.save_state()
    assert [next(buffer), next(buffer), next(buffer)] == [batches[0], batches[1], batches[0]]
    with pytest.raises(RuntimeError, match='already been consumed'):
        next(buffer)
    with pytest.raises(RuntimeError, match='must be committed'):
        buffer.finish_update()
    loader.commit_update(1)
    buffer.finish_update()
    assert loader.iteration == 1 and not loader.pending
    state = buffer.save_state()
    restored_loader = make_loader(batches)
    restored = UpdateBatchBuffer(restored_loader, accumulation=3, dp_group=None, reduction_device='cpu',
                                 trunk_qsa_layers=1)
    restored.restore_state(state)
    assert restored.save_state() == state
    buffer.begin_update()
    restored.begin_update()
    assert next(buffer) is batches[1] and next(restored) is batches[1]
    loader.abort()
    restored_loader.abort()


def test_invalid_padding_and_failed_staging_abort():
    bad = batch([0, 1, 1, 1], 3, (3, 1))
    loader = make_loader([bad], ga=1)
    buffer = UpdateBatchBuffer(loader, accumulation=1, dp_group=None, reduction_device='cpu')
    with pytest.raises(RuntimeError, match='staging failed') as error:
        buffer.begin_update()
    assert 'padding' in str(error.value.__cause__)
    with pytest.raises(RuntimeError, match='closed'):
        next(loader)

    empty = make_loader([batch([0, 0, 0, 0], 4)], ga=1)
    buffer = UpdateBatchBuffer(empty, accumulation=1, dp_group=None, reduction_device='cpu')
    with pytest.raises(RuntimeError, match='no global supervised tokens'):
        buffer.begin_update()
    with pytest.raises(RuntimeError, match='closed'):
        next(empty)


def test_real_boundary_must_match_packed_segments():
    with pytest.raises(ValueError, match='inside a segment'):
        batch_loss_counts(batch([1, 1, 1, 0], 3, (4,)))
    with pytest.raises(ValueError, match='binary'):
        batch_loss_counts(batch([0, .5, 0], 3))


@pytest.mark.parametrize('segments,physical,eligible', [
    ((2051, 2045), 4096, True),
    ((2052, 2044), 4096, False),
    ((2044, 2052), 2044, False),  # padding is a physical attention segment too
])
def test_strict_shortcut_checks_each_physical_segment(segments, physical, eligible):
    sample = batch([1] + [0] * 4095, physical, segments)
    loader = make_loader([sample], ga=1)
    queue = UpdateBatchBuffer(loader, accumulation=1, dp_group=None, reduction_device='cpu',
                              require_dense_qsa_shortcut=True)
    if eligible:
        assert queue.begin_update().ce == 1
        assert next(queue) is sample
        loader.abort()
    else:
        with pytest.raises(RuntimeError, match='staging failed') as error:
            queue.begin_update()
        assert 'strict packed QSA budget' in str(error.value.__cause__)


def test_shortcut_guard_defaults_off_and_checks_types():
    sample = batch([1] + [0] * 4095, 4096, (2052, 2044))
    loader = make_loader([sample], ga=1)
    queue = UpdateBatchBuffer(loader, accumulation=1, dp_group=None, reduction_device='cpu')
    assert queue.begin_update().ce == 1
    loader.abort()
    with pytest.raises(ValueError, match='must be boolean'):
        UpdateBatchBuffer(make_loader([sample], ga=1), accumulation=1, dp_group=None,
                          reduction_device='cpu', require_dense_qsa_shortcut=1)
