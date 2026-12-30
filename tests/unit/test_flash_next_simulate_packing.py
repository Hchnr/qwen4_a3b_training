import io
import json
import tarfile

import pytest

from tools.flash_next_simulate_packing import _lengths, _simulate


def _archive(path, *, duplicate=False, bad_padding=False, negative_padding=False):
    with tarfile.open(path, 'w:gz') as outer:
        for node in range(2):
            blob = io.BytesIO()
            with tarfile.open(fileobj=blob, mode='w:gz') as inner:
                for rank in range(node * 8, node * 8 + 8):
                    rows = []
                    for slot in range(4):
                        row = {'rank': rank, 'iteration': slot // 2 + 1, 'optimizer_step': slot // 2 + 1,
                               'global_id': slot, 'physical_sequence_length': 8, 'sequence_length': 3,
                               'padding_tokens': 5, 'samples': [{'sequence_length': 1}, {'sequence_length': 2}]}
                        if duplicate and rank == 0 and slot == 3:
                            row['global_id'] = 2
                        if bad_padding and rank == 0 and slot == 0:
                            row['padding_tokens'] = 4
                        if negative_padding and rank == 0 and slot == 0:
                            row['physical_sequence_length'] = 2
                            row['padding_tokens'] = -1
                        rows.append(json.dumps(row))
                    content = ('\n'.join(rows) + '\n').encode()
                    info = tarfile.TarInfo(f'trace/dp_rank_{rank:05d}.jsonl')
                    info.size = len(content)
                    inner.addfile(info, io.BytesIO(content))
            raw = blob.getvalue()
            info = tarfile.TarInfo(f'flash-omp8-final-redacted/node{node}.tar.gz')
            info.size = len(raw)
            outer.addfile(info, io.BytesIO(raw))


def test_greedy_packing_keeps_rank_boundaries_and_tail():
    result = _simulate([[3, 3, 2], [3, 3, 2]], 5)
    assert result['packs'] == 4
    assert result['nonpadding_tokens'] == 16
    assert result['physical_tokens'] == 20
    assert result['nonpadding_fraction'] == 0.8
    assert result['mean_samples_per_pack'] == 1.5
    with pytest.raises(ValueError, match='never truncates'):
        _simulate([[6]], 5)


def test_two_node_archive_and_invalid_trace_rejected(tmp_path):
    archive = tmp_path / 'source.tar.gz'
    _archive(archive)
    ranks, sequences = _lengths(archive, 1, 2, 2)
    assert sequences == 64 and len(ranks) == 16
    assert _simulate(ranks, 8)['nonpadding_tokens'] == 192
    _archive(archive, duplicate=True)
    with pytest.raises(ValueError, match='microbatch slots'):
        _lengths(archive, 1, 2, 2)
    _archive(archive, bad_padding=True)
    with pytest.raises(ValueError, match='padding geometry'):
        _lengths(archive, 1, 2, 2)
    _archive(archive, negative_padding=True)
    with pytest.raises(ValueError, match='padding geometry'):
        _lengths(archive, 1, 2, 2)
