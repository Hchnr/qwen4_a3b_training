"""Unit fixtures only; production audit must use real Action58 data."""
from dataclasses import replace

import pytest
import torch

from qwen_sft.data.action58 import _batch_trace
from qwen_sft.data.loader import Candidate, Delivered
from qwen_sft.sft.action_text import CHAT_END_ID
from qwen_sft.sft.collate import collate_microbatch, collate_one
from qwen_sft.sft.conversation import EncodedSFT, IGNORE_INDEX, IMAGE_TOKEN_ID, SequenceLengths
from tools.flash_native4k.audit_data import check_pack


def make_sample(rows, answer, index):
    patches = rows * 2
    prefix = (10, 248053, *((IMAGE_TOKEN_ID,) * (patches // 4)), 248054, 20)
    ids = (*prefix, answer, CHAT_END_ID, 30)
    batch = collate_one(EncodedSFT(ids, ((IGNORE_INDEX,) * len(prefix)) + (answer, CHAT_END_ID, IGNORE_INDEX),
                                torch.full((patches, 3 * 2 * 16 * 16), float(answer)), torch.tensor([[1, rows, 2]]),
                                (16 * rows, 32), SequenceLengths(len(prefix), 2, patches // 4, len(ids) - 1)))
    candidate = Candidate(index, 27, 0, 0, index, index, 0)
    return batch, Delivered(0, candidate, f'key-{index}', 0, _batch_trace(batch), (), 0)


def make_pack():
    pairs = [make_sample(2, 40, 0), make_sample(4, 50, 1)]
    pack = collate_microbatch(tuple(p[0] for p in pairs), padding_length=4096, max_segment_length=4096)
    delivered = replace(pairs[0][1], samples=tuple(p[1] for p in pairs))
    return pack, delivered


def test_native4k_audit_checks_exact_samples_and_denominators():
    pack, delivered = make_pack()
    out = check_pack(pack, delivered, 4096)
    assert out['ce'] == 4 and out['mtp'] == 4
    assert out['image_patches'] == 12 and out['padding_tokens'] == 4096 - pack.lengths.physical
    assert out['sample_mtp_counts']==[2,2]


def test_audit_rejects_fake_visual_geometry_and_supervision_counts():
    pack,delivered=make_pack()
    first=delivered.samples[0]
    for key,value,reason in [('grid',[],'image grid'),('vision_tokens',0,'token count'),
                             ('supervised_tokens',0,'supervision')]:
        changed=replace(first,trace={**first.trace,key:value})
        with pytest.raises(ValueError,match=reason):
            check_pack(pack,replace(delivered,samples=(changed,*delivered.samples[1:])),4096)
    with pytest.raises(ValueError,match='patch width'):
        check_pack(replace(pack,pixel_values=pack.pixel_values[:,:2]),delivered,4096)


@pytest.mark.parametrize('field', ['input_ids', 'labels', 'loss_mask', 'pixel_values', 'image_grid_thw'])
def test_native4k_audit_rejects_changed_sample(field):
    pack, delivered = make_pack()
    tensor = getattr(pack, field).clone()
    tensor.reshape(-1)[0] += 1
    with pytest.raises(ValueError):
        check_pack(replace(pack, **{field: tensor}), delivered, 4096)


def test_native4k_audit_rejects_supervision_in_padding():
    pack, delivered = make_pack()
    mask = pack.loss_mask.clone()
    mask[0, -1] = 1
    with pytest.raises(ValueError, match='padding'):
        check_pack(replace(pack, loss_mask=mask), delivered, 4096)


def test_audit_comparison_requires_all_ranks_and_equal_sample_prefixes(tmp_path):
    import json
    from tools.flash_native4k.compare_audits import compare

    pack, delivered = make_pack()
    record = check_pack(pack, delivered, 4096)
    base, candidate = tmp_path / 'base', tmp_path / 'candidate'
    base.mkdir()
    candidate.mkdir()
    for rank in range(16):
        for root, length in ((base, 2048), (candidate, 4096)):
            rows = [{'event': 'start', 'rank': rank, 'world_size': 16, 'ga': 1,
                     'steps': 1, 'sequence_length': length},
                    {'event': 'update', 'step': 1, 'packs': [record]},
                    {'event': 'complete', 'rank': rank, 'steps': 1}]
            (root / f'rank{rank:02d}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    result = compare(base, candidate)
    assert result['ok'] and len(result['ranks']) == 16
    path = candidate / 'rank03.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[1]['packs'][0]['samples'][0]['mask_hash'] = 'different'
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    assert not compare(base, candidate)['ok']
    path.unlink()
    with pytest.raises(FileNotFoundError):
        compare(base, candidate)


def test_targeted_real_probe_preserves_failure_context(tmp_path, monkeypatch):
    import json
    import sys
    from tools.flash_native4k import targeted_real_probe

    output = tmp_path / 'probe.jsonl'
    monkeypatch.setattr(sys, 'argv', ['targeted_real_probe.py', '--matches', str(tmp_path / 'missing.json'),
                                    '--trace', str(tmp_path / 'missing-trace.jsonl'), '--output', str(output)])
    with pytest.raises(FileNotFoundError):
        targeted_real_probe.main()
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert rows[0]['event'] == 'start'
    assert rows[1]['event'] == 'failure' and rows[1]['context']['stage'] == 'setup'
    assert rows[1]['error_type'] == 'FileNotFoundError' and 'Traceback' in rows[1]['traceback']
