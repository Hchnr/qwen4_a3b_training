"""Data gate checks; these synthetic records do not test the model or GPU."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[2] / 'tools/flash_native4k'
sys.path.insert(0, str(TOOLS))
spec = importlib.util.spec_from_file_location('shortcut_data_gate_test', TOOLS / 'shortcut_data_gate.py')
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def build(root, fingerprint, *, alter=None):
    root.mkdir()
    shas = []
    for node in range(2):
        nd = root / f'node{node}'
        (nd / 'results').mkdir(parents=True)
        (nd / 'exit').write_text('0\n')
        for rank in range(node * 8, node * 8 + 8):
            start = {'event': 'start', 'rank': rank, 'world_size': 16, 'ga': 1,
                     'sequence_length': 4096, 'settings_fingerprint': fingerprint, 'steps': 60}
            sample = {'sequence_length': 1800, 'skips': [], 'source': rank, 'key': str(rank),
                      **{key: 'a' * 64 for key in ('input_ids_hash', 'labels_hash', 'mask_hash', 'pixels_hash')}}
            pack = {'samples': [sample, dict(sample, key='second')], 'segment_lengths': [1800, 1800, 496],
                    'valid_tokens': 3600, 'padding_tokens': 496, 'ce': 1, 'mtp': 1, 'qsa': [1] * 13}
            rows = [start] + [{'event': 'update', 'step': i, 'packs': [pack], 'global_counts': [16] * 15}
                              for i in range(1, 61)] + [{'event': 'complete', 'rank': rank, 'steps': 60}]
            if alter is not None:
                alter(rank, rows)
            (nd / 'results' / f'rank{rank:02d}.jsonl').write_text(
                ''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows))
        manifest = root / f'node{node}-manifest.sha256'
        entries = []
        for file in sorted(nd.rglob('*')):
            if file.is_file():
                entries.append(f'{hashlib.sha256(file.read_bytes()).hexdigest()}  ./{file.relative_to(nd)}\n')
        manifest.write_text(''.join(entries))
        shas.append(hashlib.sha256(manifest.read_bytes()).hexdigest())
    return shas


def matching_world_and_bad_identity(tmp_path):
    a, b = tmp_path / 'base', tmp_path / 'shortcut'
    ash = build(a, gate.BASE_FINGERPRINT)
    bsh = build(b, gate.SHORTCUT_FINGERPRINT)
    assert gate.check(a, b, ash, bsh)['packs'] == 960
    with unittest.TestCase().assertRaisesRegex(ValueError, 'manifest SHA'):
        gate.check(a, b, ['0' * 64, ash[1]], bsh)
    with (b / 'node0/results/rank00.jsonl').open('a') as f:
        f.write('{}\n')
    with unittest.TestCase().assertRaisesRegex(ValueError, 'manifest content'):
        gate.check(a, b, ash, bsh)


def rejects_data_and_denominator_drift(tmp_path):
    def change(rank, rows):
        if rank == 1:
            rows[7]['packs'][0]['samples'][0]['pixels_hash'] = 'b' * 64
    a, b = tmp_path / 'base', tmp_path / 'shortcut'
    ash = build(a, gate.BASE_FINGERPRINT)
    bsh = build(b, gate.SHORTCUT_FINGERPRINT, alter=change)
    with unittest.TestCase().assertRaisesRegex(ValueError, 'data, geometry or loss denominators differ'):
        gate.check(a, b, ash, bsh)


def long_physical_segment_aborts_even_when_both_audits_match(tmp_path):
    def change(rank, rows):
        if rank != 1:
            return
        for row in rows[1:-1]:
            pack = row['packs'][0]
            pack['samples'][0]['sequence_length'] = 2052
            pack['samples'][1]['sequence_length'] = 1548
            pack['segment_lengths'] = [2052, 1548, 496]
    a, b = tmp_path / 'base', tmp_path / 'shortcut'
    ash = build(a, gate.BASE_FINGERPRINT, alter=change)
    bsh = build(b, gate.SHORTCUT_FINGERPRINT, alter=change)
    with unittest.TestCase().assertRaisesRegex(ValueError, 'not all 16 ranks'):
        gate.check(a, b, ash, bsh)


class GateTest(unittest.TestCase):
    def test_matching_world_and_bad_identity(self):
        with tempfile.TemporaryDirectory() as d:
            matching_world_and_bad_identity(Path(d))

    def test_rejects_data_and_denominator_drift(self):
        with tempfile.TemporaryDirectory() as d:
            rejects_data_and_denominator_drift(Path(d))

    def test_long_physical_segment_aborts_even_when_both_audits_match(self):
        with tempfile.TemporaryDirectory() as d:
            long_physical_segment_aborts_even_when_both_audits_match(Path(d))


if __name__ == '__main__':
    unittest.main()
