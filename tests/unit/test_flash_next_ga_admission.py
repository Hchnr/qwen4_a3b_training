import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    'flash_next_ga_admission', Path(__file__).resolve().parents[2] / 'tools/flash_next_ga_admission.py')
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value)


def make_manifest(root, name, files):
    lines = [f'{gate.digest(path)}  {path.relative_to(root)}\n' for path in sorted(files)]
    (root / name).write_text(''.join(lines))
    return gate.digest(root / name)


@pytest.fixture
def evidence(tmp_path):
    audit, target = tmp_path / 'audit', tmp_path / 'target'
    relatives = ['configs/run/test.toml', 'src/qwen_sft/data/loader.py', 'src/qwen_sft/sft/x.py',
                 'src/qwen_sft/config.py', 'src/qwen_sft/assets.py',
                 'src/qwen_sft/megatron/flash_next/update_batch.py']
    for rel in relatives:
        write(audit / rel, 'fixed')
        write(target / rel, 'fixed')
    write(audit / 'probe.py', 'probe')
    source_sha = make_manifest(audit, 'source.sha256', [audit / r for r in relatives] + [audit / 'probe.py'])
    node_shas = []
    for node in range(2):
        sub = audit / f'node{node}'
        write(sub / 'exit', '0\n')
        for rank in range(node * 8, node * 8 + 8):
            done = {'rank': rank, 'world_size': 16, 'ga': [1, 2, 4, 8, 16],
                    'prefix_batches': 16, 'gradient_equivalence': 'NOT_TESTED'}
            write(sub / f'results/rank{rank:02d}-complete.json', json.dumps(done))
            prefix = [{'slot': i, 'counts': [1] * 15} for i in range(16)]
            for ga in (1, 2, 4, 8, 16):
                steps = [{'step': i + 1, 'ga': ga, 'prefix': prefix[i * ga:(i + 1) * ga],
                          'global_counts': [16 * ga] * 15} for i in range(16 // ga)]
                write(sub / f'results/rank{rank:02d}-ga{ga}.jsonl',
                      ''.join(json.dumps(s) + '\n' for s in steps))
        files = [p for p in sub.rglob('*') if p.is_file()]
        lines = [f'{gate.digest(p)}  ./{p.relative_to(sub)}\n' for p in sorted(files)]
        write(audit / f'node{node}-manifest.sha256', ''.join(lines))
        node_shas.append(gate.digest(audit / f'node{node}-manifest.sha256'))
    return audit, target, source_sha, node_shas


def test_gate_revalidates_inputs_and_never_authorizes_training(evidence):
    audit, target, source, nodes = evidence
    result = gate.check(audit, target, source, nodes, 4)
    assert result['status'] == 'PASS'
    assert result['training_authorization'] is False
    assert result['gradient_equivalence'] == 'NOT_TESTED'


def test_tamper_and_wrong_source_are_rejected(evidence):
    audit, target, source, nodes = evidence
    (target / 'configs/run/test.toml').write_text('changed')
    with pytest.raises(ValueError, match='snapshot differs'):
        gate.check(audit, target, source, nodes, 2)
    (target / 'configs/run/test.toml').write_text('fixed')
    (audit / 'node0/results/rank00-ga2.jsonl').write_text('{}\n')
    with pytest.raises(ValueError, match='differs from manifest'):
        gate.check(audit, target, source, nodes, 2)
    with pytest.raises(ValueError, match='manifest SHA'):
        gate.check(audit, target, '0' * 64, nodes, 2)


def test_recomputed_but_invalid_global_denominator_rejected(evidence):
    audit, target, source, nodes = evidence
    data = audit / 'node0/results/rank00-ga2.jsonl'
    lines = [json.loads(line) for line in data.read_text().splitlines()]
    lines[0]['global_counts'][0] += 1
    data.write_text(''.join(json.dumps(line) + '\n' for line in lines))
    sub = audit / 'node0'
    files = sorted(p for p in sub.rglob('*') if p.is_file())
    write(audit / 'node0-manifest.sha256', ''.join(
        f'{gate.digest(p)}  ./{p.relative_to(sub)}\n' for p in files))
    nodes[0] = gate.digest(audit / 'node0-manifest.sha256')
    with pytest.raises(ValueError, match='denominator differs'):
        gate.check(audit, target, source, nodes, 2)
