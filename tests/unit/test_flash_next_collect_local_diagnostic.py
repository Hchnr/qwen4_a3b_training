"""Offline contracts for finished node-local diagnostic collection."""
import json
from pathlib import Path

import pytest
from tools.flash_next_collect_local_diagnostic import collect, SSHSource, validate_training


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + '\n')


def _fixture(tmp_path, steps=2, ga=1):
    run = tmp_path / 'run'; run.mkdir()
    outputs = []
    for node in range(2):
        node_dir = run / f'diagnostic-node{node}'; node_dir.mkdir()
        (node_dir / 'exit').write_text('0\n')
        parent = tmp_path / f'local{node}'; train = parent / 'training'; train.mkdir(parents=True)
        control = tmp_path / f'control{node}'; control.mkdir(); (control / 'train.log').write_text('done\n')
        (node_dir / 'local-training-path').write_text(str(parent) + '\n')
        (node_dir / 'local-control-path').write_text(str(control) + '\n')
        (train / 'DIAGNOSTIC_NOT_RESUMABLE').write_text('diagnostic\n')
        for rank in range(node * 8, node * 8 + 8):
            digest = f'{rank:064x}'
            frozen = {'device': 'cpu', 'dtype': 'torch.bfloat16', 'shape': [20000096, 160],
                      'global_rows': [rank * 20000096, (rank + 1) * 20000096],
                      'start_sha256': digest, 'end_sha256': digest,
                      'optimizer_alias_found': False, 'host_optimizer_found': False,
                      'lookup_group': {'mode': 'dedicated', 'world_ranks': list(range(16))}}
            _write(train / f'parameters_dp_rank_{rank:05d}.json', {'frozen_engram': frozen,
                   'fresh_import_replay': {'proof_sha256': 'a' * 64, 'source_keys': 1658, 'mtp_keys': 31, 'ple_keys': 128}})
            _write(train / f'frozen_engram_dp_rank_{rank:05d}.json', frozen)
            trace, router = [], []
            for step in range(1, steps + 1):
                for mb in range(ga):
                    trace.append({'rank': rank, 'iteration': step, 'optimizer_step': step,
                                  'global_id': (step - 1) * ga + mb, 'loss': 1.0, 'grad_norm': 2.0,
                                  'qsa_loss_sums': [1.0] * 13, 'qsa_loss_queries': [3] * 13})
                layers = [{'layer': name, 'topk': 2, 'useful_tokens': 2 * ga, 'useful_assignments': 4 * ga,
                           'actual_assignments': 8 * ga, 'expected_assignments': 8 * ga,
                           'omitted_assignments': 0, 'expert_counts': [4 * ga, 4 * ga]}
                          for name in [*(f'trunk.{i}' for i in range(48)), 'mtp.0']]
                router.append({'rank': rank, 'iteration': step, 'microbatches': ga,
                               'first_global_slot': (step - 1) * ga, 'layers': layers})
                sample = {'step': step, 'master_device': 'cpu', 'master_dtype': 'torch.float32',
                          'moments_device': 'cpu', 'moments_dtype': 'torch.float32',
                          'sampled_values': 256, 'master_changed_values': 1}
                _write(train / 'cpu_optimizer_audit' / f'iter_{step:07d}' / f'rank_{rank:05d}_42.json',
                       {'rank': rank, 'iteration': step, 'optimizer_class': 'BucketedCPUShardAdamW',
                        'optimizer_instances': 1, 'samples': [sample]})
            for subdir, rows in [('trace', trace), ('router_metrics', router)]:
                path = train / subdir / f'dp_rank_{rank:05d}.jsonl'; path.parent.mkdir(exist_ok=True)
                path.write_text(''.join(json.dumps(x) + '\n' for x in rows))
        outputs.append(train)
    return run, outputs


def test_full_copy_hashes_and_rank_evidence(tmp_path):
    run, _ = _fixture(tmp_path, steps=2, ga=2)
    result = collect(run, tmp_path / 'archive', steps=2, ga=2, local=True)
    assert result['status'] == 'DIAGNOSTIC_COMPLETE' and not result['issues']
    assert result['sampled_master_changed_by_step'] == {1: 16, 2: 16}
    assert not (tmp_path / 'archive/INCOMPLETE').exists()
    assert (tmp_path / 'archive/node0-training-manifest.json').is_file()
    assert (tmp_path / 'archive/node1/control/train.log').read_text() == 'done\n'
    with pytest.raises(FileExistsError):
        collect(run, tmp_path / 'archive', steps=2, ga=2, local=True)


def test_collection_requires_both_launcher_exits_before_archive_creation(tmp_path):
    run, _ = _fixture(tmp_path)
    (run / 'diagnostic-node1/exit').unlink()
    with pytest.raises(RuntimeError, match='both launcher'):
        collect(run, tmp_path / 'archive', steps=2, ga=1, local=True)
    assert not (tmp_path / 'archive').exists()


def test_missing_duplicate_wrong_owner_and_checkpoint_remain_incomplete(tmp_path):
    run, outputs = _fixture(tmp_path)
    (outputs[1] / 'trace/dp_rank_00013.jsonl').unlink()
    (outputs[1] / 'trace/dp_rank_00000.jsonl').write_text('{}\n')
    (outputs[0] / 'checkpoints').mkdir()
    result = collect(run, tmp_path / 'archive', steps=2, ga=1, local=True)
    assert result['status'] == 'INCOMPLETE'
    assert any('rank13' in x for x in result['issues'])
    assert any('another node' in x for x in result['issues'])
    assert any('forbidden checkpoint' in x for x in result['issues'])
    assert (tmp_path / 'archive/INCOMPLETE').is_file()
    assert (tmp_path / 'archive/validation.json').is_file()


def test_source_changes_are_detected_and_other_node_and_control_are_preserved(tmp_path, monkeypatch):
    run, outputs = _fixture(tmp_path)
    original = SSHSource.transfer
    changed = False
    def modify_after_manifest(self, manifest, destination):
        nonlocal changed
        if not changed and self.root == str(outputs[0]):
            changed = True
            with (outputs[0] / 'trace/dp_rank_00000.jsonl').open('a') as stream:
                stream.write('{}\n')
        return original(self, manifest, destination)
    monkeypatch.setattr(SSHSource, 'transfer', modify_after_manifest)
    result = collect(run, tmp_path / 'archive', steps=2, ga=1, local=True)
    assert result['status'] == 'INCOMPLETE'
    assert any('node0 training' in item for item in result['issues'])
    assert (tmp_path / 'archive/node0/control/train.log').is_file()
    assert (tmp_path / 'archive/node1/training/trace/dp_rank_00008.jsonl').is_file()
    assert (tmp_path / 'archive/INCOMPLETE').exists()


def test_symlink_and_failed_exit_never_become_success(tmp_path):
    run, outputs = _fixture(tmp_path)
    (run / 'diagnostic-node0/exit').write_text('1\n')
    (outputs[0] / 'unexpected-link').symlink_to(outputs[0] / 'trace')
    result = collect(run, tmp_path / 'archive', steps=2, ga=1, local=True)
    assert result['status'] == 'INCOMPLETE'
    assert any('launcher exit' in issue for issue in result['issues'])
    assert any('node0 training' in issue for issue in result['issues'])
    assert (tmp_path / 'archive/node0/control/train.log').is_file()
