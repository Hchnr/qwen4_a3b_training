import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from tools.flash_native4k import native4k_admission as gate

EXTRA_TOOLS = ('ga2_admission.py','ga2_preflight_gate.py','ga2_audit_node.sh',
               'allocator_boundary.py','allocator_patch_pinned.py','flash_next_perf_probe.py',
               'flash_next_headce_preflight.py','flash_next_teardown_guard.py',
               'flash_next_teardown_supervisor.py','flash_next_overlap_gpu_observer.py',
               'flash_next_terminal_evidence.py','flash_next_subreap_diagnostic.py',
               'flash_next_diagnostic_subreaper.py','flash_next_preflight_admission.py',
               'flash_next_ga2_window.py','flash_next_ga2_acceptance.py')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_manifest(root, paths, dest):
    dest.write_text(''.join(f'{sha(root / path)}  {path}\n' for path in sorted(paths)))
    return sha(dest)


def sample(index):
    return {'global_id': index, 'source': (27, 30, 52)[index % 3], 'index': index, 'epoch': 0,
            'key': f'{index:064x}', 'sequence_length': 1, 'skips': [], 'input_ids_hash': 'a' * 64,
            'labels_hash': 'b' * 64, 'mask_hash': 'c' * 64, 'pixels_hash': 'd' * 64}


def bundle(tmp_path):
    audit, target = tmp_path / 'audit', tmp_path / 'target'
    source = audit / 'source'
    names = ('configs/run/test.toml', 'src/qwen_sft/train.py', 'tools/flash_native4k/audit_data.py')
    for root in (source, target):
        for name in names:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f'content of {name}\n')
    source_sha = write_manifest(source, names, source / 'source.sha256')
    node_shas = {}
    for phase, (seq, ga) in gate.GEOMETRY.items():
        node_shas[phase] = []
        for node in (0, 1):
            root = audit / phase / f'node{node}'
            (root / 'results').mkdir(parents=True)
            (root / 'exit').write_text('0\n')
            files = ['./exit']
            for rank in range(node * 8, node * 8 + 8):
                start = {'event': 'start', 'rank': rank, 'world_size': 16, 'ga': ga,
                         'settings_fingerprint': gate.FINGERPRINTS[phase], 'steps': 4, 'sequence_length': seq}
                rows = [start]
                for step in range(4):
                    indexes = list(range(step * 4, step * 4 + 4))
                    chunks = [[sample(i)] for i in indexes] if ga == 4 else [[sample(i) for i in indexes]]
                    packs = [{'samples': chunk, 'segment_lengths': [1] * len(chunk) + [seq - len(chunk)],
                              'valid_tokens': len(chunk), 'padding_tokens': seq - len(chunk),
                              'ce': len(chunk), 'mtp': len(chunk), 'qsa': [len(chunk)] * 13}
                             for chunk in chunks]
                    rows.append({'event': 'update', 'step': step + 1, 'packs': packs, 'global_counts': [64] * 15})
                rows.append({'event': 'complete', 'rank': rank, 'steps': 4})
                name = f'./results/rank{rank:02d}.jsonl'
                (root / name).write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows))
                files.append(name)
            node_shas[phase].append(write_manifest(root, files, audit / f'{phase}-node{node}-manifest.sha256'))
    return audit, target, source_sha, node_shas


def test_admission_binds_source_ranks_denominators_and_sample_prefix(tmp_path):
    audit, target, source_sha, node_shas = bundle(tmp_path)
    result = gate.check(audit, target, source_sha, node_shas)
    assert result['status'] == 'PASS' and result['min_common_samples_per_rank'] == 16
    assert result['gradient_equivalence'] == 'NOT_TESTED' and not result['training_authorization']
    (target / 'src/qwen_sft/train.py').write_text('different source\n')
    with pytest.raises(ValueError, match='source differs'):
        gate.check(audit, target, source_sha, node_shas)


def test_admission_rejects_tampering_then_rejects_rehashed_data_mismatch(tmp_path):
    audit, target, source_sha, node_shas = bundle(tmp_path)
    root = audit / 'candidate/node0'
    path = root / 'results/rank00.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[1]['packs'][0]['samples'][0]['mask_hash'] = 'e' * 64
    path.write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows))
    with pytest.raises(ValueError, match='manifest content differs'):
        gate.check(audit, target, source_sha, node_shas)
    files = ['./exit'] + [f'./results/rank{rank:02d}.jsonl' for rank in range(8)]
    node_shas['candidate'][0] = write_manifest(root, files, audit / 'candidate-node0-manifest.sha256')
    with pytest.raises(ValueError, match='sample prefix mismatch'):
        gate.check(audit, target, source_sha, node_shas)


def test_admission_rejects_denominator_error_and_incomplete_audit(tmp_path):
    audit, target, source_sha, node_shas = bundle(tmp_path)
    root = audit / 'candidate/node0'
    path = root / 'results/rank00.jsonl'
    original = path.read_text()
    rows = [json.loads(line) for line in original.splitlines()]
    rows[1]['global_counts'][0] += 1
    path.write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows))
    files = ['./exit'] + [f'./results/rank{rank:02d}.jsonl' for rank in range(8)]
    node_shas['candidate'][0] = write_manifest(root, files, audit / 'candidate-node0-manifest.sha256')
    with pytest.raises(ValueError, match='global denominator mismatch'):
        gate.check(audit, target, source_sha, node_shas)
    path.write_text(original.rsplit('\n', 2)[0] + '\n')
    node_shas['candidate'][0] = write_manifest(root, files, audit / 'candidate-node0-manifest.sha256')
    with pytest.raises(ValueError, match='incomplete or failed'):
        gate.check(audit, target, source_sha, node_shas)


@pytest.mark.parametrize('name,whitelisted', [
    ('flash_next_16gpu_2k_frozen_engram_bucketed_diagnostic.toml', False),
    ('flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml', False),
    ('flash_next_16gpu_native4k_ga1_diagnostic.toml', False),
    ('flash_next_16gpu_native4k_ga1_shortcut_diagnostic.toml', False),
    ('flash_next_16gpu_native4k_ga2_diagnostic.toml', True),
])
def test_launcher_whitelist_exits_before_resource_access(tmp_path, name, whitelisted):
    launcher = Path(__file__).resolve().parents[2] / 'tools/flash_native4k/train_node.sh'
    perf=tmp_path/'perf';(perf/'teardown').mkdir(parents=True);(perf/'allocator').mkdir()
    env={**os.environ,'FLASH_ALLOCATOR_BOUNDARY_MODE':'reclaim','FLASH_ALLOCATOR_OUTPUT':str(perf/'allocator'),
         'FLASH_PERF_OUTPUT':str(perf),'FLASH_PERF_TEARDOWN':'1','FLASH_PERF_FIRST':'9','FLASH_PERF_LAST':'11',
         'FLASH_PERF_NVTX':'0','QWEN_FLASH_HEAD_RECOMPUTE':'1','QWEN_FLASH_CE_CHUNK_TOKENS':'64',
         'QWEN_FLASH_MFU_INTERVAL':'1'}
    for key in ('PYTORCH_CUDA_ALLOC_CONF','PYTORCH_ALLOC_CONF','QWEN_FLASH_MFU_WINDOW','QWEN_FLASH_MFU_SESSION',
                'QWEN_FLASH_QSA_DENSE_IMPLICIT','FLA_TILELANG'):env.pop(key,None)
    result = subprocess.run(['bash', str(launcher), str(tmp_path / 'absent'), '0', 'diagnostic', '39077',
                             'absent-checkpoint', 'absent-proof', f'configs/run/{name}', '0' * 64, '12'],
                            env=env,text=True, capture_output=True, timeout=5)
    assert result.returncode == 2
    if whitelisted:
        assert 'No such file or directory' in result.stderr
        assert 'only the explicit' not in result.stderr
    else:
        assert 'only the explicit' in result.stderr


def test_launcher_rejects_4k_without_fresh_audit_before_gpu_launch(tmp_path):
    root = tmp_path / 'run'
    (root / 'configs/run').mkdir(parents=True)
    config = root / 'configs/run/flash_next_16gpu_native4k_ga2_diagnostic.toml'
    config.write_text('valid placeholder for launcher check\n')
    (root / 'diagnostic-admission-node0.ok').write_text('test\n')
    (root / 'diagnostic-admission-node1.ok').write_text('test\n')
    (root / 'source.sha256').write_text(f'{sha(config)}  configs/run/{config.name}\n')
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    proof = tmp_path / 'proof.json'
    proof.write_text('{}')
    launcher = Path(__file__).resolve().parents[2] / 'tools/flash_native4k/train_node.sh'
    perf=tmp_path/'perf-output';(perf/'teardown').mkdir(parents=True);(perf/'allocator').mkdir()
    for path in (perf,perf/'teardown',perf/'allocator'):path.chmod(0o700)
    env={**os.environ,'FLASH_ALLOCATOR_BOUNDARY_MODE':'reclaim','FLASH_ALLOCATOR_OUTPUT':str(perf/'allocator'),
         'FLASH_PERF_OUTPUT':str(perf),'FLASH_PERF_TEARDOWN':'1','FLASH_PERF_FIRST':'9','FLASH_PERF_LAST':'11',
         'FLASH_PERF_NVTX':'0','QWEN_FLASH_HEAD_RECOMPUTE':'1','QWEN_FLASH_CE_CHUNK_TOKENS':'64',
         'QWEN_FLASH_MFU_INTERVAL':'1'}
    for key in ('PYTORCH_CUDA_ALLOC_CONF','PYTORCH_ALLOC_CONF','QWEN_FLASH_MFU_WINDOW','QWEN_FLASH_MFU_SESSION',
                'QWEN_FLASH_QSA_DENSE_IMPLICIT','FLA_TILELANG','QWEN_FLASH_B759_MANIFEST_SHA256',
                'QWEN_FLASH_B759_PROOF_SHA256'):env.pop(key,None)
    result = subprocess.run(['bash', str(launcher), str(root), '0', 'diagnostic', '39077',
                             str(checkpoint), str(proof), f'configs/run/{config.name}', '0' * 64, '12'],
                            env=env,text=True, capture_output=True, timeout=5)
    assert result.returncode == 2
    assert 'requires the bound source manifest and proof SHA256' in result.stderr
    assert not (root / 'diagnostic-node0' / 'started-utc').exists()


def test_prepared_bundle_binds_audit_and_training_source_without_admission(tmp_path):
    from tools.flash_native4k.prepare_bundle import prepare

    repo, template = tmp_path / 'repo', tmp_path / 'template'
    contents = ('configs/run/test.toml', 'src/qwen_sft/train.py',
                'tools/flash_native4k/audit_data.py', 'tools/flash_native4k/train_node.sh',
                'tools/flash_native4k/start_node.sh', 'tools/flash_native4k/audit_node.sh',
                'tools/flash_native4k/native4k_admission.py',
                'tools/flash_native4k/proof_check.py') + tuple('tools/flash_native4k/'+n for n in EXTRA_TOOLS)
    for name in contents:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f'{name}\n')
    template.mkdir()
    for name in ('peer_watch.py', 'progress_watch.py', 'ga_admission.py', 'monitor/node_monitor.py'):
        path = template / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f'{name}\n')
    output = tmp_path / 'bundle'
    result = prepare(repo, template, output)
    gate.verify_source(output / 'audit', output / 'run', result['audit_source_manifest_sha256'])
    assert result['resource_admission'] == 'NOT_CREATED' and result['proof_preflight'] == 'NOT_RUN'
    assert (output / 'run/start-node.sh').is_file()
    assert (output / 'run/audit-node.sh').is_file()
    assert not (output / 'run/diagnostic-admission-node0.ok').exists()
    with pytest.raises(FileExistsError):
        prepare(repo, template, output)


def test_cpu_audit_wrapper_preserves_failure_and_does_not_fabricate_rank_results(tmp_path):
    import os
    import shutil
    from tools.flash_native4k.prepare_bundle import prepare

    repo, template = tmp_path / 'repo', tmp_path / 'template'
    actual = Path(__file__).resolve().parents[2] / 'tools/flash_native4k'
    files = {'configs/run/test.toml': 'config\n', 'src/qwen_sft/train.py': 'source\n',
             'tools/flash_native4k/audit_data.py': 'source\n',
             'tools/flash_native4k/train_node.sh': 'unused\n',
             'tools/flash_native4k/start_node.sh': 'unused\n',
             'tools/flash_native4k/proof_check.py': 'unused\n',
             'tools/flash_native4k/run_cpu_audit_node.sh': '#!/bin/bash\necho simulated_failure >&2\nexit 17\n'}
    files.update({'tools/flash_native4k/'+name:'placeholder\n' for name in EXTRA_TOOLS})
    for name, contents in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
    shutil.copyfile(actual / 'audit_node.sh', repo / 'tools/flash_native4k/audit_node.sh')
    shutil.copyfile(actual / 'native4k_admission.py', repo / 'tools/flash_native4k/native4k_admission.py')
    template.mkdir()
    for name in ('peer_watch.py', 'progress_watch.py', 'ga_admission.py', 'monitor/node_monitor.py'):
        path = template / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('placeholder\n')
    output = tmp_path / 'bundle'
    result = prepare(repo, template, output)
    env = {**os.environ, 'QWEN_FLASH_NATIVE4K_SOURCE_SHA256': result['audit_source_manifest_sha256']}
    run = subprocess.run(['bash', str(output / 'run/audit-node.sh'), str(output), 'reference', '0',
                          'unused-host', '39077'], env=env, text=True, capture_output=True, timeout=5)
    assert run.returncode == 17
    root = output / 'audit/reference/node0'
    assert (root / 'exit').read_text().strip() == '17'
    assert 'simulated_failure' in (root / 'audit.log').read_text()
    manifest_path = output / 'audit/reference-node0-manifest.sha256'
    entries = gate.manifest(manifest_path, sha(manifest_path))
    gate.verify_files(root, entries)
    assert not (root / 'results/rank00.jsonl').exists()
