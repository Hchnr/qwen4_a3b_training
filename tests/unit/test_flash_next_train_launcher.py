"""No-GPU failure paths must stop before spawning a distributed job."""
import hashlib
import os
from pathlib import Path
import subprocess

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / 'tools/flash_next_train_node.sh'


def invoke(run, checkpoint, proof, node='0', stage='fresh'):
    return subprocess.run(['bash', str(SCRIPT), str(run), node, stage, '29600', str(checkpoint), str(proof)],
                          text=True, capture_output=True, timeout=10)


def fixture_files(tmp_path):
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    proof = tmp_path / 'proof'
    proof.write_text('proof')
    artifact = tmp_path / 'artifact'
    artifact.write_bytes(b'snapshot')
    config = tmp_path / 'configs/run/flash_next_16gpu_2k_frozen_engram.toml'
    config.parent.mkdir(parents=True)
    config.write_bytes(b'config')
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    config_digest = hashlib.sha256(config.read_bytes()).hexdigest()
    (tmp_path / 'source.sha256').write_text(
        f'{digest}  artifact\n{config_digest}  {config.relative_to(tmp_path)}\n')
    return checkpoint, proof


@pytest.mark.parametrize('stage', ['fresh', 'diagnostic'])
@pytest.mark.parametrize('name', [
    'flash_next_16gpu_stage4_2k_ga3_diagnostic.toml.draft',
    'flash_next_16gpu_stage4_3k_ga2_diagnostic.toml.draft',
])
def test_stage4_drafts_cannot_launch_as_fresh_or_diagnostic(tmp_path, stage, name):
    checkpoint, proof = fixture_files(tmp_path)
    args = ['bash', str(SCRIPT), str(tmp_path), '0', stage, '29600',
            str(checkpoint), str(proof), f'configs/run/{name}', 'a' * 64]
    if stage == 'diagnostic':
        args.append('60')
    result = subprocess.run(args, text=True, capture_output=True, timeout=10)
    assert result.returncode == 2 and 'invalid snapshot config path' in result.stderr
    assert not (tmp_path / f'{stage}-node0').exists()


def test_no_launch_without_both_stage_admissions(tmp_path):
    checkpoint, proof = fixture_files(tmp_path)
    (tmp_path / 'fresh-admission-node0.ok').touch()
    result = invoke(tmp_path, checkpoint, proof)
    assert result.returncode == 2 and 'both nodes' in result.stderr
    assert not (tmp_path / 'fresh-node0').exists()


def test_existing_fresh_output_is_never_overwritten(tmp_path):
    checkpoint, proof = fixture_files(tmp_path)
    for rank in (0, 1):
        (tmp_path / f'fresh-admission-node{rank}.ok').touch()
    (tmp_path / 'training').mkdir()
    result = invoke(tmp_path, checkpoint, proof)
    assert result.returncode == 2 and 'already exists' in result.stderr
    assert (tmp_path / 'fresh-node0/exit').read_text().strip() == '2'
    assert not (tmp_path / 'fresh-node0/train.log').exists()


def test_resume_requires_successful_fresh_launchers(tmp_path):
    checkpoint, proof = fixture_files(tmp_path)
    for rank in (0, 1):
        (tmp_path / f'resume-admission-node{rank}.ok').touch()
    (tmp_path / 'training').mkdir()
    result = invoke(tmp_path, checkpoint, proof, stage='resume')
    assert result.returncode == 2 and 'requires successful fresh' in result.stderr
    assert not (tmp_path / 'resume-node0/train.log').exists()


def test_snapshot_tamper_stops_before_launch(tmp_path):
    checkpoint, proof = fixture_files(tmp_path)
    for rank in (0, 1):
        (tmp_path / f'fresh-admission-node{rank}.ok').touch()
    (tmp_path / 'artifact').write_bytes(b'tampered')
    result = invoke(tmp_path, checkpoint, proof)
    assert result.returncode == 2
    assert not (tmp_path / 'fresh-node0/train.log').exists()


def test_launcher_requires_random_peer_token_before_start(tmp_path):
    checkpoint, proof = fixture_files(tmp_path)
    for rank in (0, 1):
        (tmp_path / f'fresh-admission-node{rank}.ok').touch()
    result = invoke(tmp_path, checkpoint, proof)
    assert result.returncode == 2 and 'peer token is required' in result.stderr
    assert not (tmp_path / 'fresh-node0/train.log').exists()


@pytest.mark.parametrize('config,steps', [
    ('configs/run/flash_next_16gpu_2k_frozen_engram.toml', '60'),
    ('configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_diagnostic.toml', '0'),
    ('configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_diagnostic.toml', '129'),
    ('configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_diagnostic.toml', 'bad'),
])
def test_diagnostic_launcher_requires_explicit_config_and_bounded_steps(tmp_path, config, steps):
    checkpoint, proof = fixture_files(tmp_path)
    result = subprocess.run(['bash', str(SCRIPT), str(tmp_path), '0', 'diagnostic', '29600',
                             str(checkpoint), str(proof), config, 'a' * 64, steps],
                            text=True, capture_output=True, timeout=10)
    assert result.returncode == 2 and 'diagnostic requires' in result.stderr
    assert not (tmp_path / 'diagnostic-node0').exists()


@pytest.mark.parametrize('config', ['../outside.toml', 'configs/run/../outside.toml', '/etc/passwd'])
def test_launcher_rejects_unsafe_selected_config(tmp_path, config):
    checkpoint, proof = fixture_files(tmp_path)
    result = subprocess.run(['bash', str(SCRIPT), str(tmp_path), '0', 'fresh', '29600',
                             str(checkpoint), str(proof), config], text=True, capture_output=True, timeout=10)
    assert result.returncode == 2
    assert not (tmp_path / 'fresh-node0').exists()


@pytest.mark.parametrize('ga', [1, 2, 4, 8, 16])
def test_ga_configs_require_diagnostic_and_both_admissions(tmp_path, ga):
    checkpoint, proof = fixture_files(tmp_path)
    suffix = '' if ga == 1 else f'_ga{ga}'
    config = f'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed{suffix}_diagnostic.toml'
    base = ['bash', str(SCRIPT), str(tmp_path), '0']
    tail = ['29600', str(checkpoint), str(proof), config, 'a' * 64]
    diagnostic = subprocess.run(base + ['diagnostic'] + tail + ['60'], text=True,
                                capture_output=True, timeout=10)
    assert diagnostic.returncode == 2 and 'both nodes' in diagnostic.stderr
    fresh = subprocess.run(base + ['fresh'] + tail, text=True, capture_output=True, timeout=10)
    assert fresh.returncode == 2 and 'require the no-save' in fresh.stderr
    assert not (tmp_path / 'diagnostic-node0').exists()
    assert not (tmp_path / 'fresh-node0').exists()


@pytest.mark.parametrize('suffix', ['ga3', 'ga32', 'ga02', 'ga2_extra'])
def test_unlisted_ga_diagnostic_config_is_rejected(tmp_path, suffix):
    checkpoint, proof = fixture_files(tmp_path)
    config = f'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_{suffix}_diagnostic.toml'
    result = subprocess.run(['bash', str(SCRIPT), str(tmp_path), '0', 'diagnostic', '29600',
                             str(checkpoint), str(proof), config, 'a' * 64, '60'],
                            text=True, capture_output=True, timeout=10)
    assert result.returncode == 2 and 'diagnostic requires' in result.stderr
    assert not (tmp_path / 'diagnostic-node0').exists()


@pytest.mark.parametrize('ga', [2, 4, 8, 16])
def test_ga_launch_fails_closed_without_bound_data_evidence(tmp_path, ga):
    checkpoint, proof = fixture_files(tmp_path)
    for rank in (0, 1):
        (tmp_path / f'diagnostic-admission-node{rank}.ok').touch()
    config = tmp_path / f'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga{ga}_diagnostic.toml'
    config.write_text('config')
    with (tmp_path / 'source.sha256').open('a') as manifest:
        manifest.write(f'{hashlib.sha256(config.read_bytes()).hexdigest()}  {config.relative_to(tmp_path)}\n')
    result = subprocess.run(['bash', str(SCRIPT), str(tmp_path), '0', 'diagnostic', '29600',
                             str(checkpoint), str(proof), str(config.relative_to(tmp_path)), 'a' * 64, '60'],
                            text=True, capture_output=True, timeout=10)
    assert result.returncode == 2 and 'pinned source and node evidence' in result.stderr
    assert not (tmp_path / 'diagnostic-node0/train.log').exists()


@pytest.mark.parametrize('gate_exit', [0, 1])
def test_ga_launcher_invokes_manifest_bound_gate(tmp_path, gate_exit):
    checkpoint, proof = fixture_files(tmp_path)
    for rank in (0, 1):
        (tmp_path / f'diagnostic-admission-node{rank}.ok').touch()
    config = tmp_path / 'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga2_diagnostic.toml'
    config.write_text('config')
    gate = tmp_path / 'ga_admission.py'
    gate.write_text(f'import sys\nprint("gate ran")\nsys.exit({gate_exit})\n')
    with (tmp_path / 'source.sha256').open('a') as manifest:
        for path in (config, gate):
            manifest.write(f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(tmp_path)}\n')
    env = dict(os.environ, QWEN_FLASH_GA_AUDIT_ROOT=str(tmp_path),
               QWEN_FLASH_GA_SOURCE_SHA256='a' * 64, QWEN_FLASH_GA_NODE0_SHA256='b' * 64,
               QWEN_FLASH_GA_NODE1_SHA256='c' * 64)
    result = subprocess.run(['bash', str(SCRIPT), str(tmp_path), '0', 'diagnostic', '29600',
                             str(checkpoint), str(proof), str(config.relative_to(tmp_path)), 'bad-token', '60'],
                            text=True, capture_output=True, timeout=10, env=env)
    assert result.returncode == 2
    assert (tmp_path / 'diagnostic-node0/ga-data-admission.json').read_text() == 'gate ran\n'
    assert ('GA data evidence gate failed' if gate_exit else 'peer token is required') in result.stderr
    assert not (tmp_path / 'diagnostic-node0/train.log').exists()
