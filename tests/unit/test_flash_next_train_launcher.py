"""No-GPU failure paths must stop before spawning a distributed job."""
import hashlib
from pathlib import Path
import subprocess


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
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    (tmp_path / 'source.sha256').write_text(f'{digest}  artifact\n')
    return checkpoint, proof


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
