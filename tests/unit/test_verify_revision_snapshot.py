import subprocess

import pytest

from tools.verify_revision_snapshot import verify


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()


def test_snapshot_rejects_modified_missing_extra_and_mode(tmp_path):
    repo, snap = tmp_path/'repo', tmp_path/'snapshot'
    repo.mkdir(); snap.mkdir()
    git(repo, 'init', '-q'); git(repo, 'config', 'user.name', 'Test'); git(repo, 'config', 'user.email', 'test@example.invalid')
    (repo/'a').write_text('original')
    (repo/'nested').mkdir(); (repo/'nested'/'b').write_text('other')
    git(repo, 'add', '.'); git(repo, 'commit', '-qm', 'snapshot')
    revision = git(repo, 'rev-parse', 'HEAD')[:12]
    archive = subprocess.check_output(['git', '-C', str(repo), 'archive', '--format=tar', revision])
    subprocess.run(['tar', '-xf', '-', '-C', str(snap)], input=archive, check=True)
    assert verify(snap, repo, revision)['files'] == 2
    (snap/'a').write_text('changed')
    with pytest.raises(ValueError, match='content mismatch'): verify(snap, repo, revision)
    (snap/'a').write_text('original'); (snap/'extra').write_text('extra')
    with pytest.raises(ValueError, match='inventory mismatch'): verify(snap, repo, revision)
    (snap/'extra').unlink(); (snap/'a').unlink()
    with pytest.raises(ValueError, match='missing regular file'): verify(snap, repo, revision)
