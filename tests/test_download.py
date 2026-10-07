"""The downloader fails loudly on bad, missing or mixed files and selects a release only when complete."""
import hashlib
import json
import shutil

import pytest

import download_weights as dw


def make_release(tmp_path, files):
    """A fake remote (a folder) and a manifest for release 'fake-001'."""
    remote = tmp_path / 'remote'
    entries = []
    for name, payload in files.items():
        (remote / name).parent.mkdir(parents=True, exist_ok=True)
        (remote / name).write_bytes(payload)
        entries.append(dict(path=name, bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest()))
    manifest = dict(release='fake-001', repository=dict(id='org/repo', revision='0' * 40), files=entries,
                    upstream=[dict(name='base@00000000', repo='org/base', revision='1' * 40,
                                   files=[dict(path='config.json', bytes=2, sha256=hashlib.sha256(b'{}').hexdigest())])])
    (remote / 'config.json').write_bytes(b'{}')
    (tmp_path / 'artifacts' / 'manifests').mkdir(parents=True)
    (tmp_path / 'artifacts' / 'manifests' / 'fake-001.json').write_text(json.dumps(manifest))
    return remote


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(dw, 'ROOT', tmp_path)
    monkeypatch.setattr(dw, 'WEIGHTS', tmp_path / 'weights')  # deliberately not created: a fresh checkout
    remote = make_release(tmp_path, {'role/f0/model.safetensors': b'weights-0', 'role/f1/model.safetensors': b'weights-1'})
    served = []

    def fetch(repo, revision, name, dest):
        served.append(name)
        target = dest / name if hasattr(dest, '__truediv__') else __import__('pathlib').Path(dest) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(remote / name, target)
        return target
    return tmp_path, remote, fetch, served


def test_complete_download_selects_release(env):
    tmp, remote, fetch, served = env
    assert dw.resolve('fake-001', fetch=fetch, log=lambda *_: None) == 3
    assert (tmp / 'weights' / 'releases' / 'CURRENT').read_text().strip() == 'fake-001'
    served.clear()
    dw.resolve('fake-001', fetch=fetch, log=lambda *_: None)
    assert served == []  # verified files are never downloaded again


def test_bad_remote_hash_fails_and_keeps_previous_release(env):
    tmp, remote, fetch, _ = env
    (tmp / 'weights' / 'releases').mkdir(parents=True)
    (tmp / 'weights' / 'releases' / 'CURRENT').write_text('older-release\n')
    (remote / 'role/f1/model.safetensors').write_bytes(b'tampered')
    with pytest.raises(SystemExit, match='release not selected'):
        dw.resolve('fake-001', fetch=fetch, log=lambda *_: None)
    assert (tmp / 'weights' / 'releases' / 'CURRENT').read_text().strip() == 'older-release'


def test_verify_only_reports_missing_files(env):
    with pytest.raises(SystemExit, match='missing'):
        dw.resolve('fake-001', verify_only=True, log=lambda *_: None)


def test_mixed_release_folder_is_rejected(env):
    tmp, _, fetch, _ = env
    stray = tmp / 'weights' / 'releases' / 'fake-001' / 'role' / 'f9' / 'other.safetensors'
    stray.parent.mkdir(parents=True)
    stray.write_bytes(b'x')
    with pytest.raises(SystemExit, match='not in the manifest'):
        dw.resolve('fake-001', fetch=fetch, log=lambda *_: None)


def test_symlinks_are_not_accepted(env, tmp_path):
    tmp, remote, fetch, _ = env
    dw.resolve('fake-001', fetch=fetch, log=lambda *_: None)
    target = tmp / 'weights' / 'releases' / 'fake-001' / 'role' / 'f0' / 'model.safetensors'
    target.unlink()
    target.symlink_to(remote / 'role/f0/model.safetensors')
    with pytest.raises(SystemExit, match='symlink'):
        dw.resolve('fake-001', verify_only=True, log=lambda *_: None)


def test_unknown_release_fails(env):
    with pytest.raises(SystemExit, match='no manifest'):
        dw.resolve('missing-release', log=lambda *_: None)


def test_stray_file_in_a_base_folder_is_rejected(env):
    tmp, _, fetch, _ = env
    dw.resolve('fake-001', fetch=fetch, log=lambda *_: None)
    stray = tmp / 'weights' / 'upstream' / 'base@00000000' / 'model.safetensors'   # a loader could pick it up
    stray.write_bytes(b'x')
    with pytest.raises(SystemExit, match='not in the manifest'):
        dw.resolve('fake-001', verify_only=True, log=lambda *_: None)


def test_symlinked_base_folder_is_rejected(env, tmp_path):
    tmp, _, fetch, _ = env
    dw.resolve('fake-001', fetch=fetch, log=lambda *_: None)
    base = tmp / 'weights' / 'upstream' / 'base@00000000'
    elsewhere = tmp_path / 'elsewhere'
    shutil.move(str(base), str(elsewhere))
    base.symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(SystemExit, match='symlink'):
        dw.resolve('fake-001', verify_only=True, log=lambda *_: None)
