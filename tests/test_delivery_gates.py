"""CPU regression checks for final deliverables, reader identities and image integrity."""
import sys

import pytest

from common import data, paths, provenance
from common.io import read_json, sha256, write_csv, write_json
from ensemble import check
from ensemble.run import code_sha256, verify_sidecar


@pytest.mark.parametrize('final_state,strict,expected', [
    ('missing', False, 1), ('different', False, 1), ('same', False, 0),
    ('same', True, 1), ('reference', True, 0),
])
def test_final_deliverable_gate(tmp_path, monkeypatch, final_state, strict, expected):
    monkeypatch.setenv('ROAD_RUN_DIR', str(tmp_path))
    monkeypatch.delenv('STEP_LOG_DIR', raising=False)
    monkeypatch.setattr(data, 'test_ids', lambda: ['a'])
    monkeypatch.setattr(check, 'reader_agreement', lambda *a: {})
    # This fixture isolates the deliverable gate; real reader identities are checked in separate tests.
    monkeypatch.setattr(check, 'verify_current_readers', lambda *a: None)
    ref = tmp_path / 'reference'
    ref.mkdir()
    monkeypatch.setattr(paths, 'REFERENCE', ref)
    write_csv(ref / 'submission.csv', ('ID', 'Target'), [('a', 'reference')])
    sub = tmp_path / 'submission.csv'
    write_csv(sub, ('ID', 'Target'), [('a', 'reference' if final_state == 'reference' else 'new')])
    final = tmp_path / 'final.csv'
    monkeypatch.setattr(check, 'FINAL', final)
    if final_state != 'missing':
        final.write_bytes(b'wrong' if final_state == 'different' else sub.read_bytes())
    write_json(tmp_path / 'ensemble' / 'stamp.json', dict(
        release='unit', code_sha256=code_sha256(), rows='test', inputs={}, outputs={'submission.csv': sha256(sub)},
        config_sha256=sha256(paths.CONFIGS / 'ensemble.yaml')))
    monkeypatch.setattr(sys, 'argv', ['check', '--release', 'unit'] + (['--strict-reference'] if strict else []))
    assert check.main() == expected
    assert read_json(tmp_path / 'check.json')['passed'] == (expected == 0)


@pytest.mark.parametrize('role', ['lighton_strip', 'qwen35_strip', 'qwen3vl_strip', 'convnext_large', 'kraken_medium'])
def test_reader_rejects_stale_identity_and_images(tmp_path, monkeypatch, role):
    monkeypatch.setattr(paths, 'IMAGES', tmp_path / 'images')
    paths.IMAGES.mkdir()
    (paths.IMAGES / 'a.jpg').write_bytes(b'image 1')
    monkeypatch.setattr(data, 'test_ids', lambda: ['a'])
    file = tmp_path / 'f0.csv'
    write_csv(file, ('ID', 'text'), [('a', 'text')])
    release = 'bundle-001'
    meta = dict(role=role, fold=0, part='test', release=release, rows=1,
                weights=f'weights/releases/{release}/{role}/f0', csv_sha256=sha256(file),
                code_sha256=provenance.reader_code(role.split('_')[0]), recipe_sha256=provenance.recipe_hash(role),
                release_signature=provenance.release_signature(release, role), images_sha256=data.images_sha256(['a']),
                **provenance.expected_weights(release, role, 0))
    if role == 'kraken_medium':
        meta['language_model'] = provenance.language_model('test', 0)
    def verify():
        return verify_sidecar(file, role, 0, release=release, part='test', ids=['a'])
    write_json(file.with_suffix('.json'), meta)
    assert verify()['rows'] == 1
    for key in ('code_sha256', 'recipe_sha256', 'release_signature', 'part', 'rows',
                next(iter(provenance.expected_weights(release, role, 0)))):
        write_json(file.with_suffix('.json'), dict(meta, **{key: 'stale'}))
        with pytest.raises(ValueError, match='stale|mismatched'):
            verify()
    write_json(file.with_suffix('.json'), meta)
    (paths.IMAGES / 'a.jpg').write_bytes(b'image 2')  # same name and size
    with pytest.raises(ValueError, match='images_sha256'):
        verify()


def test_image_inventory_detects_same_name_corruption(tmp_path):
    from common.fetch_data import verified_images
    file = tmp_path / 'a.jpg'
    file.write_bytes(b'original')
    entries = {'a.jpg': sha256(file)}
    assert verified_images(tmp_path, entries)
    file.write_bytes(b'changed!')
    assert not verified_images(tmp_path, entries)


def test_completed_qwen_checkpoint_restores_progress_without_training(tmp_path):
    from types import SimpleNamespace
    from models.qwen3vl.train import restore_completed_checkpoint
    loaded = []
    trainer = SimpleNamespace(state=SimpleNamespace(global_step=0, epoch=None),
                              _load_from_checkpoint=lambda p: loaded.append(p))
    write_json(tmp_path / 'trainer_state.json', {'global_step': 1200, 'epoch': 3.0})
    restore_completed_checkpoint(trainer, tmp_path, 1200)
    assert trainer.state.global_step == 1200 and trainer.state.epoch == 3.0
    assert loaded == [str(tmp_path)]
    with pytest.raises(Exception, match='progress differs'):
        restore_completed_checkpoint(trainer, tmp_path, 1199)


def test_data_step_repairs_changed_image_from_verified_archive(tmp_path, monkeypatch):
    import zipfile
    from common import fetch_data
    folder = tmp_path / 'images'
    folder.mkdir()
    (folder / 'a.jpg').write_bytes(b'wrong')
    original = b'right'
    archive = tmp_path / 'images.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('images/a.jpg', original)
    import hashlib
    (tmp_path / 'images.sha256').write_text(hashlib.sha256(original).hexdigest() + '  a.jpg\n')
    spec = dict(archive='images.zip', manifest='images.sha256', bytes=archive.stat().st_size,
                sha256=sha256(archive), files=1, url='https://unused.invalid/images.zip')
    monkeypatch.setattr(paths, 'ROOT', tmp_path)
    monkeypatch.setattr(paths, 'IMAGES', folder)
    monkeypatch.setattr(paths, 'data_config', lambda: {'images': spec})
    monkeypatch.setattr(data, 'verify_csvs', lambda: None)
    monkeypatch.setattr(data, 'train_rows', lambda: [])
    monkeypatch.setattr(data, 'test_ids', lambda: ['a'])
    fetch_data.acquire()
    assert (folder / 'a.jpg').read_bytes() == original
