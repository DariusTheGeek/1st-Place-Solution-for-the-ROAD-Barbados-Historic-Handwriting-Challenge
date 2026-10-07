"""CPU regressions for recipe changes and checking a completed inference run after its inputs change."""
import copy

import pytest
import yaml

from common import data, paths, provenance
from common.io import sha256, write_json
from ensemble import check, run
from models.qwen3vl.predict import check_recipe, load_recipe


@pytest.mark.parametrize('role', ['qwen3vl_strip', 'qwen3vl_nine'])
def test_qwen3vl_rejects_unimplemented_render_settings(role, tmp_path, monkeypatch):
    recipe, _ = load_recipe(role)
    check_recipe(recipe, role)
    changed = copy.deepcopy(recipe)
    if role.endswith('_strip'):
        changed['render']['height'] = 320
    else:
        changed['render']['windows']['height'] = 448
    configs = tmp_path / 'configs'
    (configs / 'recipes').mkdir(parents=True)
    (configs / 'recipes' / f'{role}.yaml').write_text(yaml.safe_dump(changed))
    monkeypatch.setattr(paths, 'CONFIGS', configs)
    with pytest.raises(ValueError, match='render.*fixed renderer'):
        load_recipe(role)


@pytest.fixture
def completed_run(tmp_path, monkeypatch):
    """One real sidecar contract, with GPU computation and image bytes replaced by a small fixture."""
    release, role, fold = 'bundle-001', 'convnext_large', 0
    out = tmp_path / 'run'
    prediction = out / 'predictions' / role / 'test' / 'f0.csv'
    prediction.parent.mkdir(parents=True)
    prediction.write_text('ID,text\nrow,a reading\n')
    identity = dict(role=role, fold=fold, release=release, part='test', rows=1,
                    recipe_sha256=provenance.recipe_hash(role),
                    code_sha256=provenance.reader_code('convnext'),
                    release_signature=provenance.release_signature(release, role),
                    images_sha256='fixture image hash', **provenance.expected_weights(release, role, fold),
                    csv_sha256=sha256(prediction), no_answer=[])
    write_json(prediction.with_suffix('.json'), identity)
    answer = out / 'submission.csv'
    answer.write_text('ID,Target\nrow,a reading\n')
    write_json(out / 'ensemble' / 'stamp.json', dict(
        release=release, rows='test', limit=None, folds=[0], replay_reference=False,
        code_sha256=run.code_sha256(), config_sha256=sha256(paths.CONFIGS / 'ensemble.yaml'),
        inputs={str(p): sha256(p) for p in (prediction, prediction.with_suffix('.json'))},
        outputs={'submission.csv': sha256(answer)}))
    monkeypatch.setattr(data, 'FOLDS', (0,))
    monkeypatch.setattr(data, 'test_ids', lambda: ['row'])
    monkeypatch.setattr(data, 'images_sha256', lambda ids: 'fixture image hash')
    monkeypatch.setattr(run, 'load_config', lambda: {'roles': {role: {}}})
    monkeypatch.setattr(run, 'run_window_files', lambda *args: set())
    monkeypatch.setattr(run, 'manifest_files', lambda *args, **kw: {
        (role, 0): {identity['weights_sha256']}})
    assert check.verified_stamp(out, release)['release'] == release
    return out, release


@pytest.mark.parametrize('changed', ['recipe', 'reader_code', 'release', 'image'])
def test_check_only_rejects_stale_reader_provenance(completed_run, monkeypatch, changed):
    out, release = completed_run
    if changed == 'recipe':
        monkeypatch.setattr(provenance, 'recipe_hash', lambda role: 'changed recipe')
    elif changed == 'reader_code':
        monkeypatch.setattr(provenance, 'reader_code', lambda family: 'changed code')
    elif changed == 'release':
        monkeypatch.setattr(provenance, 'release_signature', lambda *args: 'changed release')
    else:
        monkeypatch.setattr(data, 'images_sha256', lambda ids: 'changed image')
    with pytest.raises(ValueError, match='stale or mismatched'):
        check.verified_stamp(out, release)


def test_check_only_rejects_changed_ensemble_source(completed_run, monkeypatch):
    out, release = completed_run
    monkeypatch.setattr(run, 'code_sha256', lambda: 'changed ensemble code')
    with pytest.raises(SystemExit, match='ensemble source/configuration'):
        check.verified_stamp(out, release)


def test_check_only_rejects_wrong_selected_release(completed_run):
    out, _ = completed_run
    with pytest.raises(SystemExit, match='selected release'):
        check.verified_stamp(out, 'another-release')


def test_check_only_rechecks_window_dependencies(completed_run, monkeypatch):
    out, release = completed_run
    def missing(*args):
        raise ValueError('cuts/test: images, code or recipe changed; rerun step 02')
    monkeypatch.setattr(run, 'run_window_files', missing)
    with pytest.raises(ValueError, match='rerun step 02'):
        check.verified_stamp(out, release)
