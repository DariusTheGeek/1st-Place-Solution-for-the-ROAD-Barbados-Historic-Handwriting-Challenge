"""Every model step finds the fragments of a release built by run_training.sh, and refuses a smoke release outside a
bounded run. Each case needs its own environment (it imports the step module); others are skipped:

    .venvs/core/bin/python -m pytest tests/test_release_readers.py      # Kraken, Qwen3-VL, cut models, ConvNeXt
    .venvs/qwen35/bin/python -m pytest tests/test_release_readers.py    # Qwen3.5
    .venvs/lighton/bin/python -m pytest tests/test_release_readers.py   # LightOnOCR-2

Fixtures only (tests/training_fakes.py): tiny files, no model is loaded.
"""
import importlib

import pytest

from common import paths
from tests import training_fakes as fakes_lib

REL = 'unit-run'


def step_module(name):
    try:
        return importlib.import_module(name)
    except ImportError as error:          # another environment's step
        pytest.skip(f'{name} needs its own environment ({error})')


@pytest.fixture(params=[None, 3])
def release(request, tmp_path, monkeypatch):
    """A built release (whole schedule, or bounded at 3 updates: a smoke release) of fold 0."""
    from scripts.train import make_release
    fakes = fakes_lib.fake_repository(tmp_path, monkeypatch)
    monkeypatch.setattr(make_release, '_crop_bank', lambda release, fold: fakes.bank(fold))
    bounded = request.param
    fakes.marker(REL, folds=(0,), max_steps=bounded, eval_limit=2 if bounded else None)
    fakes.whole_release(REL, folds=(0,), bounded=bounded, eval_limit=2 if bounded else None)
    make_release.build(REL)
    return bool(bounded)


def test_qwen35_reads_the_release(release):
    predict = step_module('models.qwen35.predict')
    recipe, _, _ = predict.load_recipe('qwen35_nine')
    if release:
        with pytest.raises(ValueError, match='bounded'):
            predict.weights_for(REL, 'qwen35_nine', 0, recipe)
    base_dir, base_files, package_dir, files = predict.weights_for(REL, 'qwen35_nine', 0, recipe, allow_smoke=release)
    assert package_dir == paths.release_dir(REL) / 'qwen35_nine' / 'f0'
    assert [f['path'] for f in files] == ['qwen35_nine/f0/adaptation.safetensors', 'qwen35_nine/f0/adaptation.json']
    predict.require_files(package_dir, files, predict.fetch_command('qwen35_nine', REL))
    assert predict.fetch_command('qwen35_nine', REL) == f'bash scripts/01_get_weights.sh --release {REL}'
    assert predict.fetch_command('qwen35_nine') == 'bash scripts/01_get_weights.sh --release bundle-001'


def test_lighton_reads_the_release(release):
    predict = step_module('models.lighton.predict')
    model = step_module('models.lighton.model')
    if release:
        with pytest.raises(ValueError, match='bounded'):
            predict.weights_entry(REL, 'lighton_strip', 0)
    directory, entry = predict.weights_entry(REL, 'lighton_strip', 0, allow_smoke=release)
    assert directory == paths.release_dir(REL) / 'lighton_strip' / 'f0' and len(entry['files']) == 10
    model.verify_package(directory, entry)
    assert entry['state_sha256'] == 's' * 64


def test_kraken_and_qwen3vl_read_the_release(release):
    kraken = step_module('models.kraken.predict')
    qwen3vl = step_module('models.qwen3vl.predict')
    recipe, _ = kraken.load_recipe()
    weights = kraken.check_weights(REL, recipe, (0,), allow_smoke=release)
    assert weights[0]['folder'] == paths.release_dir(REL) / 'kraken_medium' / 'f0'
    part = qwen3vl.manifest_part('qwen3vl_strip', REL)
    assert qwen3vl.verify_files(paths.release_dir(REL) / 'qwen3vl_strip' / 'f0', part['folds']['0']['files'], {})
    assert bool(part.get('smoke')) is release


def test_cut_models_and_convnext_read_the_release(release):
    from models.convnext import staged
    from preprocessing import cuts
    entry, files, config = staged.check_config(REL, 'segmenter', 'segmenter/gap_f4')   # step 02 and the aligner
    staged.verify_files(REL, 'segmenter/gap_f4', files)
    assert set(cuts.release_cut_models(REL)) == {'count_short', 'count_tall', 'gap_f0', 'gap_f1', 'gap_f2', 'gap_f3',
                                                 'gap_f4'}
    if release:
        with pytest.raises(staged.ManifestError, match='bounded'):
            staged.check_config(REL, 'convnext_large', 'convnext_large/f0', allow_smoke=False)
    entry, files, _ = staged.check_config(REL, 'convnext_large', 'convnext_large/f0', allow_smoke=release)
    assert entry['fold'] == 0


@pytest.mark.parametrize('role', ['qwen3vl_strip', 'qwen35_strip', 'lighton_strip', 'convnext_large', 'kraken_medium'])
def test_ensemble_recipe_identity_matches_reader(role):
    from common import provenance
    module = step_module(f"models.{role.split('_')[0]}.predict")
    if role.startswith(('qwen3vl_', 'qwen35_', 'lighton_')):
        loaded = module.load_recipe(role)
    else:
        loaded = module.load_recipe()
    assert loaded[-1] == provenance.recipe_hash(role)
