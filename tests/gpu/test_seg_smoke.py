"""GPU smoke for the seven cut models: load them from the release, cut two test rows twice.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venvs/seg/bin/python -m pytest tests/gpu/test_seg_smoke.py -m gpu

Checks the loaded model hashes against the staged configs, the record contract, repeatability,
and (when ``ROAD_EXPECTED_CUTS`` names a cut JSONL from an earlier verified run) exact equality
of ``cuts`` and ``band_px`` for the two rows. ``ROAD_RELEASE`` selects the release (default
bundle-001).
"""
import json
import os

import pytest

torch = pytest.importorskip('torch')
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')]

RELEASE = os.environ.get('ROAD_RELEASE', 'bundle-001')


@pytest.fixture(scope='module')
def models():
    from common import paths
    from models.segmenter.model import load_cut_models
    from models.segmenter.predict import load_recipe

    if not (paths.release_dir(RELEASE) / 'segmenter').is_dir():
        pytest.skip(f'cut models of {RELEASE} are not staged')
    recipe, _ = load_recipe()
    return load_cut_models(paths.release_dir(RELEASE), recipe, 'cuda')


def test_models_match_staged_configs(models):
    from preprocessing.cuts import release_cut_models

    assert models.hashes == release_cut_models(RELEASE)
    assert len(models.gap_finders) == 5 and sorted(models.readers) == ['count_short', 'count_tall']


def test_two_rows_contract_and_repeatability(models):
    from common import data, paths
    from models.segmenter.model import cut_row, prepare_row

    ids = list(data.test_ids())[:2]
    first = [cut_row(models, prepare_row(models, i, paths.image_path(i))) for i in ids]
    again = [cut_row(models, prepare_row(models, i, paths.image_path(i))) for i in ids]
    assert first == again
    for record in first:
        assert list(record)[:5] == ['ID', 'width', 'height', 'band_px', 'cuts']
        assert 0 <= record['band_px'][0] < record['band_px'][1] <= record['height']
        assert record['cuts'] == sorted(record['cuts']) and all(0 < x < record['width'] for x in record['cuts'])
        assert len(record['cuts']) <= max(0, record['word_count'] - 1)
        assert record['cuts'] == [round(x, 1) for x in record['boundaries']]
    expected = os.environ.get('ROAD_EXPECTED_CUTS')
    if expected:
        with open(expected, encoding='utf-8') as f:
            saved = {row['ID']: row for row in map(json.loads, f)}
        for record in first:
            assert record['cuts'] == saved[record['ID']]['cuts']
            assert record['band_px'] == saved[record['ID']]['band_px']
