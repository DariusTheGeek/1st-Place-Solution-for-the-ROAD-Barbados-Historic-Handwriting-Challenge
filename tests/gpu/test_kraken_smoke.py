"""GPU smoke test of the Kraken medium reader: every fold loads and reads 2 test rows.

    CUDA_VISIBLE_DEVICES=0 .venvs/kraken/bin/python -m pytest tests/gpu/test_kraken_smoke.py -q

Checks per fold: the staged files match the manifest, codec.json equals the checkpoint codec,
emissions are finite log-softmax rows over all classes and repeat bit-for-bit, the greedy text is
non-empty; then the language-model fused beam returns up to 25 distinct alternatives, best first.
Skips without a CUDA GPU, the staged weights, the images or the language models.
"""
import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('kraken')
pytest.importorskip('kenlm')

from common import data, paths  # noqa: E402
from models.kenlm import fusion  # noqa: E402
from models.kraken import predict  # noqa: E402
from models.kraken.codec import read_codec_file  # noqa: E402
from models.kraken.model import Reader, configure_torch  # noqa: E402

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')]
RELEASE = 'bundle-001'
FOLDS = (0, 1, 2, 3, 4)


@pytest.fixture(scope='module')
def setup():
    recipe, _ = predict.load_recipe()
    try:
        weights = predict.check_weights(RELEASE, recipe, FOLDS)
    except FileNotFoundError as error:
        pytest.skip(str(error))
    ids = data.test_ids()[:2]
    if not all(paths.image_path(i).is_file() for i in ids):
        pytest.skip('images missing; run scripts/00_get_data.sh')
    configure_torch()
    return recipe, weights, ids


@pytest.fixture(scope='module')
def language_model(setup):
    recipe = setup[0]
    try:
        lms = predict.check_language_models(recipe, {'char6_all'})
    except (FileNotFoundError, ValueError) as error:
        pytest.skip(str(error))
    d = recipe['decode']
    return fusion.CharLM(lms['char6_all']['path'], d['lm_alpha'], d['length_bonus'], d['space_token'])


@pytest.mark.parametrize('fold', FOLDS)
def test_fold_loads_and_reads_two_rows(setup, language_model, fold):
    recipe, weights, ids = setup
    classes = predict.check_config(weights[fold], recipe)
    reader = Reader(weights[fold]['model'], recipe, 'cuda:0')
    c2l, codec_classes = read_codec_file(weights[fold]['codec'])
    assert c2l == reader.codec.c2l and codec_classes == classes == reader.reader.num_classes
    d = recipe['decode']
    settings = dict(beam=d['beam'], prune=d['prune'], frame_topk=d['frame_topk'], nbest=d['nbest'])
    for rid in ids:
        first = reader.emissions(paths.image_path(rid))
        again = reader.emissions(paths.image_path(rid))
        assert first.dtype == np.float32 and first.ndim == 2 and first.shape[1] == classes
        assert first.shape[0] > 0 and np.isfinite(first).all()
        assert np.allclose(np.logaddexp.reduce(first.astype(np.float64), axis=1), 0.0, atol=1e-4)
        assert np.array_equal(first, again), 'emissions are not repeatable'
        assert reader.greedy(first).strip()
        alternatives = fusion.nbest(first, reader.index_to_char, language_model, settings)
        scores = [x['score'] for x in alternatives]
        assert 1 <= len(alternatives) <= d['nbest']
        assert scores == sorted(scores, reverse=True) and np.isfinite(scores).all()
        assert len({x['text'] for x in alternatives}) == len(alternatives)
    del reader
    torch.cuda.empty_cache()
