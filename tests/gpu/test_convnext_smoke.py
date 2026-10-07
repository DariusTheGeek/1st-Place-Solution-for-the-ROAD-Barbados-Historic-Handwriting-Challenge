"""GPU smoke for the ConvNeXt-large reader: every fold, the first two test rows and the first two
held-out rows, using the batch plan of a full run; texts must equal the reference predictions.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venvs/seg/bin/python -m pytest tests/gpu/test_convnext_smoke.py -m gpu

``ROAD_RELEASE`` selects the release (default bundle-001).
"""
import os

import pytest

torch = pytest.importorskip('torch')
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')]

RELEASE = os.environ.get('ROAD_RELEASE', 'bundle-001')


class QuietLog:
    def begin(self, phase, total):
        self.total = total

    def advance(self, n=1):
        pass


@pytest.mark.parametrize('fold', [0, 1, 2, 3, 4])
def test_fold_two_rows_match_reference(fold):
    from common import paths
    from common.io import read_csv
    from models.convnext.model import load_reader
    from models.convnext.predict import load_recipe, model_folder, part_ids, predict_part

    recipe, _ = load_recipe()
    folder = model_folder(RELEASE, recipe, fold)
    if not (folder / 'config.json').is_file():
        pytest.skip(f'{folder} is not staged')
    reader = load_reader(folder, 'cuda')
    try:
        for part in ('test', 'oof'):
            row_ids, texts, log_probs = predict_part(reader, part_ids(part, fold), recipe, 2, 4, QuietLog(), part,
                                                     keep_emissions=True)
            reference = read_csv(paths.reference_predictions_file('convnext_large', part, fold))[:2]
            assert row_ids == [r['ID'] for r in reference]
            assert texts == [r['text'] for r in reference]
            assert all(lp.shape[1] == reader.codec.vocabulary_size for lp in log_probs)
    finally:
        del reader
        torch.cuda.empty_cache()
