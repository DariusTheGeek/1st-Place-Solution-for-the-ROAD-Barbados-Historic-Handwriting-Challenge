"""Fold preparation: grouping semantics, original input integrity and frozen-file protection.

Run in the seg environment. The real-data byte comparison is also available through
preprocessing.folds --verify-frozen; it is not repeated by every unit test run.
"""
import hashlib
import pytest

pytest.importorskip('sklearn')
pytest.importorskip('imagehash')

import pandas as pd
from PIL import Image

from preprocessing import folds


def test_grouping_combines_text_and_visual_relations_transitively():
    # a/b have the same text, b/c have nearby visual hashes; d is unrelated.
    # e/f are byte-identical images even with distant perceptual hashes.
    frame = pd.DataFrame(dict(ID=list('abcdef'), normalized_target=['same', 'same', 'c', 'd', 'e', 'f'],
                              image_sha256=['a', 'b', 'c', 'd', 'identical', 'identical'],
                              phash=[0, 0xffff, 0xfffe, 0xff0000, 0xff000000, 0xff00000000],
                              dhash=[0, 0xffff, 0xfffe, 0xff0000, 0xff000000, 0xff00000000]))
    groups = folds.primary_groups(frame, threshold=1)
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] not in (groups[0], groups[4])
    assert groups[4] == groups[5]
    assert groups.nunique() == 3


def test_normalization_is_for_grouping_only():
    recipe = {'text_normalization': {'unicode_form': 'NFKC', 'casefold': True, 'collapse_whitespace': True}}
    target = '  Ａbc\tD^r  '
    features = folds.text_features('a', target, recipe)
    assert features['normalized_target'] == 'abc d^r'
    assert features['target_char_count'] == len(target)
    assert features['target_starts_upper'] is False  # original starts with a space
    assert target == '  Ａbc\tD^r  '


def test_image_profile_rejects_changed_official_bytes(tmp_path):
    path = tmp_path / 'a.jpg'
    Image.new('RGB', (64, 24), 'white').save(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    spec = {'perceptual_hash_size': 8, 'max_long_side': 2048}
    result = folds.image_features(path, spec, digest)
    assert (result['width_px'], result['height_px']) == (64, 24)
    assert result['ink_fraction'] == 0
    with pytest.raises(ValueError, match='official checksum'):
        folds.image_features(path, spec, '0' * 64)


def test_frozen_comparison_rejects_mismatch_without_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(folds.paths, 'ARTIFACTS', tmp_path)
    folder = tmp_path / 'folds'
    folder.mkdir()
    (folder / 'membership.csv').write_text('ID,fold\na,0\n')
    (folder / 'groups.csv').write_text('ID,group,fold,stratum\na,g,0,c0\n')
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    folds.verify_frozen(before['membership.csv'].decode(), before['groups.csv'].decode())
    with pytest.raises(ValueError, match='differs from the frozen'):
        folds.verify_frozen('ID,fold\na,1\n', before['groups.csv'].decode())
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before


def test_existing_output_is_refused_before_generation(tmp_path, monkeypatch):
    marker = tmp_path / 'marker'
    marker.write_text('keep')

    def unexpected(*args):
        pytest.fail('generation started before checking the output directory')

    monkeypatch.setattr(folds, 'generate', unexpected)
    with pytest.raises(SystemExit) as error:
        folds.main(['--output', str(tmp_path)])
    assert error.value.code == 2
    assert marker.read_text() == 'keep'
