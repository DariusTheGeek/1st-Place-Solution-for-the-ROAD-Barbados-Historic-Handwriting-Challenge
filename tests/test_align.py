"""CPU checks for the out-of-fold forced aligner (models/segmenter/align.py).

Expected values come from definitions: exhaustive enumeration of CTC paths on tiny lattices and
boundary positions worked out from the definitions on small examples.
"""
from itertools import product
import json

import numpy as np
import pytest

from common import paths
from models.convnext.codec import Codec
from models.segmenter import align as A

DEFAULT_READERS = 'weights/releases/{release}/convnext_large/f{fold}'


def collapse(path, blank=0):
    out, previous = [], None
    for c in path:
        if c != blank and c != previous:
            out.append(c)
        previous = c
    return out


def brute_force(log_probs, target):
    """Best-scoring frame path that collapses to ``target`` (ties: first in enumeration order is not
    guaranteed equal to Viterbi's, so only the score is compared)."""
    frames, classes = log_probs.shape
    best = -np.inf
    for path in product(range(classes), repeat=frames):
        if collapse(path) == list(target):
            best = max(best, float(sum(log_probs[t, c] for t, c in enumerate(path))))
    return best


def random_log_probs(rng, frames, classes):
    logits = rng.normal(size=(frames, classes))
    return logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))


@pytest.mark.parametrize('seed', range(6))
def test_viterbi_score_matches_enumeration(seed):
    rng = np.random.default_rng(seed)
    lp = random_log_probs(rng, 6, 3)
    target = [1, 2] if seed % 2 else [1, 1]
    spans, total = A.force_align(lp, target)
    assert total == pytest.approx(brute_force(lp, target), abs=1e-12)
    assert len(spans) == len(target)
    assert all(0 <= s < e <= lp.shape[0] for s, e in spans)
    assert all(spans[i][1] <= spans[i + 1][0] for i in range(len(spans) - 1))
    if target[0] == target[1]:
        assert spans[0][1] < spans[1][0]          # a repeated label needs a blank between


def test_viterbi_rejects_impossible_targets():
    lp = np.log(np.full((3, 3), 1 / 3))
    with pytest.raises(A.AlignmentError):
        A.force_align(lp, [1, 1, 1])               # needs 5 frames
    with pytest.raises(A.AlignmentError):
        A.force_align(lp, [])
    with pytest.raises(A.AlignmentError):
        A.force_align(lp, [3])


def test_whitespace_runs_and_boundaries_from_the_definition():
    assert A.whitespace_runs('ab  c d ') == [(2, 4), (5, 6), (7, 8)]
    codec = Codec(tuple(' abc'))
    text = 'ab  c'
    ids = [codec.symbols.index(c) + 1 for c in text]
    # frames: a a b _ ' ' ' ' _ ' ' c  -> spans a(0,2) b(2,3) space(4,6) space(7,8) c(8,9)
    frames = [2, 2, 3, 0, 1, 1, 0, 1, 4]
    lp = np.log(np.eye(5)[frames] * 0.98 + 0.004)
    spans, _ = A.force_align(lp, ids)
    assert spans == [(0, 2), (2, 3), (4, 6), (7, 8), (8, 9)]
    found = A.word_boundaries(text, spans, lp, ids, width=90)
    # one boundary for the double space: centre of frames 4..8 -> 6.0 frames -> 6 * 90 / 9 = 60 px
    assert len(found) == 1 and found[0][0] == pytest.approx(60.0)
    assert found[0][1] == pytest.approx(0.984, abs=1e-6)


def test_align_row_record_and_abstain_rules():
    codec = Codec(tuple(' ab'))
    frames = [2, 0, 1, 0, 3]                       # a _ ' ' _ b  (classes: ' '=1, a=2, b=3)
    lp = np.log(np.eye(4)[frames] * 0.97 + 0.01)
    row = A.align_row('X', 'a b', lp, codec, 100, 40, (5, 30), 2, min_evidence=0.2)
    assert row['cuts'] == [50.0] and row['word_count'] == 2 and row['usable'] and not row['abstain']
    assert list(row)[:5] == ['ID', 'width', 'height', 'band_px', 'cuts'] and row['fold'] == 2
    weak = A.align_row('X', 'a b', lp, codec, 100, 40, (5, 30), 2, min_evidence=0.99)
    assert weak['cut_accepted'] == [False] and not weak['usable'] and not weak['abstain']
    outside = A.align_row('Y', 'a z', lp, codec, 100, 40, (5, 30), 2, min_evidence=0.2)
    assert outside['abstain'] and outside['abstain_reason'] == 'character_outside_codec' and outside['cuts'] == []
    short = A.align_row('Z', 'aaaa b', lp, codec, 100, 40, (5, 30), 2, min_evidence=0.2)
    assert short['abstain'] and short['abstain_reason'] == 'no_alignment_path'
    single = A.align_row('W', 'ab', np.log(np.eye(4)[[2, 0, 3]] * 0.97 + 0.01), codec, 60, 40, (0, 40), 0,
                         min_evidence=0.2)
    assert single['cuts'] == [] and single['usable']


# ---------------------------------------------------------------------------------------------
# out-of-fold readers
# ---------------------------------------------------------------------------------------------


def endpoint(folder, fold, *, weights=None, name=None, rows=None, record_weights=None):
    """A reader endpoint folder (fixture): config.json plus the trainer's training.json for ``fold``."""
    weights = weights or str(fold) * 64
    folder.mkdir(parents=True)
    (folder / 'config.json').write_text(json.dumps(dict(weights=dict(file='model_ema.safetensors', bytes=1,
                                                                     sha256=weights))))
    bindings = dict(A.fold_bindings(fold), name=name or f'convnext_large_f{fold}')
    if rows is not None:
        bindings['rows_sha256'] = rows
    (folder / 'training.json').write_text(json.dumps(dict(step=3, complete=False, bindings=bindings,
                                                          weights_sha256=record_weights or weights)))
    return folder


def test_fold_bindings_follow_the_folds():
    from common import data

    a, b = A.fold_bindings(0), A.fold_bindings(1)
    assert a['name'] == 'convnext_large_f0' and len({a['rows_sha256'], b['rows_sha256']}) == 2
    labelled = sorted(data.train_rows())
    assert a['validation_sha256'] == A.canonical_sha256([i for i, _ in labelled if data.folds()[i] == 0])


def test_reader_pattern_needs_fold():
    with pytest.raises(SystemExit, match='must contain'):
        A.check_readers('weights/releases/bundle-001/convnext_large/f0', 'bundle-001', (0,))


def test_trained_endpoints_must_be_held_out_on_their_fold(tmp_path):
    for k in range(3):
        endpoint(tmp_path / f'ok{k}', k)
    folders, models, readers = A.check_readers(str(tmp_path / 'ok{fold}'), 'x', (0, 1, 2))
    assert [readers[f'f{k}']['held_out_fold'] for k in range(3)] == [0, 1, 2]
    assert [models[f'f{k}']['weights_sha256'] for k in range(3)] == [str(k) * 64 for k in range(3)]
    endpoint(tmp_path / 'other1', 0, weights='9' * 64)              # fold 0's reader offered for fold 1
    with pytest.raises(SystemExit, match='held out on fold 0'):
        A.check_readers(str(tmp_path / 'other{fold}'), 'x', (1,))
    endpoint(tmp_path / 'rows0', 0, rows='0' * 64)                 # trained on other rows than folds 1-4
    with pytest.raises(SystemExit, match='not exactly the labelled rows'):
        A.check_readers(str(tmp_path / 'rows{fold}'), 'x', (0,))
    endpoint(tmp_path / 'count0', 0, name='count_short')            # a word-count reader (all rows)
    with pytest.raises(SystemExit, match='not the training record'):
        A.check_readers(str(tmp_path / 'count{fold}'), 'x', (0,))
    endpoint(tmp_path / 'swap0', 0, record_weights='8' * 64)        # training.json of other weights
    with pytest.raises(SystemExit, match='other weights'):
        A.check_readers(str(tmp_path / 'swap{fold}'), 'x', (0,))
    endpoint(tmp_path / 'same0', 0, weights='5' * 64)
    endpoint(tmp_path / 'same1', 1, weights='5' * 64)
    with pytest.raises(SystemExit, match='same reader weights'):
        A.check_readers(str(tmp_path / 'same{fold}'), 'x', (0, 1))
    bare = tmp_path / 'bare0'
    bare.mkdir()
    (bare / 'config.json').write_text(json.dumps(dict(weights=dict(file='m', bytes=1, sha256='7' * 64))))
    with pytest.raises(SystemExit, match='records no held-out fold'):
        A.check_readers(str(tmp_path / 'bare{fold}'), 'x', (0,))


def test_aligner_refuses_before_reading_anything(tmp_path):
    endpoint(tmp_path / 'r1', 0)
    with pytest.raises(SystemExit, match='held out on fold 0'):
        A.main(['--release', 'x', '--folds', '1', '--reader-dir', str(tmp_path / 'r{fold}')])
    with pytest.raises(SystemExit, match='--ids'):
        A.main(['--release', 'x', '--ids', str(tmp_path / 'ids.txt')])


def test_release_readers_are_listed_out_of_fold(tmp_path):
    if not (paths.release_dir('bundle-001') / 'convnext_large').is_dir():
        pytest.skip('bundle-001 is not staged')
    folders, models, readers = A.check_readers(DEFAULT_READERS, 'bundle-001', (0, 1, 2, 3, 4))
    assert [readers[f'f{k}']['held_out_fold'] for k in range(5)] == [0, 1, 2, 3, 4]
    assert all(readers[f'f{k}']['folder'] == f'convnext_large/f{k}' for k in range(5))
    # a pattern that hands fold 0 the reader of fold 1 is refused
    (tmp_path / 'f0').symlink_to(paths.release_dir('bundle-001') / 'convnext_large' / 'f1', target_is_directory=True)
    with pytest.raises(SystemExit, match='held out on fold 1'):
        A.check_readers(str(tmp_path / 'f{fold}'), 'bundle-001', (0,))
