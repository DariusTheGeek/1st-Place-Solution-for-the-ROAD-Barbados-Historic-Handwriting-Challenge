"""Metric checks against hand-computed examples and an independent edit-distance implementation."""
import math
import random

import pytest

from common.metrics import score


def edit_distance(a, b):
    """Plain dynamic-programming Levenshtein distance over any two sequences."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def reference_similarity(refs, preds):
    wc = [math.sqrt(max(len(r), 1)) for r in refs]
    ww = [math.sqrt(max(len(r.split()), 1)) for r in refs]
    c = sum(w * edit_distance(r, p) for w, r, p in zip(wc, refs, preds)) / sum(wc)
    w = sum(w * edit_distance(r.split(), p.split()) for w, r, p in zip(ww, refs, preds)) / sum(ww)
    return 1 - 0.5 * c / 55 - 0.5 * w / 12


def test_identical_rows_score_one():
    s = score(['a b c', 'xyz'], ['a b c', 'xyz'])
    assert s['similarity'] == 1.0 and s['exact_rows'] == 2 and s['corpus_cer'] == 0 and s['corpus_wer'] == 0


def test_single_substitution():
    s = score(['abc'], ['abd'])
    assert s['similarity'] == pytest.approx(1 - 0.5 / 55 - 0.5 / 12, abs=1e-15)


def test_length_weighting():
    # character weights sqrt(4)=2 and 1; word weights 1 and 1
    s = score(['aaaa', 'b'], ['aaab', 'b'])
    assert s['similarity'] == pytest.approx(1 - 0.5 * (2 / 3) / 55 - 0.5 * (1 / 2) / 12, abs=1e-15)
    assert s['corpus_cer'] == pytest.approx(1 / 5) and s['corpus_wer'] == pytest.approx(1 / 2)


def test_empty_reference_counts_as_length_one():
    s = score(['', 'ab'], ['x', 'ab'])
    c = (1 * 1 + math.sqrt(2) * 0) / (1 + math.sqrt(2))
    w = (1 * 1 + 1 * 0) / 2
    assert s['similarity'] == pytest.approx(1 - 0.5 * c / 55 - 0.5 * w / 12, abs=1e-15)


def test_word_edits_use_whitespace_tokens():
    s = score(['the  quick fox'], ['the quick  fox'])  # spacing differs, words do not
    assert s['weighted_mean_word_edits'] == 0 and s['weighted_mean_character_edits'] == pytest.approx(2)


def test_random_rows_match_independent_implementation():
    rng = random.Random(7)
    alphabet = 'ab c&'
    refs = [''.join(rng.choice(alphabet) for _ in range(rng.randint(0, 25))) for _ in range(200)]
    preds = [''.join(rng.choice(alphabet) for _ in range(rng.randint(0, 25))) for _ in range(200)]
    assert score(refs, preds)['similarity'] == pytest.approx(reference_similarity(refs, preds), abs=1e-12)


def test_rejects_mismatched_lists():
    with pytest.raises(ValueError):
        score(['a'], [])
