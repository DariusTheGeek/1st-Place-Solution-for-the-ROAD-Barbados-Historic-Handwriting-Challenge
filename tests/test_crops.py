"""CPU checks for the crop generator (preprocessing/crops.py) on a small made-up population."""
import json
import re

import pytest

from preprocessing import crops as C

RECIPE = dict(seed=7, kinds=list(C.KINDS), rows_per_kind=50, per_parent_cap=2, per_parent_cap_by_kind={'fivegram': 4},
              min_width_px=24)


def population():
    """Ten rows over folds 0-4 with exact references and evenly spaced aligned boundaries."""
    texts = ['the s^d John Smith of the said Island Planter and', 'Know all men by these presents that I',
             'In witness whereof I have hereunto set my hand', 'one thousand six hundred and sixty two 1662',
             'Said Plantation, with the houses & mills', 'to have and to hold the same unto the said',
             'the Said land in the parish of St. Michael', 'and further I the said John do covenant',
             'unto Thomas Jones his heires and assignes forever', 'Signed sealed and delivered in presence of us']
    targets, membership, alignment = {}, {}, {}
    for n, text in enumerate(texts):
        row_id = f'row{n:02d}'
        targets[row_id] = text
        membership[row_id] = n % 5
        words = text.split()
        width = 60 * len(words)
        alignment[row_id] = dict(ID=row_id, width=width, height=80, band_px=[10, 70],
                                 boundaries=[60.0 * k + 0.4 for k in range(1, len(words))],
                                 cuts=[round(60.0 * k + 0.4, 1) for k in range(1, len(words))],
                                 usable=True, abstain=False, fold=n % 5)
    return targets, membership, alignment


def test_bank_is_fold_safe_exact_and_deterministic():
    targets, membership, alignment = population()
    alignment['row03']['usable'] = False             # an unusable alignment never makes crops
    rows, stats = C.build_bank(0, alignment, targets, membership, RECIPE)
    again, _ = C.build_bank(0, alignment, targets, membership, RECIPE)
    assert rows == again and rows
    parents = {r['parent_id'] for r in rows}
    assert all(membership[p] != 0 for p in parents)          # held-out fold 0 rows never appear
    assert 'row03' not in parents
    for r in rows:
        target = targets[r['parent_id']]
        assert target[r['char_start']:r['char_end']] == r['text'] and r['text'] == r['text'].strip()
        words = [(m.start(), m.end()) for m in re.finditer(r'\S+', target)]
        assert (r['char_start'], r['char_end']) == (words[r['word_start']][0], words[r['word_end']][1])
        x0, y0, x1, y1 = r['box']
        assert y0 == 0 and y1 == 80 and x1 - x0 >= 24
        assert x0 == (0 if r['word_start'] == 0 else round(60.0 * r['word_start'] + 0.4))
        assert r['held_out_fold'] == 0 and r['seed'] == 7
    per_parent = {}
    for r in rows:
        per_parent[(r['kind'], r['parent_id'])] = per_parent.get((r['kind'], r['parent_id']), 0) + 1
    assert all(n <= (4 if kind == 'fivegram' else 2) for (kind, _), n in per_parent.items())
    assert {r['kind'] for r in rows} <= set(C.KINDS)
    assert stats['rows'] == len(rows) and stats['donors'] == len(parents | {p for p in targets if
                                                                              membership[p] != 0} - {'row03'})
    json.dumps(rows)


def test_kinds_follow_their_policies():
    targets, membership, alignment = population()
    rows, _ = C.build_bank(1, alignment, targets, membership, RECIPE)
    for r in rows:
        n_words = len(targets[r['parent_id']].split())
        span = r['word_end'] - r['word_start'] + 1
        if r['kind'] == 'fivegram':
            assert span == 5
        elif r['kind'] == 'tail':
            assert r['word_end'] == n_words - 1 and n_words >= 8
        elif r['kind'] == 'caretpunct':
            window = r['text'].split()
            assert any('^' in w or set(w) & C.PUNCT_CHARS for w in window)
        else:
            assert 1 <= span <= 4


def test_word_lists_from_training_text():
    lists = C.word_lists({'a': 'Said land and the said lande', 'b': 'the house said'})
    assert lists['final_e_variants'] == ['land']
    assert lists['minority_case_forms'] == ['Said']          # 'Said' once against 'said' twice


def test_check_rows_catches_violations():
    targets, membership, alignment = population()
    rows, _ = C.build_bank(2, alignment, targets, membership, RECIPE)
    bad = dict(rows[0], text=rows[0]['text'] + 'x')
    with pytest.raises(C.CropError, match='exact'):
        C.check_rows([bad], 2, targets, membership)
    leaked = dict(rows[0], parent_id=next(p for p in targets if membership[p] == 2))
    with pytest.raises(C.CropError, match='training partition'):
        C.check_rows([leaked], 2, targets, membership)
    wide = dict(rows[0], box=[0, 0, rows[0]['parent_width'] + 1, 80])
    with pytest.raises(C.CropError, match='box'):
        C.check_rows([wide], 2, targets, membership)


def test_load_bank_refuses_stale_crop_settings(tmp_path, monkeypatch):
    from common.io import sha256

    targets, membership, alignment = population()
    rows, _ = C.build_bank(0, alignment, targets, membership, RECIPE)
    bank = tmp_path / 'f0.jsonl'
    bank.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    stamp = dict(held_out_fold=0, rows=len(rows), jsonl_sha256=sha256(bank),
                 recipe_sha256='current-recipe')
    stamp_path = tmp_path / 'f0.json'
    stamp_path.write_text(json.dumps(stamp))
    monkeypatch.setattr(C, 'load_recipe', lambda: (RECIPE, 'current-recipe'))
    monkeypatch.setattr(C.data, 'train_rows', lambda: list(targets.items()))
    monkeypatch.setattr(C.data, 'folds', lambda: membership)
    assert C.load_bank('test', 0, directory=tmp_path) == rows

    # Unchanged crop bytes cannot make obsolete crop settings current.
    stamp['recipe_sha256'] = 'obsolete'
    stamp_path.write_text(json.dumps(stamp))
    with pytest.raises(C.CropError, match='recipe_sha256'):
        C.load_bank('test', 0, directory=tmp_path)
