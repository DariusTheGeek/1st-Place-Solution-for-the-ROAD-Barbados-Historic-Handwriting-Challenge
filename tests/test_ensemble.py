"""Combination checks. The full byte-for-byte replay is `bash scripts/20_ensemble.sh --replay-reference --rows all`."""
import pytest
import yaml

from common import data, paths
from common.io import read_csv, read_json
from ensemble import submission
from ensemble.combine import combine, weighted_choice
from ensemble.rewrite import apply_patches, patch_options
from ensemble.run import one, init_worker
from ensemble.streams import load_reader, votes

CFG = yaml.safe_load((paths.CONFIGS / 'ensemble.yaml').read_text())


def reference_readers(parts):
    no_answer = read_json(paths.REFERENCE / 'predictions' / 'no_answer.json')
    readers = {}
    for role, spec in CFG['roles'].items():
        suffix = '.jsonl' if 'nbest' in spec else '.csv'
        for part in parts:
            for f in data.FOLDS:
                path = paths.reference_predictions_file(role, part, f, suffix)
                m = load_reader(path, 'nbest' in spec, no_answer.get(f'{part}/{role}/f{f}', []))
                readers.setdefault((role, f), {}).update(m)
    return readers


@pytest.fixture(scope='module')
def readers():
    return reference_readers(('test', 'oof'))


def test_replay_subset_matches_reference(readers):
    init_worker(CFG, readers)
    sub = {r['ID']: r['Target'] for r in read_csv(paths.REFERENCE / 'submission.csv')}
    held = {r['ID']: r['Target'] for r in read_csv(paths.REFERENCE / 'oof_ensemble.csv')}
    convnext_oof = {k: v for f in data.FOLDS for k, v in readers[('convnext_large', f)].items() if k in held}
    special = ['fjODbAygJXuQoAcT'] + [k for k, v in convnext_oof.items() if v == ''][:1]
    test_rows = data.test_ids()[:40] + [k for k in special if k in sub]
    oof_rows = [k for f in data.FOLDS for k in data.fold_ids(f)[:8]] + [k for k in special if k in held]
    for k in test_rows:
        assert one((k, 'test', data.FOLDS))[3] == sub[k], k
    for k in oof_rows:
        assert one((k, 'oof', (data.folds()[k],)))[3] == held[k], k


def test_no_answer_is_dropped_but_empty_answer_votes():
    readers = {}
    for role, spec in CFG['roles'].items():
        for f in data.FOLDS:
            readers[(role, f)] = {'x': [('a b', -1.0), ('a c', -2.0)] if 'nbest' in spec else 'a b'}
    readers[('qwen3vl_nine', 1)]['x'] = None          # no answer
    readers[('convnext_large', 2)]['x'] = ''           # an empty answer still votes
    texts, weights, groups = votes('x', data.FOLDS, readers, CFG)
    assert sum(t is None for t in texts) == 1 and texts.count('') == 1
    assert abs(sum(weights) - 1) < 1e-12
    assert combine(['', 'a', None], [0.6, 0.4, 0.5]) == ''      # an empty answer can win
    assert combine(['b', 'a', None], [0.4, 0.6, 5.0]) == 'a'    # no answer never votes


def test_weighted_choice_prefers_default_on_ties():
    assert weighted_choice(['x', 'y'], [0.5, 0.5], 'y') == 'y'
    assert weighted_choice(['x', 'y', 'x'], [0.3, 0.5, 0.3], 'y') == 'x'


def test_patch_options_and_apply():
    base = 'the quick fox'
    options = patch_options(base, 'the quick brown fox')
    assert apply_patches(base, [options[0]]) == 'the quick brown fox'
    assert apply_patches(base, [p for p in patch_options(base, 'the fox')][:1]) == 'the fox'
    with pytest.raises(ValueError):
        apply_patches('abcd', [(0, 2, 'x'), (1, 3, 'y')])


def test_submission_validation():
    ids = ['a', 'b']
    assert submission.validate(ids, [('a', 'x'), ('b', 'y')]) == []
    assert 'empty predictions' in submission.validate(ids, [('a', ''), ('b', 'y')])
    assert 'embedded line breaks' in submission.validate(ids, [('a', 'x\ny'), ('b', 'y')])
    assert submission.validate(ids, [('b', 'y'), ('a', 'x')])


def test_sidecar_checks(tmp_path):
    import json
    from ensemble.run import verify_sidecar
    path = tmp_path / 'f0.csv'
    path.write_text('ID,text\na,b\n')
    from common.io import sha256
    for key in ('csv_sha256', 'sha256'):
        (tmp_path / 'f0.json').write_text(json.dumps({key: sha256(path), 'role': 'r', 'fold': 0}))
        assert verify_sidecar(path, 'r', 0)[key] == sha256(path)
    (tmp_path / 'f0.json').write_text(json.dumps({'csv_sha256': sha256(path), 'role': 'r', 'fold': 0, 'partial': True}))
    with pytest.raises(ValueError, match='partial'):
        verify_sidecar(path, 'r', 0)
    with pytest.raises(ValueError, match='partial'):
        verify_sidecar(path, 'r', 0, bounded=True)             # partial outputs never feed the ensemble
    (tmp_path / 'f0.json').write_text(json.dumps({'csv_sha256': sha256(path), 'role': 'r', 'fold': 0, 'smoke': True}))
    with pytest.raises(ValueError, match='smoke'):
        verify_sidecar(path, 'r', 0)                           # smoke outputs: refused in a full run
    assert verify_sidecar(path, 'r', 0, bounded=True)['smoke']  # ... and combined in a bounded one
    for weights, ok in (('weights/releases/rel/r/f0', True), ('weights/releases/rel/r/f0/model.safetensors', True),
                        ('outputs/runs/rel/train/r_f0/endpoint', False), ('weights/releases/other/r/f0', False)):
        (tmp_path / 'f0.json').write_text(json.dumps({'csv_sha256': sha256(path), 'role': 'r', 'fold': 0,
                                                      'weights': weights}))
        if ok:
            verify_sidecar(path, 'r', 0, release='rel')
        else:
            with pytest.raises(ValueError, match='other weights'):
                verify_sidecar(path, 'r', 0, release='rel')
    (tmp_path / 'f0.json').write_text(json.dumps({'csv_sha256': '0' * 64, 'role': 'r', 'fold': 0}))
    with pytest.raises(ValueError, match='does not match'):
        verify_sidecar(path, 'r', 0)


def test_check_refuses_outputs_older_than_their_inputs(tmp_path):
    import os
    from ensemble.check import verified_stamp
    from ensemble.run import code_sha256
    from common.io import sha256, write_json
    out = tmp_path / 'run'
    with pytest.raises(SystemExit, match='run step 20 first'):
        verified_stamp(out)
    reader = tmp_path / 'f0.csv'
    reader.write_text('ID,text\na,b\n')
    (out / 'ensemble').mkdir(parents=True)
    (out / 'submission.csv').write_text('ID,Target\na,b\n')
    write_json(out / 'ensemble' / 'stamp.json', dict(
        rows='test', limit=None, replay_reference=True, code_sha256=code_sha256(),
        config_sha256=sha256(paths.CONFIGS / 'ensemble.yaml'),
        inputs={os.path.relpath(reader, paths.ROOT): sha256(reader)},
        outputs={'submission.csv': sha256(out / 'submission.csv')}))
    assert verified_stamp(out)['rows'] == 'test'
    reader.write_text('ID,text\na,x\n')                      # a reader output changed after step 20
    with pytest.raises(SystemExit, match='changed since step 20'):
        verified_stamp(out)


def test_sidecar_names_release_weights_and_this_runs_windows(tmp_path):
    import json
    from common.io import sha256
    from ensemble.run import verify_sidecar
    path = tmp_path / 'f0.csv'
    path.write_text('ID,text\na,b\n')
    files = {('r_nine', 0): {'a' * 64}}
    windows = {'c' * 64, 'v' * 64}                     # this run's cut file and the views built from it

    def check(**fields):
        (tmp_path / 'f0.json').write_text(json.dumps(dict(csv_sha256=sha256(path), role='r_nine', fold=0, **fields)))
        return verify_sidecar(path, 'r_nine', 0, release='rel', release_files=files, window_files=windows)

    check(adapter_sha256='a' * 64, views_sha256='v' * 64)                          # Qwen3-VL style
    check(weights='weights/releases/rel/r_nine/f0', inputs={'kind': 'cuts', 'jsonl_sha256': 'c' * 64})
    for fields, message in (
            (dict(views_sha256='v' * 64), 'does not name the weights'),
            (dict(adapter_sha256='b' * 64, views_sha256='v' * 64), 'other weights'),
            (dict(adapter_sha256='a' * 64, views_sha256='x' * 64), 'not built from this run'),
            (dict(adapter_sha256='a' * 64), 'not built from this run'),
            (dict(weights='weights/releases/rel/r_nine/f0',
                  inputs={'kind': 'cuts file', 'sha256': 'c' * 64, 'development_override': True}), 'not built from this run')):
        with pytest.raises(ValueError, match=message):
            check(**fields)


def test_complete_run_writes_the_final_submission_and_a_bounded_run_does_not(tmp_path, monkeypatch):
    """A complete run over the test rows also writes outputs/submission/final_submission.csv, byte-identical
    to its submission.csv; a bounded (--limit) run writes neither. Reader files: the saved reference
    predictions, so the answer must equal reference-001."""
    import shutil
    import sys
    from common.io import sha256
    from ensemble import run
    no_answer = read_json(paths.REFERENCE / 'predictions' / 'no_answer.json')
    for role, spec in CFG['roles'].items():
        suffix = '.jsonl' if 'nbest' in spec else '.csv'
        for f in data.FOLDS:
            dest = tmp_path / 'run' / 'predictions' / role / 'test' / f'f{f}{suffix}'
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(paths.reference_predictions_file(role, 'test', f, suffix), dest)
            dest.with_suffix('.json').write_text('{}\n')
    monkeypatch.setenv('ROAD_RUN_DIR', str(tmp_path / 'run'))
    monkeypatch.delenv('STEP_LOG_DIR', raising=False)
    monkeypatch.setattr(run, 'manifest_files', lambda release, **kw: {})
    monkeypatch.setattr(run, 'run_window_files', lambda release, part, bounded: {})
    monkeypatch.setattr(run, 'verify_sidecar', lambda path, role, fold, **kw:
                        dict(no_answer=no_answer.get(f'test/{role}/f{fold}', [])))
    final = tmp_path / 'outputs' / 'submission' / 'final_submission.csv'
    monkeypatch.setattr(submission, 'FINAL', final)

    monkeypatch.setattr(sys, 'argv', ['ensemble.run', '--release', 'check', '--rows', 'test', '--limit', '3',
                                      '--workers', '2'])
    run.main()
    assert not final.exists() and not (tmp_path / 'run' / 'submission.csv').exists()

    monkeypatch.setattr(sys, 'argv', ['ensemble.run', '--release', 'check', '--rows', 'test', '--workers', '4'])
    run.main()
    answer = (tmp_path / 'run' / 'submission.csv').read_bytes()
    assert answer == (paths.REFERENCE / 'submission.csv').read_bytes()
    assert final.read_bytes() == answer
    assert read_json(tmp_path / 'run' / 'ensemble' / 'stamp.json')['final_submission']['sha256'] == sha256(final)


def test_spot_check_compares_a_bounded_run_with_the_shipped_predictions(tmp_path, monkeypatch):
    """Step 21 on a bounded run: every reading and answer on its test rows, exactly as written, against
    outputs/reference/; one changed reading is counted, not hidden."""
    import json
    from ensemble.check import spot_check
    from common.io import csv_text, read_csv
    monkeypatch.setenv('ROAD_RUN_DIR', str(tmp_path))
    ids = data.test_ids()[:3]
    for role, spec in CFG['roles'].items():
        suffix = '.jsonl' if 'nbest' in spec else '.csv'
        for f in data.FOLDS:
            src = paths.reference_predictions_file(role, 'test', f, suffix)
            dest = paths.predictions_file('check', role, 'test', f, suffix)
            dest.parent.mkdir(parents=True, exist_ok=True)
            lines = src.read_text(encoding='utf-8').splitlines(keepends=True)
            if suffix == '.jsonl':
                keep = [ln for ln in lines if json.loads(ln)['ID'] in ids]
            else:
                keep = lines[:1] + [ln for ln in lines[1:] if ln.split(',', 1)[0] in ids]
            dest.write_text(''.join(keep), encoding='utf-8')
    answers = [r for r in read_csv(paths.REFERENCE / 'submission.csv') if r['ID'] in ids]
    (tmp_path / 'smoke').mkdir()
    (tmp_path / 'smoke' / 'NOT_A_SUBMISSION.csv').write_text(
        csv_text(('ID', 'Target'), [(r['ID'], r['Target']) for r in answers], crlf=True), encoding='utf-8')

    spot = spot_check('check', CFG, tmp_path)
    readings = 3 * len(CFG['roles']) * len(data.FOLDS)
    assert (spot['readings'], spot['identical_readings'], spot['answers'], spot['identical_answers']) == \
        (readings, readings, 3, 3)

    changed = paths.predictions_file('check', 'convnext_large', 'test', 2)
    rows = changed.read_text(encoding='utf-8').splitlines()
    rows[1] = rows[1].split(',', 1)[0] + ',a different reading'
    changed.write_text('\n'.join(rows) + '\n', encoding='utf-8')
    spot = spot_check('check', CFG, tmp_path)
    assert spot['identical_readings'] == readings - 1
    assert spot['differing_readings'] == [f'convnext_large/f2/{ids[0]}']


def test_spot_check_of_a_run_without_test_rows_says_so(tmp_path, monkeypatch, capsys):
    """Step 21 on a bounded run of held-out rows only: it read no test rows, so one plain line says there is
    nothing to compare (no "0 of 0" counts), and the check still passes."""
    import sys
    from common.io import sha256, write_csv, write_json
    from ensemble import check
    from ensemble.run import code_sha256
    monkeypatch.setenv('ROAD_RUN_DIR', str(tmp_path))
    monkeypatch.delenv('STEP_LOG_DIR', raising=False)
    monkeypatch.setattr(check, 'verify_current_readers', lambda *args: None)   # reader provenance: tested elsewhere
    held = tmp_path / 'smoke' / 'oof_ensemble.csv'
    write_csv(held, ('ID', 'Target'), [(k, 'text') for k in data.fold_ids(0)[:2]])
    write_json(tmp_path / 'ensemble' / 'stamp.json', dict(
        release='check', replay_reference=False, rows='oof', folds=[0], limit=2, code_sha256=code_sha256(),
        config_sha256=sha256(paths.CONFIGS / 'ensemble.yaml'), inputs={},
        outputs={'smoke/oof_ensemble.csv': sha256(held)}))
    monkeypatch.setattr(sys, 'argv', ['ensemble.check', '--release', 'check'])
    assert check.main() == 0
    printed = capsys.readouterr().out
    assert 'spot check: this run read no test rows; nothing to compare with the shipped predictions' in printed
    assert '0 of 0' not in printed
    assert read_json(tmp_path / 'check.json')['spot_check']['readings'] == 0
