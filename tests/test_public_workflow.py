"""Reference-free validation checks (`--no-reference`), using synthetic data only."""
import json
import sys

import pytest

from common import data, paths
from common.io import sha256, write_csv, write_json
from ensemble import check
from ensemble.run import code_sha256


def fixture_run(tmp_path, monkeypatch, records, *, limit=None, final=True):
    monkeypatch.setenv('ROAD_RUN_DIR', str(tmp_path))
    monkeypatch.delenv('STEP_LOG_DIR', raising=False)
    monkeypatch.setattr(paths, 'REFERENCE', tmp_path / 'absent-reference')
    monkeypatch.setattr(data, 'test_ids', lambda: ['a', 'b'])
    # These tests isolate schema/final-copy validation; reader provenance has separate integration tests.
    monkeypatch.setattr(check, 'verify_current_readers', lambda *args: None)
    name = 'smoke/NOT_A_SUBMISSION.csv' if limit else 'submission.csv'
    file = tmp_path / name
    write_csv(file, ('ID', 'Target'), records)
    final_file = tmp_path / 'final.csv'
    monkeypatch.setattr(check, 'FINAL', final_file)
    if final:
        final_file.write_bytes(file.read_bytes())
    stamp = dict(release='unit', code_sha256=code_sha256(), rows='test', limit=limit,
                 folds=list(data.FOLDS), inputs={}, outputs={name: sha256(file)},
                 config_sha256=sha256(paths.CONFIGS / 'ensemble.yaml'))
    write_json(tmp_path / 'ensemble/stamp.json', stamp)
    monkeypatch.setattr(sys, 'argv', ['check', '--release', 'unit', '--no-reference'])
    return file


@pytest.mark.parametrize('final,expected', [(True, 0), (False, 1)])
def test_public_check_requires_final_copy_without_any_reference(tmp_path, monkeypatch, final, expected):
    fixture_run(tmp_path, monkeypatch, [('a', 'one'), ('b', 'two')], final=final)
    assert check.main() == expected
    report = json.loads((tmp_path / 'check.json').read_text())
    assert report['reference_comparison'] is False
    assert report['passed'] == (expected == 0)


@pytest.mark.parametrize('records', [[('b', 'two'), ('a', 'one')], [('a', 'one'), ('a', 'two')],
                                     [('a', 'one')], [('a', ''), ('b', 'two')]])
def test_public_check_rejects_invalid_submission(tmp_path, monkeypatch, records):
    fixture_run(tmp_path, monkeypatch, records)
    with pytest.raises(ValueError):
        check.main()


def test_public_check_still_rejects_changed_outputs(tmp_path, monkeypatch):
    file = fixture_run(tmp_path, monkeypatch, [('a', 'one'), ('b', 'two')])
    file.write_text('ID,Target\na,changed\nb,two\n')
    with pytest.raises(SystemExit, match='changed since step 20'):
        check.main()


def test_public_bounded_check_needs_no_final_or_reference(tmp_path, monkeypatch):
    fixture_run(tmp_path, monkeypatch, [('a', 'one')], limit=1, final=False)
    assert check.main() == 0
    assert not check.FINAL.exists()


def test_public_heldout_check_scores_local_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(data, 'fold_ids', lambda f: ['b', 'a'])
    monkeypatch.setattr(data, 'train_rows', lambda: [('a', 'one'), ('b', 'two')])
    write_csv(tmp_path / 'smoke/oof_ensemble.csv', ('ID', 'Target'), [('b', 'two')])
    stamp = dict(rows='oof', folds=[0], limit=1, outputs={'smoke/oof_ensemble.csv': 'unused'})
    report = check.check_without_reference(tmp_path, stamp)
    assert report['oof']['scores']['exact_rows'] == 1


@pytest.mark.parametrize('flag', ['--strict-reference', '--replay-reference'])
def test_public_mode_cannot_disable_explicit_reference_requirements(monkeypatch, flag):
    monkeypatch.setattr(sys, 'argv', ['check', '--release', 'unit', '--no-reference', flag])
    with pytest.raises(SystemExit) as error:
        check.main()
    assert error.value.code == 2
