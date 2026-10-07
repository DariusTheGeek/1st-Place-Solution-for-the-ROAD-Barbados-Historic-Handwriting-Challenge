"""Public-copy export and setup checks (scripts/export_public.py, scripts/setup_public.py), using synthetic
data only."""
import pytest

from common import data, paths
from common.io import sha256


@pytest.mark.parametrize('name', ['data/Train.csv', 'data/Test.csv', 'data/SampleSubmission.csv',
                                 'data/images/a.jpg', 'artifacts/lm/char6_all.arpa',
                                 'outputs/reference/submission.csv', 'outputs/submission/final_submission.csv',
                                 'assets/pipeline-overview.png', '.git/config', 'weights/model.safetensors'])
def test_public_export_excludes_competition_content(name):
    from scripts.export_public import public_file
    assert not public_file(name)


def test_public_export_keeps_code_and_reproduction_metadata():
    from scripts.export_public import public_file
    for name in ('models/qwen35/train.py', 'configs/kenlm.yaml', 'artifacts/folds/membership.csv',
                 'artifacts/images.sha256', 'data/SHA256SUMS', 'assets/scoreboard.png'):
        assert public_file(name)


def test_public_readme_matches_available_artifacts_and_commands():
    from scripts.export_public import public_readme
    text = public_readme((paths.ROOT / 'README.md').read_text())
    assert '**Shipped in this repository, no download:**' not in text
    assert '**Prepared locally:**' in text
    assert 'and every model\'s predictions for the test and' not in text
    assert 'Frozen predictions and the submitted answer are omitted' in text
    assert sum(line.startswith('| `--no-reference` |') for line in text.splitlines()) == 1   # one flag row
    import re
    examples = re.findall(r'`(bash run_inference\.sh[^`\n]*)`', text)
    assert any('--release my-test' in command for command in examples)
    assert any('--release my-run' in command for command in examples)
    for command in examples:
        if '--quick' not in command and '--strict-reference' not in command:
            assert command.split().count('--no-reference') == 1, command


def test_public_model_docs_explain_local_language_models_and_private_tests():
    from scripts.export_public import public_model_readme
    name = 'models/kenlm/README.md'
    original = (paths.ROOT / name).read_text()
    # Exercise the private-to-public replacement even when this test runs in an already public export.
    private_example = 'The six files ship in `artifacts/lm/`, where step 17 reads\nthem.'
    for text in (original, private_example):
        exported = public_model_readme(name, text)
        assert 'The six files ship' not in exported
        assert 'scripts.setup_public' in exported
        assert 'locally obtained official CSVs' in exported
    for family in ('kraken', 'lighton', 'qwen3vl'):
        name = f'models/{family}/README.md'
        exported = public_model_readme(name, (paths.ROOT / name).read_text())
        assert 'private handover artifacts omitted from this public export' in exported
        assert 'bash run_inference.sh --no-reference --limit 20' in exported
    kraken = public_model_readme('models/kraken/README.md', (paths.ROOT / 'models/kraken/README.md').read_text())
    assert 'with the shipped\nlanguage models' not in kraken


def test_public_setup_has_actionable_missing_data_error(tmp_path, monkeypatch):
    from scripts import setup_public
    monkeypatch.setattr(paths, 'ROOT', tmp_path)
    monkeypatch.setattr(paths, 'csv_path', lambda part: tmp_path / f'{part}.csv')
    with pytest.raises(SystemExit, match='Obtain the official files from the Zindi'):
        setup_public.main()


def test_public_setup_installs_verified_models_and_is_idempotent(tmp_path, monkeypatch):
    from scripts import setup_public
    import yaml
    for folder in ('configs', 'artifacts', 'outputs/runs'):
        (tmp_path / folder).mkdir(parents=True)
    for attr, folder in [('ROOT', ''), ('CONFIGS', 'configs'), ('ARTIFACTS', 'artifacts'), ('RUNS', 'outputs/runs')]:
        monkeypatch.setattr(paths, attr, tmp_path / folder)
    csv_file = tmp_path / 'synthetic.csv'
    csv_file.write_text('synthetic')
    monkeypatch.setattr(paths, 'csv_path', lambda part: csv_file)
    monkeypatch.setattr(data, 'verify_csvs', lambda: None)
    monkeypatch.setattr(data, 'folds', lambda: {})
    digest = sha256(csv_file)
    (paths.CONFIGS / 'kenlm.yaml').write_text(yaml.safe_dump({'models': {'char6_all': {'sha256': digest}}}))
    calls = []
    def build(command, **kwargs):
        calls.append(command)
        out = paths.RUNS / 'public-setup/lm'
        out.mkdir(parents=True)
        (out / 'char6_all.arpa').write_bytes(csv_file.read_bytes())
    monkeypatch.setattr(setup_public.subprocess, 'run', build)
    setup_public.main()
    setup_public.main()
    assert len(calls) == 1 and calls[0][2] == 'models.kenlm.build'
    assert sha256(paths.ARTIFACTS / 'lm/char6_all.arpa') == digest
