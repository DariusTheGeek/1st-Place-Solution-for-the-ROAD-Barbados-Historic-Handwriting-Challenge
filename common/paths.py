"""Repository-relative locations. Nothing here depends on the machine the code runs on."""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / 'configs'


def data_config():
    return yaml.safe_load((CONFIGS / 'data.yaml').read_text(encoding='utf-8'))


def configured_path(name):
    return ROOT / data_config()[name]


def csv_path(part):
    return configured_path({'train': 'train_csv', 'test': 'test_csv', 'sample': 'sample_submission'}[part])


DATA = ROOT / data_config().get('directory', 'data')
IMAGES = ROOT / data_config()['images'].get('directory', 'data/images')
ARTIFACTS = ROOT / 'artifacts'
REFERENCE = ROOT / 'outputs' / 'reference'
RUNS = ROOT / 'outputs' / 'runs'
WEIGHTS = ROOT / 'weights'
UPSTREAM = WEIGHTS / 'upstream'
RELEASES = WEIGHTS / 'releases'


def run_dir(release):
    """Everything one release's run produces; never shared between releases.

    ROAD_RUN_DIR, when set, redirects all run outputs (run_inference.sh uses it so that a
    bounded --limit run never mixes partial files into the release's full run folder).
    """
    if not release or '/' in release or release.startswith('.'):
        raise ValueError(f'invalid release name: {release!r}')
    override = os.environ.get('ROAD_RUN_DIR')
    return Path(override).resolve() if override else RUNS / release


def release_dir(release):
    return RELEASES / release


def predictions_file(release, role, part, fold, suffix='.csv'):
    """outputs/runs/<release>/predictions/<role>/<part>/f<k>.csv (or .jsonl for n-best readers)."""
    if part not in ('test', 'oof'):
        raise ValueError(part)
    return run_dir(release) / 'predictions' / role / part / f'f{fold}{suffix}'


def reference_predictions_file(role, part, fold, suffix='.csv'):
    """outputs/reference/predictions/<part>/<role>/f<k>.csv (or .jsonl): the saved reference predictions."""
    if part not in ('test', 'oof'):
        raise ValueError(part)
    return REFERENCE / 'predictions' / part / role / f'f{fold}{suffix}'


def image_path(row_id):
    return IMAGES / f'{row_id}.jpg'
