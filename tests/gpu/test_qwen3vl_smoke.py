"""GPU smoke for the Qwen3-VL readers: every staged fold of both roles, the first batch of four test rows each.

    PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 .venvs/qwen3vl/bin/python -m pytest -s tests/gpu/test_qwen3vl_smoke.py -m gpu

Each role runs ``python -m models.qwen3vl.predict --limit 4`` into a temporary run folder (ROAD_RUN_DIR), so the
release's own outputs are never touched. Four rows are exactly the first batch of a full run (same rows, same
padding), so their texts are the full run's. Checks: CSV header, rows and Test.csv order; the sidecar (smoke flag,
CSV SHA-256, views hash, timing, peak memory); a second run skips the verified output and ``--force`` redoes it.
For the release of the saved predictions (bundle-001), the texts of both roles must equal those in
``outputs/reference/predictions/test/``.

The nine-view role gets its windows as step 11 does: the release's step-02 test cut file (``cuts/test.jsonl`` and
its stamp) is copied into the temporary run folder and step 03's ``preprocessing.views.build`` writes
``views/test.jsonl`` there; when the release has no step-02 test cut file, the nine-view case is skipped.
A last case stops a strip run with SIGTERM during its decode pass and checks that the decode process ends with
it (exit code 143, run.json "interrupted", no output written).
ROAD_RELEASE selects the release (default bundle-001); ROAD_QWEN3VL_FOLDS limits the folds.
"""
import contextlib
import csv
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import pytest

torch = pytest.importorskip('torch')
if importlib.util.find_spec('unsloth') is None:
    pytest.skip('needs the qwen3vl stack (.venvs/qwen3vl)', allow_module_level=True)
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')]

RELEASE = os.environ.get('ROAD_RELEASE', 'bundle-001')
REFERENCE_RELEASE = 'bundle-001'      # the release whose test predictions are saved in outputs/reference/
LIMIT = 4                             # one full batch of 4: the same batch as in a full run


def _paths():
    from common import paths
    return paths


@contextlib.contextmanager
def _run_folder(run_dir):
    """ROAD_RUN_DIR set to ``run_dir`` for code that runs in this process."""
    previous = os.environ.get('ROAD_RUN_DIR')
    os.environ['ROAD_RUN_DIR'] = str(run_dir)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop('ROAD_RUN_DIR', None)
        else:
            os.environ['ROAD_RUN_DIR'] = previous


def _folds(role):
    paths = _paths()
    wanted = os.environ.get('ROAD_QWEN3VL_FOLDS')
    folds = [k for k in range(5) if (paths.release_dir(RELEASE) / role / f'f{k}' / 'adapter_model.safetensors').is_file()]
    if wanted:
        folds = [k for k in folds if str(k) in wanted.split(',')]
    if not folds:
        pytest.skip(f'no staged {role} package in release {RELEASE}')
    return folds


def _stage_windows(role, run_dir):
    """Nine views only: step 02's stamped test cut file of the release, copied into the run folder, and step 03's
    views built from it there (the reader accepts no other window source)."""
    if role != 'qwen3vl_nine':
        return None
    paths = _paths()
    source = paths.RUNS / RELEASE / 'cuts'
    if not ((source / 'test.jsonl').is_file() and (source / 'test.json').is_file()):
        pytest.skip(f'the nine-view role needs the step-02 test cut file of release {RELEASE} '
                    f'(outputs/runs/{RELEASE}/cuts/test.jsonl and its stamp: scripts/02_cuts.sh --rows test)')
    target = run_dir / 'cuts'
    target.mkdir(parents=True, exist_ok=True)
    for name in ('test.jsonl', 'test.json'):
        shutil.copyfile(source / name, target / name)
    from preprocessing import views
    with _run_folder(run_dir):
        stamp, built = views.build(RELEASE, 'test')
    assert built and stamp['rows'] >= LIMIT
    return stamp


def _run(role, folds, run_dir, extra=()):
    paths = _paths()
    env = {**os.environ, 'ROAD_RUN_DIR': str(run_dir), 'PYTHONPATH': str(paths.ROOT), 'PYTHONHASHSEED': '0'}
    argv = [sys.executable, '-m', 'models.qwen3vl.predict', '--role', role, '--release', RELEASE,
            '--folds', ','.join(map(str, folds)), '--rows', 'test', '--limit', str(LIMIT), *extra]
    done = subprocess.run(argv, cwd=paths.ROOT, env=env, capture_output=True, text=True, timeout=7200)
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-4000:]
    return done.stdout


@pytest.mark.parametrize('role', ['qwen3vl_strip', 'qwen3vl_nine'])
def test_first_batch_per_fold(role, tmp_path):
    paths = _paths()
    from common.data import test_ids
    from common.io import sha256
    folds = _folds(role)
    run_dir = tmp_path / 'run'
    views_stamp = _stage_windows(role, run_dir)
    _run(role, folds, run_dir)
    expected = test_ids()[:LIMIT]
    summary = []
    for k in folds:
        out = run_dir / 'predictions' / role / 'test' / f'f{k}.csv'
        with out.open(newline='', encoding='utf-8') as f:
            rows = list(csv.reader(f))
        assert rows[0] == ['ID', 'text'] and [r[0] for r in rows[1:]] == expected
        side = json.loads(out.with_suffix('.json').read_text())
        assert side['smoke'] and side['limit'] == LIMIT and side['rows'] == LIMIT and side['complete']
        assert not side['partial'] and side['csv_sha256'] == sha256(out)
        assert side['fold'] == k and side['release'] == RELEASE and side['part'] == 'test'
        assert isinstance(side['no_answer'], list) and side['peak_gpu_bytes'] > 0
        if views_stamp is not None:
            assert side['views_sha256'] == views_stamp['jsonl_sha256']
        else:
            assert side['views_sha256'] is None
        texts = [r[1] for r in rows[1:]]
        if RELEASE == REFERENCE_RELEASE:
            with paths.reference_predictions_file(role, 'test', k).open(newline='', encoding='utf-8') as f:
                saved = {r['ID']: r['text'] for r in csv.DictReader(f)}
            assert texts == [saved[i] for i in expected], f'{role} f{k}: texts differ from outputs/reference'
        t = side['timing']['beam']
        summary.append(f"{role} f{k}: load {t['load_s']} s, {t['per_row_s']} s/row, peak "
                       f"{side['peak_gpu_bytes'] / 2**30:.2f} GiB, texts {texts}")
    print('\n' + '\n'.join(summary))
    if RELEASE == REFERENCE_RELEASE:
        print(f'{role}: the texts of {len(folds)} folds x {LIMIT} rows equal outputs/reference/predictions/test/')
    again = _run(role, folds[:1], run_dir)
    assert 'already verified, skipped' in again
    forced = _run(role, folds[:1], run_dir, ['--force'])
    assert 'already verified' not in forced and f'{role} f{folds[0]} test' in forced


def _processes_with(fragment):
    """PIDs whose command line contains ``fragment`` (Linux /proc)."""
    found = []
    for entry in os.listdir('/proc'):
        if not entry.isdigit():
            continue
        try:
            with open(f'/proc/{entry}/cmdline', 'rb') as f:
                command = f.read().replace(b'\0', b' ').decode('utf-8', 'replace')
        except OSError:
            continue
        if fragment in command:
            found.append(int(entry))
    return found


def test_stop_ends_the_decode_process(tmp_path):
    """SIGTERM to the step while a decode pass runs: the pass is stopped too, run.json records the interruption
    and no output is written."""
    paths = _paths()
    role, fold = 'qwen3vl_strip', _folds('qwen3vl_strip')[0]
    run_dir = tmp_path / 'run'
    env = {**os.environ, 'ROAD_RUN_DIR': str(run_dir), 'PYTHONPATH': str(paths.ROOT), 'PYTHONHASHSEED': '0'}
    env.pop('STEP_LOG_DIR', None)
    env.pop('STEP_ATTEMPT', None)
    argv = [sys.executable, '-m', 'models.qwen3vl.predict', '--role', role, '--release', RELEASE, '--folds', str(fold),
            '--rows', 'test', '--limit', str(LIMIT)]
    spec = str(run_dir / 'work' / role / 'test' / f'f{fold}' / 'beam.job.json')
    with open(tmp_path / 'step.log', 'w') as log:
        step = subprocess.Popen(argv, cwd=paths.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline and step.poll() is None and not _processes_with(spec):
            time.sleep(0.5)
        workers = _processes_with(spec)
        assert step.poll() is None and workers, (tmp_path / 'step.log').read_text()[-3000:]
        step.send_signal(signal.SIGTERM)
        step.wait(timeout=300)
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline and _processes_with(spec):
        time.sleep(0.5)
    text = (tmp_path / 'step.log').read_text()
    assert step.returncode == 143, text[-3000:]
    assert not _processes_with(spec), 'a decode process outlived its step'
    assert json.loads((run_dir / 'logs' / '10_qwen3vl_strip' / 'run.json').read_text())['status'] == 'interrupted'
    assert not (run_dir / 'predictions' / role / 'test' / f'f{fold}.csv').exists()
    print(f'\n{role} f{fold}: step stopped during its beam pass; decode process {workers} ended with it')
