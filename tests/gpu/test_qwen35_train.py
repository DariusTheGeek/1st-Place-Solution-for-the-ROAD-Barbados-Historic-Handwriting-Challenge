"""Bounded GPU training tests for the Qwen3.5-9B readers (fresh adapters on the pinned base; never a full run).

    flock -w 14400 outputs/runs/.gpu0.lock env CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. PYTHONHASHSEED=20260811 \
        OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 .venvs/qwen35/bin/python -m pytest tests/gpu/test_qwen35_train.py -m gpu

Per role, fold 0, each run in its own temporary run folder (ROAD_RUN_DIR):
  1. straight run, --max-steps 3 --check-frozen --eval-limit 2: three updates from the base (the warmup gives the
     first update learning rate 0); finite losses; the vision LoRA, language LoRA and merger tensors change; every
     frozen base tensor is unchanged; endpoint/ is written in the package format and reloaded through the inference
     loader with bit-identical logits; the first two held-out rows are decoded from endpoint/ by models.qwen35.predict
     into the run's heldout/ folder (sidecar marked development). The run folder's predictions/ is never written.
  2. interrupted run, --max-steps 3 --eval-limit 2: a SIGTERM during update 2 lets that update finish, writes
     checkpoint-2 and exits with code 75 (summary "interrupted", no endpoint); --resume makes update 3 and finishes.
     The same three updates follow as in the straight run: identical losses, gradient norms, learning rates and row
     batches, byte-identical checkpoint-3 files (weights, optimizer moments, schedule, RNG, cursor, history) and
     endpoint, identical held-out texts.
  3. a stop after the last checkpoint but before the end of the run (its state made by removing summary.json,
     endpoint/ and heldout/ and leaving a half-written endpoint staging folder): --resume makes no update and
     redoes the end from checkpoint-3, with the same endpoint bytes and held-out texts.
The nine-view case reads the word boundaries of its training rows from the release's aligner output
(--align-from <release>: outputs/runs/<release>/align/oof.jsonl) and gets the windows of its held-out rows exactly
as a pipeline run does: the release's stamped step-02 cut file (outputs/runs/<release>/cuts/oof.jsonl + oof.json)
is copied into each temporary run folder with the views step 03's code (preprocessing.views.build) builds from it.
Without these files it is skipped. The temporary folders (checkpoints included) are deleted at the end unless
ROAD_QWEN35_KEEP=1. ROAD_RELEASE selects the release (default bundle-001).
"""
import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import pytest

torch = pytest.importorskip('torch')
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')]

RELEASE = os.environ.get('ROAD_RELEASE', 'bundle-001')
ENV = {'PYTHONHASHSEED': '20260811', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'OMP_NUM_THREADS': '1',
       'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1', 'NVIDIA_TF32_OVERRIDE': '0',
       'TOKENIZERS_PARALLELISM': 'false', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
UPDATE_KEYS = ('step', 'loss', 'target_tokens', 'gradient_norm', 'learning_rates', 'consumed_ids_sha256', 'rows')


def _paths():
    from common import paths
    return paths


@contextlib.contextmanager
def _run_dir(path):
    """ROAD_RUN_DIR for shared code called inside this process."""
    previous = os.environ.get('ROAD_RUN_DIR')
    os.environ['ROAD_RUN_DIR'] = str(path)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop('ROAD_RUN_DIR', None)
        else:
            os.environ['ROAD_RUN_DIR'] = previous


@pytest.fixture(scope='module')
def windows_oof(tmp_path_factory):
    """A run folder holding the release's step-02 cut file of the held-out rows and the views step 03 builds."""
    source = _paths().RUNS / RELEASE / 'cuts'
    if not ((source / 'oof.jsonl').is_file() and (source / 'oof.json').is_file()):
        pytest.skip(f'the nine-view held-out decode needs the step-02 cut file of {RELEASE} '
                    f'(outputs/runs/{RELEASE}/cuts/oof.jsonl + oof.json): run scripts/02_cuts.sh --rows oof')
    folder = tmp_path_factory.mktemp('windows')
    (folder / 'cuts').mkdir()
    for name in ('oof.jsonl', 'oof.json'):
        shutil.copyfile(source / name, folder / 'cuts' / name)
    from preprocessing import views
    with _run_dir(folder):
        stamp, built = views.build(RELEASE, 'oof')
    assert built and stamp['limit'] is None
    return folder


def _inputs(role, run_dir, request):
    """Arguments and files for the nine-view windows: training rows from the release's aligner output (a release
    name), held-out rows from the views of the copied step-02 cut file."""
    run_dir.mkdir(parents=True, exist_ok=True)
    if role != 'qwen35_nine':
        return []
    align = _paths().RUNS / RELEASE / 'align'
    if not ((align / 'oof.jsonl').is_file() and (align / 'oof.json').is_file()):
        pytest.skip(f'nine-view training needs the aligner output of {RELEASE} (scripts/train/align.sh)')
    windows = request.getfixturevalue('windows_oof')
    for name in ('cuts', 'views'):
        shutil.copytree(windows / name, run_dir / name)
    return ['--align-from', RELEASE]


def _command(role, run_dir, inputs, extra):
    paths = _paths()
    env = {**os.environ, **ENV, 'ROAD_RUN_DIR': str(run_dir), 'PYTHONPATH': str(paths.ROOT)}
    argv = [sys.executable, '-u', '-m', 'models.qwen35.train', '--role', role, '--release', RELEASE, '--fold', '0',
            *inputs, *extra]
    return argv, env


def _train(role, run_dir, inputs, *extra):
    argv, env = _command(role, run_dir, inputs, extra)
    done = subprocess.run(argv, cwd=_paths().ROOT, env=env, capture_output=True, text=True, timeout=4 * 3600)
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-4000:]
    return done.stdout


def _telemetry(train_dir):
    path = train_dir / 'telemetry.jsonl'
    lines = []
    for text in (path.read_text().splitlines() if path.is_file() else []):
        try:
            lines.append(json.loads(text))
        except ValueError:   # a line still being written
            pass
    return lines


def _updates(train_dir):
    last = {}
    for line in _telemetry(train_dir):
        if 'loss' in line:
            last[line['step']] = {k: line[k] for k in UPDATE_KEYS}
    return [last[s] for s in sorted(last)]


def _read(path):
    return json.loads(path.read_text())


def _heldout_csv(train_dir, role):
    return train_dir / 'heldout' / 'predictions' / role / 'oof' / 'f0.csv'


@pytest.mark.parametrize('role', ['qwen35_strip', 'qwen35_nine'])
def test_bounded_training(role, tmp_path, request):
    paths = _paths()
    from common.data import fold_ids
    from common.io import read_csv, sha256
    straight, interrupted = tmp_path / 'straight', tmp_path / 'interrupted'
    name = f'{role}_f0'
    try:
        inputs = {folder: _inputs(role, folder, request) for folder in (straight, interrupted)}

        # 1. straight run
        _train(role, straight, inputs[straight], '--max-steps', '3', '--check-frozen', '--eval-limit', '2')
        a = straight / 'train' / name
        summary = _read(a / 'summary.json')
        assert summary['status'] == 'stopped' and summary['step'] == 3 and summary['horizon'] == 820
        assert summary['base_frozen']['unchanged'] is True
        assert summary['endpoint']['reload_identical'] is True
        health = summary['health']
        assert health['finite'] and health['nonzero_lr_updates'] == 2
        assert health['component_changed'] == {'language': True, 'merger': True, 'vision': True}
        ua = _updates(a)
        assert [u['step'] for u in ua] == [1, 2, 3] and ua[0]['learning_rates'] == [0.0, 0.0, 0.0]
        assert all(u['rows'] == 8 and u['loss'] > 0 for u in ua)
        descriptor = _read(a / 'endpoint' / 'adaptation.json')
        assert descriptor['weights']['tensors'] == 718 and descriptor['weights']['state_sha256'] == summary['endpoint']['state_sha256']
        assert sorted(p.name for p in (a / 'endpoint').iterdir()) == ['adaptation.json', 'adaptation.safetensors']
        held = read_csv(_heldout_csv(a, role))
        assert [r['ID'] for r in held] == fold_ids(0)[:2]
        side = _read(_heldout_csv(a, role).with_suffix('.json'))
        assert side['smoke'] is True and side['development'] is True
        assert side['csv_sha256'] == sha256(_heldout_csv(a, role))
        assert summary['heldout']['rows'] == 2 and summary['heldout']['csv_sha256'] == side['csv_sha256']
        assert not (straight / 'predictions').exists()          # the run folder's own predictions stay untouched
        print(f'{role}: losses {[round(u["loss"], 6) for u in ua]}, held-out {held}', flush=True)

        # 2. interrupted run: a SIGTERM during update 2, then --resume to the end
        b = interrupted / 'train' / name
        argv, env = _command(role, interrupted, inputs[interrupted], ['--max-steps', '3', '--eval-limit', '2'])
        log_path = tmp_path / 'interrupted.log'
        with open(log_path, 'w') as log:
            child = subprocess.Popen(argv, cwd=paths.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 1800
            while not any(line.get('step') == 1 and 'loss' in line for line in _telemetry(b)):
                assert child.poll() is None and time.monotonic() < deadline, log_path.read_text()[-4000:]
                time.sleep(0.2)
            child.send_signal(signal.SIGTERM)                   # update 1 is written: update 2 is running
            code = child.wait(timeout=1200)
        output = log_path.read_text()
        assert code == 75, output[-4000:]
        assert 'stop requested (SIGTERM); update 2 finished, writing checkpoint-2' in output
        stopped = _read(b / 'summary.json')
        assert stopped['status'] == 'interrupted' and stopped['step'] == 2
        assert sorted(p.name for p in b.glob('checkpoint-*')) == ['checkpoint-2']
        assert _read(b / 'checkpoint-2' / 'ready.json')['step'] == 2
        assert not (b / 'endpoint').exists() and not (b / 'heldout').exists()
        run = _read(interrupted / 'logs' / f'train_{name}' / 'run.json')
        assert run['status'] != 'completed' and '75' in run['exit_reason']
        _train(role, interrupted, inputs[interrupted], '--max-steps', '3', '--resume', '--eval-limit', '2')
        summary_b = _read(b / 'summary.json')
        assert summary_b['status'] == 'stopped' and summary_b['resumed']['checkpoint'] == 'checkpoint-2'
        assert _updates(b) == ua
        ready_a, ready_b = _read(a / 'checkpoint-3' / 'ready.json'), _read(b / 'checkpoint-3' / 'ready.json')
        assert ready_a['files'] == ready_b['files']
        assert summary_b['endpoint']['files'] == summary['endpoint']['files']
        assert read_csv(_heldout_csv(b, role)) == held

        # 3. stopped after checkpoint-3 but before the end of the run: --resume redoes the end only
        (b / 'summary.json').unlink()
        shutil.rmtree(b / 'endpoint')
        shutil.rmtree(b / 'heldout')
        (b / '.endpoint.staging').mkdir()
        (b / '.endpoint.staging' / 'adaptation.safetensors').write_bytes(b'half written')
        out = _train(role, interrupted, inputs[interrupted], '--max-steps', '3', '--resume', '--eval-limit', '2')
        assert 'checkpoint-3 is already at update 3; no update left' in out
        summary_c = _read(b / 'summary.json')
        assert summary_c['status'] == 'stopped' and summary_c['start_step'] == 3
        assert summary_c['resumed']['checkpoint'] == 'checkpoint-3'
        assert summary_c['endpoint']['files'] == summary['endpoint']['files']
        assert summary_c['endpoint']['reload_identical'] is True
        assert not (b / '.endpoint.staging').exists() and _updates(b) == ua
        assert read_csv(_heldout_csv(b, role)) == held and summary_c['heldout']['rows'] == 2
        assert not (interrupted / 'predictions').exists()
    finally:
        if os.environ.get('ROAD_QWEN35_KEEP') != '1':
            shutil.rmtree(tmp_path, ignore_errors=True)
