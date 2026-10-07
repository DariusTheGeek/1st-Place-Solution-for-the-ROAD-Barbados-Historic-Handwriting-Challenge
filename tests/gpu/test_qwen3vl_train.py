"""Bounded GPU training tests for the Qwen3-VL readers (fresh adapters on the pinned base; never a full run).

    flock -w 43200 outputs/runs/.gpu0.lock env CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. PYTHONHASHSEED=0 \
        .venvs/qwen3vl/bin/python -m pytest -s tests/gpu/test_qwen3vl_train.py -m gpu

Per role, fold 0, each run in its own temporary run folder (ROAD_RUN_DIR). Training inputs come from the release's
run folder by name: the crop bank (--crops-from: crops/f0.jsonl) and, for the nine-view role, the aligner output
(--align-from: align/oof.jsonl). The nine-view held-out decode gets its windows as in a real run: the release's
step-02 held-out cut file (cuts/oof.jsonl and its stamp) is copied into each temporary run folder and step 03's
preprocessing.views.build writes views/oof.jsonl there.
  1. Straight run, --max-steps 4 --check-frozen --eval-limit 2: four updates from the base (the warm-up gives
     the first update learning rate 0); finite losses; every vision and language LoRA tensor changes and every
     merger moves; every frozen base tensor is unchanged; endpoint/ is written in the package format, passes the
     inference loader's checks and reloads with every adapter tensor equal to the trained one and bit-identical
     logits (both probes with torch.compile set to eager); the first two held-out rows are decoded
     from endpoint/ by models/qwen3vl/predict.py.
  2. A run ended early, then extended: --max-steps 1 ends a run at update 1 (endpoint written); --resume
     --max-steps 4 --stop-after 2 continues it under the same config and pauses at checkpoint-2; a --resume run
     gets SIGTERM during update 3, finishes that update, writes checkpoint-3 and exits with code 75 (run.json
     "interrupted"); a second --resume finishes update 4. The same four updates follow as in the straight run:
     identical losses, gradient norms, learning rates and example batches, identical consumed-batch log,
     identical checkpoint-4 adapter bytes, optimizer, schedule and RNG states, identical endpoint and held-out
     texts. A --resume with a smaller --max-steps than the newest checkpoint is then refused.
  3. Refusals before any model is loaded: the nine-view trainer without held-out windows in its run folder, the
     strip trainer given --align-from.
The temporary folders (checkpoints included) are deleted at the end unless ROAD_QWEN3VL_KEEP=1. ROAD_RELEASE
selects the release of the input folders (default bundle-001); ROAD_QWEN3VL_TRAIN_ROLES limits the roles.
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
ROLES = [r for r in ('qwen3vl_strip', 'qwen3vl_nine')
         if r in os.environ.get('ROAD_QWEN3VL_TRAIN_ROLES', 'qwen3vl_strip,qwen3vl_nine').split(',')]
UPDATE_KEYS = ('step', 'loss', 'gradient_norm', 'learning_rates', 'examples', 'examples_sha256')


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


def _inputs(role):
    """The training input flags (release names); skips when the release lacks those inputs."""
    source = _paths().RUNS / RELEASE
    needs = ['crops/f0.jsonl', 'crops/f0.json'] + (['align/oof.jsonl', 'align/oof.json'] if role == 'qwen3vl_nine' else [])
    for need in needs:
        if not (source / need).is_file():
            pytest.skip(f'training inputs missing: outputs/runs/{RELEASE}/{need} (scripts/train/align.sh, '
                        'scripts/train/crops.sh)')
    return ['--crops-from', RELEASE] + (['--align-from', RELEASE] if role == 'qwen3vl_nine' else [])


def _stage_heldout_windows(role, run_dir):
    """Nine views only: step 02's stamped held-out cut file of the release, copied into the run folder, and step
    03's views built from it there (the trainer's held-out decode accepts no other window source)."""
    if role != 'qwen3vl_nine':
        return None
    source = _paths().RUNS / RELEASE / 'cuts'
    if not ((source / 'oof.jsonl').is_file() and (source / 'oof.json').is_file()):
        pytest.skip(f'the nine-view held-out decode needs the step-02 held-out cut file of release {RELEASE} '
                    f'(outputs/runs/{RELEASE}/cuts/oof.jsonl and its stamp: scripts/02_cuts.sh --rows oof)')
    target = run_dir / 'cuts'
    target.mkdir(parents=True, exist_ok=True)
    for name in ('oof.jsonl', 'oof.json'):
        shutil.copyfile(source / name, target / name)
    from preprocessing import views
    with _run_folder(run_dir):
        stamp, built = views.build(RELEASE, 'oof')
    assert built and stamp['rows'] > 0
    return stamp


def _command(role, run_dir, inputs, extra):
    paths = _paths()
    env = {**os.environ, 'ROAD_RUN_DIR': str(run_dir), 'PYTHONPATH': str(paths.ROOT), 'PYTHONHASHSEED': '0',
           'PYTHONUNBUFFERED': '1'}
    env.pop('STEP_LOG_DIR', None)
    env.pop('STEP_ATTEMPT', None)
    argv = [sys.executable, '-u', '-m', 'models.qwen3vl.train', '--role', role, '--release', RELEASE, '--fold', '0',
            *inputs, *extra]
    return argv, env


def _attempt(role, run_dir, inputs, *extra, timeout=7200):
    argv, env = _command(role, run_dir, inputs, list(extra))
    return subprocess.run(argv, cwd=_paths().ROOT, env=env, capture_output=True, text=True, timeout=timeout)


def _train(role, run_dir, inputs, *extra):
    done = _attempt(role, run_dir, inputs, *extra)
    assert done.returncode == 0, done.stdout[-5000:] + done.stderr[-5000:]
    return done.stdout


def _read(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def _lines(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def _csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return [(r['ID'], r['text']) for r in csv.DictReader(f)]


def _checkpoints(train_dir):
    return sorted(p.name for p in (train_dir / 'checkpoints').glob('checkpoint-*'))


def _same(a, b):
    import numpy as np
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


@pytest.mark.parametrize('role', ROLES)
def test_bounded_training(role, tmp_path):
    name = f'{role}_f0'
    inputs = _inputs(role)
    straight, interrupted = tmp_path / 'straight', tmp_path / 'interrupted'
    try:
        views_stamp = None
        for folder in (straight, interrupted):
            views_stamp = _stage_heldout_windows(role, folder)

        # 1. straight run
        out = _train(role, straight, inputs, '--max-steps', '4', '--check-frozen', '--eval-limit', '2')
        a = straight / 'train' / name
        summary = _read(a / 'summary.json')
        assert summary['status'] == 'stopped' and summary['step'] == 4 and summary['resumed'] is None, out[-3000:]
        assert summary['frozen']['unchanged'] and summary['frozen']['tensors'] > 0
        changed = summary['trainable_changed']
        for part in ('visual_lora', 'language_lora'):
            assert changed[part]['changed'] == changed[part]['total'] > 0, changed
        assert changed['full_modules']['changed'] > 0, changed
        health = summary['health']
        assert health['passed'] and health['full_modules_moved'] and health['lora_b_moved'] == health['lora_b_total']
        assert set(health['gradient_regions']) == {'visual_lora', 'language_lora', 'full_modules'}
        updates = _lines(a / 'telemetry.jsonl')
        assert [u['step'] for u in updates] == [1, 2, 3, 4]
        assert all(u['loss'] == u['loss'] and u['loss'] > 0 for u in updates)
        assert all(v == 0.0 for v in updates[0]['learning_rates'].values())
        assert all(v > 0 for v in updates[1]['learning_rates'].values())
        endpoint = summary['endpoint']
        assert endpoint['reload_identical'] is True and endpoint['tensors_identical'] is True and endpoint['tensors'] == 744
        assert sorted(os.listdir(a / 'endpoint')) == ['README.md', 'adapter_config.json', 'adapter_model.safetensors']
        cfg = _read(a / 'endpoint' / 'adapter_config.json')
        assert cfg['base_model_name_or_path'] == 'unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit' and cfg['r'] == 32
        held = _csv(a / 'heldout' / 'f0.csv')
        assert len(held) == 2 and summary['heldout']['rows'] == 2
        side = _read(a / 'heldout' / 'f0.json')
        assert side['smoke'] and side['complete'] and side['part'] == 'oof' and side['fold'] == 0
        if views_stamp is not None:
            assert side['views_sha256'] == views_stamp['jsonl_sha256']
        assert not (a / 'cache').exists()
        print(f"\n{role}: losses {[round(u['loss'], 4) for u in updates]}, held-out {held}, "
              f"score {summary['heldout']['score']}, train seconds {summary['seconds']}, "
              f"peak {summary['peak_gpu_bytes'] / 2**30:.1f} GiB")

        # 2. a run ended at update 1 by --max-steps, extended with --resume: paused at checkpoint-2, stopped on
        #    request during update 3 (checkpoint-3 written after it), then resumed to the end of update 4
        _train(role, interrupted, inputs, '--max-steps', '1', '--no-eval')
        b = interrupted / 'train' / name
        first = _read(b / 'summary.json')
        assert first['status'] == 'stopped' and first['step'] == 1 and first['limit'] == 1
        assert first['endpoint']['reload_identical'] is True and 'heldout' not in first
        assert _checkpoints(b) == ['checkpoint-1']
        config = _read(b / 'config.json')
        assert 'limit' not in config['schedule']
        _train(role, interrupted, inputs, '--max-steps', '4', '--stop-after', '2', '--resume', '--no-eval')
        paused = _read(b / 'summary.json')
        assert paused['status'] == 'paused' and paused['step'] == 2
        assert paused['resumed'] == {'checkpoint': 'checkpoint-1', 'step': 1}
        assert _read(b / 'config.json') == config
        assert _checkpoints(b) == ['checkpoint-1', 'checkpoint-2']
        argv, env = _command(role, interrupted, inputs, ['--max-steps', '4', '--resume', '--eval-limit', '2'])
        log = open(tmp_path / 'stopped.log', 'w')
        proc = subprocess.Popen(argv, cwd=_paths().ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        # The resumed run rewrites consumption.jsonl from checkpoint-2 (4 batches); a 5th line means the first of
        # update 3's two batches is done and the update itself is not: request the stop there.
        deadline, started_resume = time.monotonic() + 1800, False
        while time.monotonic() < deadline and proc.poll() is None:
            started_resume = started_resume or 'resuming at update 2' in (tmp_path / 'stopped.log').read_text()
            if started_resume and (b / 'consumption.jsonl').is_file() and len(_lines(b / 'consumption.jsonl')) == 5:
                break
            time.sleep(0.2)
        assert proc.poll() is None, (tmp_path / 'stopped.log').read_text()[-3000:]
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=900)
        log.close()
        text = (tmp_path / 'stopped.log').read_text()
        assert proc.returncode == 75, text[-3000:]
        assert 'stopped on request after update 3' in text, text[-3000:]
        assert _read(interrupted / 'logs' / f'train_{name}' / 'run.json')['status'] == 'interrupted'
        stopped = _read(b / 'summary.json')
        assert stopped['status'] == 'interrupted' and stopped['step'] == 3
        assert _checkpoints(b) == ['checkpoint-2', 'checkpoint-3'], 'the stop did not come after update 3'
        assert len(_lines(b / 'telemetry.jsonl')) == 3 and len(_lines(b / 'consumption.jsonl')) == 6
        _train(role, interrupted, inputs, '--max-steps', '4', '--resume', '--eval-limit', '2')
        resumed = _read(b / 'summary.json')
        assert resumed['status'] == 'stopped' and resumed['resumed'] == {'checkpoint': 'checkpoint-3', 'step': 3}
        assert _read(b / 'config.json') == config
        updates_b = _lines(b / 'telemetry.jsonl')
        assert [{k: u[k] for k in UPDATE_KEYS} for u in updates_b] == [{k: u[k] for k in UPDATE_KEYS} for u in updates]
        assert _lines(a / 'consumption.jsonl') == _lines(b / 'consumption.jsonl')
        ca, cb = a / 'checkpoints' / 'checkpoint-4', b / 'checkpoints' / 'checkpoint-4'
        assert (ca / 'adapter_model.safetensors').read_bytes() == (cb / 'adapter_model.safetensors').read_bytes()
        for file in ('optimizer.pt', 'scheduler.pt', 'rng_state.pth'):
            sa = torch.load(ca / file, map_location='cpu', weights_only=False)
            sb = torch.load(cb / file, map_location='cpu', weights_only=False)
            assert _same(sa, sb), f'{file} differs between the straight and the resumed run'
        assert _read(ca / 'position.json') == _read(cb / 'position.json')
        assert (a / 'endpoint' / 'adapter_model.safetensors').read_bytes() == \
            (b / 'endpoint' / 'adapter_model.safetensors').read_bytes()
        assert _csv(b / 'heldout' / 'f0.csv') == held
        assert resumed['endpoint']['reload_identical'] is True
        print(f'{role}: a run ended at update 1, extended, paused, stopped on request and resumed equals the straight '
              f'run (4 updates, checkpoint-4, endpoint, held-out texts)')
        refused = _attempt(role, interrupted, inputs, '--max-steps', '3', '--resume', '--no-eval', timeout=1800)
        assert refused.returncode != 0 and 'lies beyond the requested end' in refused.stdout + refused.stderr, \
            refused.stdout[-3000:] + refused.stderr[-3000:]
        assert _checkpoints(b)[-1] == 'checkpoint-4'
    finally:
        if os.environ.get('ROAD_QWEN3VL_KEEP') != '1':
            shutil.rmtree(straight, ignore_errors=True)
            shutil.rmtree(interrupted, ignore_errors=True)


@pytest.mark.parametrize('role', ROLES)
def test_refused_before_loading(role, tmp_path):
    """Problems the trainer can see up front stop it at once, before any folder or model work."""
    inputs = _inputs(role)
    run_dir = tmp_path / 'run'
    started = time.monotonic()
    if role == 'qwen3vl_nine':
        done = _attempt(role, run_dir, inputs, '--max-steps', '1', '--eval-limit', '2', timeout=600)
        message = 'the held-out decode at the end needs the windows'
    else:
        done = _attempt(role, run_dir, inputs + ['--align-from', RELEASE], '--max-steps', '1', timeout=600)
        message = '--align-from applies to the nine-view role only'
    text = done.stdout + done.stderr
    assert done.returncode != 0 and message in text, text[-3000:]
    assert not (run_dir / 'train').exists() and 'Unsloth' not in text
    print(f'\n{role}: refused in {time.monotonic() - started:.1f} s: {text.strip().splitlines()[-1]}')
