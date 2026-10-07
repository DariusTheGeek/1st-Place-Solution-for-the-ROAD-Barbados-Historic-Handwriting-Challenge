"""GPU bounded training tests for the LightOnOCR-2 readers (fold 0, both roles), from the public base.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venvs/lighton/bin/python -m pytest tests/gpu/test_lighton_train.py -m gpu -s

Per role, in a temporary run folder on the repository disk (outputs/runs/<release>-lighton-train-test/<role>/;
the release's crop bank, alignment and step-02 cuts are copied in and re-verified by their loaders):
  1. reference run, 3 updates (--max-steps 3 --eval-rows 2): finite losses; the first update has learning
     rate 0, the next ones do not and change the vision encoder, projection and language model; checkpoint
     at update 3; export in the inference package format; the inference loader reloads it (file hashes and
     loaded-state digest) and reproduces the in-memory model exactly on two held-out rows (decoded text, raw
     text, token counts, teacher-forced losses).
  2. interrupted run, same command: SIGTERM once update 1 is logged (normally while update 2 runs) -> the
     update in progress finishes, its checkpoint is written and verified, exit code 75; then --resume in a
     fresh process -> the remaining updates to 3, export, evaluation.
  3. the resumed run equals the reference bit for bit: model, optimizer, schedule, RNG, position, loss trace
     and the rows of every update; same endpoint state digest and held-out texts.
  4. two test rows decoded from the saved endpoint through the inference loader (model.Reader).
The stopped run's step log (run.json) must not record it as completed. A first, short test removes the
held-out cut file from a nine-view run folder and checks that the trainer stops before loading the model.
Afterwards only report.json and logs/ are kept in the test folder (checkpoints and endpoints are deleted)
unless ROAD_LIGHTON_KEEP_TRAIN_TEST=1. ROAD_RELEASE selects the release (default bundle-001). Outside the
lighton stack (install/locks/lighton.lock) the module is skipped.
"""
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

import pytest

torch = pytest.importorskip('torch')
READER_PACKAGES = ('torch', 'torchvision', 'transformers', 'tokenizers', 'safetensors', 'pillow', 'numpy')


def _stack_mismatch():
    """Reader packages whose installed version differs from install/locks/lighton.lock (none in that stack)."""
    from importlib.metadata import PackageNotFoundError, version
    lock = (Path(__file__).resolve().parents[2] / 'install' / 'locks' / 'lighton.lock').read_text(encoding='utf-8')
    pins = dict(re.findall(r'^([A-Za-z0-9_.-]+)==([^\s\\]+)', lock, flags=re.M))
    out = []
    for name in READER_PACKAGES:
        try:
            found = version(name)
        except PackageNotFoundError:
            found = None
        if found != pins.get(name):
            out.append(f'{name} {found} (lock {pins.get(name)})')
    return out


MISMATCH = _stack_mismatch()
pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(bool(MISMATCH), reason=f'needs the lighton stack: {", ".join(MISMATCH)}'),
              pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')]

RELEASE = os.environ.get('ROAD_RELEASE', 'bundle-001')
INPUTS = ('crops/f0.jsonl', 'crops/f0.json', 'align/oof.jsonl', 'align/oof.json', 'cuts/oof.jsonl', 'cuts/oof.json',
          'cuts/test.jsonl', 'cuts/test.json')


def _paths():
    from common import paths
    return paths


def _prepare(folder):
    paths = _paths()
    source = paths.RUNS / RELEASE
    missing = [n for n in INPUTS if not (source / n).is_file()]
    if missing:
        pytest.skip(f'release run folder lacks {missing}: run steps 02, train/align and train/crops first')
    if folder.exists():
        shutil.rmtree(folder)
    for name in INPUTS:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, folder / name)


def _env(folder):
    """The run folder's own step logs (logs/train_<role>_f0/run.json): no inherited step-log redirection."""
    paths = _paths()
    env = {k: v for k, v in os.environ.items() if k not in ('STEP_LOG_DIR', 'STEP_ATTEMPT')}
    env.update({'ROAD_RUN_DIR': str(folder), 'PYTHONPATH': str(paths.ROOT), 'HF_HUB_OFFLINE': '1',
                'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'NVIDIA_TF32_OVERRIDE': '0', 'TOKENIZERS_PARALLELISM': 'false'})
    return env


def _argv(role, *extra):
    return [sys.executable, '-u', '-m', 'models.lighton.train', '--role', role, '--release', RELEASE, '--fold', '0',
            '--max-steps', '3', '--eval-rows', '2', *extra]


def _log(folder, name):
    path = folder.parent / 'logs' / f'{folder.name}-{name}.log'
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _run(role, folder, name, *extra):
    """Run one training process; stdout and stderr go to <test folder>/logs/<run>-<name>.log."""
    log = _log(folder, name)
    with open(log, 'w') as stream:
        code = subprocess.run(_argv(role, *extra), cwd=_paths().ROOT, env=_env(folder), stdout=stream,
                              stderr=subprocess.STDOUT, timeout=7200).returncode
    text = log.read_text()
    assert code == 0, text[-4000:]
    return text


def _telemetry(train_dir):
    path = train_dir / 'telemetry.jsonl'
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _tensor(path, name):
    from safetensors import safe_open
    with safe_open(str(path), framework='pt') as f:
        return f.get_tensor(name).float()


def _changed_components(start_dir, endpoint_dir):
    """For one tensor per component: does the endpoint differ from the public base?"""
    index = json.loads((endpoint_dir / 'model.safetensors.index.json').read_text())['weight_map']
    picks = {}
    for name in sorted(index):
        part = ('vision' if '.vision_encoder.' in name else 'projection' if '.vision_projection.' in name
                else 'language' if '.language_model.' in name else None)
        if part and part not in picks and name.endswith('weight'):
            picks[part] = name
    out = {}
    for part, name in picks.items():
        base = _tensor(start_dir / 'model.safetensors', name)
        trained = _tensor(endpoint_dir / index[name], name)
        out[part] = dict(tensor=name, changed=not torch.equal(base, trained),
                         max_abs_change=float((trained - base).abs().max()))
    return out


def test_nine_view_stops_early_without_heldout_cuts():
    """The held-out decode at the end needs step 02's cut file: without it the nine-view trainer stops before it
    loads the model, writes nothing into its training folder, and its step log records the failure."""
    paths = _paths()
    from common.io import read_json
    folder = paths.RUNS / f'{RELEASE}-lighton-train-test' / 'lighton_nine' / 'no-heldout-cuts'
    _prepare(folder)
    for name in ('cuts/oof.jsonl', 'cuts/oof.json'):
        (folder / name).unlink()
    log = _log(folder, 'run')
    started = time.monotonic()
    with open(log, 'w') as stream:
        code = subprocess.run(_argv('lighton_nine'), cwd=paths.ROOT, env=_env(folder), stdout=stream,
                              stderr=subprocess.STDOUT, timeout=1800).returncode
    seconds = round(time.monotonic() - started, 1)
    text = log.read_text()
    assert code == 1 and "the held-out decode at the end needs step 02's word cuts" in text, text[-3000:]
    assert 'loaded in' not in text and not (folder / 'train').exists(), text[-3000:]
    step_log = read_json(folder / 'logs' / 'train_lighton_nine_f0' / 'run.json')
    assert step_log['status'] == 'failed' and 'needs step 02' in step_log['exit_reason'], step_log
    print(json.dumps(dict(test='nine-view without held-out cuts', exit_code=code, seconds=seconds)))
    shutil.rmtree(folder)


@pytest.mark.parametrize('role', ['lighton_strip', 'lighton_nine'])
def test_bounded_training(role):
    paths = _paths()
    from common.data import test_ids
    from common.io import read_json
    from models.lighton import model as M, predict as P
    top = paths.RUNS / f'{RELEASE}-lighton-train-test' / role
    a, b = top / 'reference', top / 'interrupted'
    for folder in (a, b):
        _prepare(folder)
    started = time.monotonic()
    # 1. reference run
    out_a = _run(role, a, 'run')
    train_a = a / 'train' / f'{role}_f0'
    sum_a = read_json(train_a / 'summary.json')
    tel_a = _telemetry(train_a)
    health = [read_json(p) for p in train_a.glob('health-*.json')]
    assert sum_a['status'] == 'stopped_at_max_steps' and sum_a['step'] == 3, out_a[-2000:]
    assert [t['step'] for t in tel_a] == [1, 2, 3]
    assert all(v == 0 for v in tel_a[0]['learning_rates']) and all(v > 0 for v in tel_a[1]['learning_rates'])
    assert health and all(h['status'] == 'PASS' and h['trainable_weights_changed'] for h in health)
    ev = sum_a['evaluation']
    assert ev['rows'] == 2 and ev['reload_decode_equal'] and ev['reload_loss_equal']
    endpoint_a = paths.ROOT / sum_a['endpoint']
    entry_a = read_json(endpoint_a / 'package.json')
    start_dir = paths.UPSTREAM / read_json(paths.ARTIFACTS / 'manifests' / 'parts' / f'{role}.json')['start']['name']
    changed = _changed_components(start_dir, endpoint_a)
    assert set(changed) == {'vision', 'projection', 'language'} and all(c['changed'] for c in changed.values()), changed
    staged = read_json(paths.ARTIFACTS / 'manifests' / 'parts' / f'{role}.json')['folds']['0']['files']
    assert sorted(entry_a['files']) == sorted(staged), 'the exported package does not have the inference file set'
    same_small_files = {n: entry_a['files'][n]['sha256'] == staged[n]['sha256'] for n in staged
                        if not n.endswith('.safetensors') and n != 'model.safetensors.index.json'}
    # 2. interrupted run: SIGTERM while update 2 runs, then --resume
    train_b = b / 'train' / f'{role}_f0'
    stop_log = _log(b, 'stopped')
    stream = open(stop_log, 'w')
    proc = subprocess.Popen(_argv(role), cwd=paths.ROOT, env=_env(b), stdout=stream, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + 3600
    while not _telemetry(train_b) and proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.5)
    assert proc.poll() is None, 'the run ended before it could be interrupted'
    time.sleep(2)  # update 1 is logged; let update 2 start, so the stop request arrives while it runs
    proc.send_signal(signal.SIGTERM)
    proc.wait(timeout=3600)
    stream.close()
    stopped_out = stop_log.read_text()
    assert proc.returncode == 75, stopped_out[-3000:]
    sum_stop = read_json(train_b / 'summary.json')
    stop = sum_stop['step']
    assert sum_stop['status'] == 'interrupted' and stop in (1, 2), stopped_out[-2000:]
    assert (train_b / f'checkpoint-{stop:08d}' / 'ready.json').is_file()
    log_stop = read_json(b / 'logs' / f'train_{role}_f0' / 'run.json')  # read before --resume replaces it
    assert log_stop['status'] == 'interrupted' and log_stop['exit_reason'] == 'SystemExit: 75', log_stop
    assert log_stop['metrics'].get('exit_code') == 75, log_stop
    out_b = _run(role, b, 'resumed', '--resume')
    assert f'resumed from checkpoint-{stop:08d}' in out_b, out_b[-2000:]
    sum_b = read_json(train_b / 'summary.json')
    tel_b = _telemetry(train_b)
    # 3. resumed run equals the reference
    assert sum_b['status'] == 'stopped_at_max_steps' and sum_b['step'] == 3
    assert sum_b['fingerprint'] == sum_a['fingerprint'], (sum_a['fingerprint'], sum_b['fingerprint'])
    assert [t['rows'] for t in tel_b] == [t['rows'] for t in tel_a]
    assert [t['loss'] for t in tel_b] == [t['loss'] for t in tel_a]
    entry_b = read_json(paths.ROOT / sum_b['endpoint'] / 'package.json')
    assert entry_b['state_sha256'] == entry_a['state_sha256'] and entry_b['tensor_sha256'] == entry_a['tensor_sha256']
    assert (train_b / 'heldout.csv').read_bytes() == (train_a / 'heldout.csv').read_bytes()
    # 4. two test rows from the saved endpoint through the inference loader
    recipe, _, _ = P.load_recipe(role)
    reader = M.Reader(endpoint_a, entry_a, recipe)
    view = P.ROLES[role]['view']
    windows = {}
    os.environ['ROAD_RUN_DIR'] = str(a)
    try:
        if view == 'nine':
            windows, _ = P.load_windows(RELEASE, 'test', smoke=False)
        texts = {}
        for row_id in list(test_ids())[:2]:
            out = reader.read(P.views_for(row_id, view, recipe, P.row_input(view, row_id, windows)))
            texts[row_id] = out['text']
            assert isinstance(out['text'], str)
    finally:
        os.environ.pop('ROAD_RUN_DIR', None)
    del reader
    torch.cuda.empty_cache()
    report = dict(role=role, release=RELEASE, seconds=round(time.monotonic() - started, 1),
                  reference=dict(summary=sum_a, telemetry=tel_a, health=health, package=entry_a,
                                 heldout=read_json(train_a / 'heldout.json')),
                  interrupted=dict(summary=sum_stop, stopped_after_update=stop, step_log=log_stop),
                  resumed=dict(summary=sum_b, telemetry=tel_b, package_state_sha256=entry_b['state_sha256']),
                  components_changed=changed, small_files_equal_to_staged_package=same_small_files,
                  test_rows_from_endpoint=texts)
    (top / 'report.json').write_text(json.dumps(report, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps(dict(role=role, fingerprint_equal=True, components_changed=changed,
                          small_files_equal_to_staged_package=same_small_files, test_rows=texts,
                          losses=[t['loss'] for t in tel_a], seconds=report['seconds']), ensure_ascii=False))
    if os.environ.get('ROAD_LIGHTON_KEEP_TRAIN_TEST') != '1':
        for folder in (a, b):
            shutil.rmtree(folder)
