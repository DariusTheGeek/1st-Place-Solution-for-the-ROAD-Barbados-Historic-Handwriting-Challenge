"""GPU bounded training tests for the Kraken medium reader (fold 0), from the public base model.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venvs/kraken/bin/python -m pytest tests/gpu/test_kraken_train.py -m gpu -s

Two runs of fold 0 in a temporary folder, <ROAD_TEST_DIR>/<release>-kraken-train-test/{reference,pieces}/
(ROAD_TEST_DIR defaults to outputs/runs; the release's fold-0 crop bank is copied into each and
re-verified by its loader):
  reference  bash scripts/train/kraken_medium.sh --max-steps 5 --eval-rows 2: five uninterrupted updates.
  pieces     the same updates in pieces, each a fresh process: --max-steps 1 (a planned stop after one
             update) -> the update-1 endpoint removed (a stop after the last checkpoint, before the
             endpoint) and --resume --max-steps 1 (must redo only the end, the same files) -> once more
             (nothing to do) -> --resume --max-steps 5, sent SIGTERM once update 2 is logged (the update in
             progress finishes, a verified checkpoint is written, exit code 75) -> --resume --max-steps 5
             -> --resume --max-steps 3 (newest checkpoint beyond the stop, no endpoint there: must fail).
Checks:
  1. one update from the base (the pieces run's endpoint at update 1): finite loss, learning rate
     1/warm-up of the peak; weights of the backbone, neck and head changed; every batch-norm running
     mean, variance and counter equals the base's.
  2. save and reload: every endpoint is the inference package; the inference loader (model.Reader)
     reloads it, and its emissions on two held-out rows equal the in-memory model's (probe.npz) bit
     for bit; codec.json equals the checkpoint codec.
  3. interruption and resume: the pieces run ends equal to the reference bit for bit: model,
     optimizer, schedule position, random generators, the loss / gradient-norm / learning-rate trace
     and the rows of every update, and the endpoint file.
  4. two test rows read from the reference endpoint with the language-model beam (char6_all, top 25).
  5. a run stopped after its last checkpoint is finished by --resume with the endpoint files of the
     uninterrupted export, and the command never ends successfully without a verified endpoint.
Afterwards checkpoints/, endpoints/ and the copied crop banks are deleted (report.json, summaries,
telemetry, evaluation and logs stay) unless ROAD_KRAKEN_KEEP_TRAIN_TEST=1. ROAD_RELEASE selects the
release (default bundle-001).
"""
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('kraken')
pytest.importorskip('kenlm')

from common import data, paths  # noqa: E402

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')]
RELEASE = os.environ.get('ROAD_RELEASE', 'bundle-001')
FOLD, UPDATES = 0, 5
ROOT = Path(os.environ.get('ROAD_TEST_DIR') or paths.RUNS) / f'{RELEASE}-kraken-train-test'
TRAIN = f'train/kraken_medium_f{FOLD}'
REPORT = {}


def _gpu():
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible or ',' in visible:
        pytest.skip('set CUDA_VISIBLE_DEVICES to exactly one physical GPU')
    return visible


def _env(run):
    return {**os.environ, 'ROAD_RUN_DIR': str(run), 'PYTHONPATH': str(paths.ROOT),
            'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'NVIDIA_TF32_OVERRIDE': '0', 'PYTHONUNBUFFERED': '1'}


def _prepare(run):
    source = paths.RUNS / RELEASE / 'crops'
    names = (f'f{FOLD}.jsonl', f'f{FOLD}.json')
    if not all((source / n).is_file() for n in names):
        pytest.skip(f'{source} lacks the fold-{FOLD} crop bank: run scripts/train/crops.sh first')
    (run / 'crops').mkdir(parents=True)
    for name in names:
        shutil.copyfile(source / name, run / 'crops' / name)
    (run / 'logs').mkdir(exist_ok=True)


def _module(run, name, *args):
    log = open(run / 'logs' / f'test-{name}.log', 'ab')
    cmd = [sys.executable, '-u', '-m', 'models.kraken.train', '--release', RELEASE, '--fold', str(FOLD), *args]
    return subprocess.Popen(cmd, cwd=paths.ROOT, env=_env(run), stdout=log, stderr=subprocess.STDOUT), log


def _telemetry(run, live=False):
    path = run / TRAIN / 'telemetry.jsonl'
    if not path.is_file():
        return []
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            if not live:          # only a run still writing may show a half-written last line
                raise
    return out


def _summary(run):
    return json.loads((run / TRAIN / 'summary.json').read_text())


def _endpoint(run, step):
    return run / TRAIN / 'endpoints' / f'step-{step:06d}'


def _sha(path):
    from common.io import sha256
    return sha256(path)


@pytest.fixture(scope='module')
def runs():
    gpu = _gpu()
    if ROOT.exists():
        shutil.rmtree(ROOT)
    reference, pieces = ROOT / 'reference', ROOT / 'pieces'
    for run in (reference, pieces):
        _prepare(run)
    timings = {}

    t0 = time.monotonic()
    with open(reference / 'logs' / 'test-reference.log', 'ab') as log:
        done = subprocess.run(['bash', 'scripts/train/kraken_medium.sh', '--release', RELEASE, '--gpus', gpu,
                               '--fold', str(FOLD), '--max-steps', str(UPDATES), '--eval-rows', '2', '--workers', '2'],
                              cwd=paths.ROOT, env=_env(reference), stdout=log, stderr=subprocess.STDOUT)
    timings['reference_s'] = round(time.monotonic() - t0, 1)
    assert done.returncode == 0, f'reference run failed; see {reference}/logs'

    t0 = time.monotonic()
    proc, log = _module(pieces, 'one-update', '--max-steps', '1', '--eval-rows', '2')
    assert proc.wait(timeout=1800) == 0, 'the one-update run failed'
    log.close()
    # A stop after the last checkpoint, before the endpoint: --resume must redo only the end.
    first = _endpoint(pieces, 1)
    exported = {n: _sha(first / n) for n in ('model.safetensors', 'codec.json', 'config.json', 'probe.npz')}
    shutil.rmtree(first)
    lines = len(_telemetry(pieces))
    proc, log = _module(pieces, 'end-only', '--resume', '--max-steps', '1', '--eval-rows', '2')
    end_only_code = proc.wait(timeout=1800)
    log.close()
    redone = {n: _sha(first / n) if (first / n).is_file() else None for n in exported}
    end_only_lines = len(_telemetry(pieces))
    proc, log = _module(pieces, 'nothing-to-do', '--resume', '--max-steps', '1')
    nothing_code = proc.wait(timeout=1800)
    log.close()
    nothing_text = (pieces / 'logs' / 'test-nothing-to-do.log').read_text()
    proc, log = _module(pieces, 'interrupted', '--resume', '--max-steps', str(UPDATES))
    deadline = time.monotonic() + 1800
    while not any(r['step'] >= 2 and r['attempt'] == 2 for r in _telemetry(pieces, live=True)):
        assert proc.poll() is None, 'the resumed run ended before update 2 was logged'
        assert time.monotonic() < deadline
        time.sleep(0.02)
    proc.send_signal(signal.SIGTERM)
    interrupted_code = proc.wait(timeout=1800)
    log.close()
    interrupted_summary = _summary(pieces)
    proc, log = _module(pieces, 'resumed', '--resume', '--max-steps', str(UPDATES))
    assert proc.wait(timeout=1800) == 0, 'the final resumed run failed'
    log.close()
    final_summary = (pieces / TRAIN / 'summary.json').read_bytes()
    # A valid export without its final summary used to return success forever without repairing the run.
    recovery_lines = len(_telemetry(pieces))
    final_endpoint = _endpoint(pieces, UPDATES)
    recovery_files = {n: _sha(final_endpoint / n) for n in ('model.safetensors', 'codec.json', 'config.json', 'probe.npz')}
    (pieces / TRAIN / 'summary.json').unlink()
    proc, log = _module(pieces, 'summary-only-recovery', '--resume', '--max-steps', str(UPDATES), '--eval-rows', '2')
    assert proc.wait(timeout=1800) == 0
    log.close()
    assert _summary(pieces)['status'] == 'stopped' and _summary(pieces)['step'] == UPDATES
    assert len(_telemetry(pieces)) == recovery_lines
    assert {n: _sha(final_endpoint / n) for n in recovery_files} == recovery_files
    # Likewise repair the required evaluation while preserving the verified endpoint.
    evaluation = pieces / TRAIN / 'evaluation' / f'step-{UPDATES:06d}.json'
    evaluation.unlink()
    proc, log = _module(pieces, 'evaluation-only-recovery', '--resume', '--max-steps', str(UPDATES), '--eval-rows', '2')
    assert proc.wait(timeout=1800) == 0
    log.close()
    assert evaluation.is_file() and len(_telemetry(pieces)) == recovery_lines
    REPORT['completion_recovery'] = dict(summary_repaired=True, evaluation_repaired=True,
                                         new_updates=0, endpoint_files_identical=True)
    final_summary = (pieces / TRAIN / 'summary.json').read_bytes()
    proc, log = _module(pieces, 'beyond', '--resume', '--max-steps', '3')
    beyond_code = proc.wait(timeout=1800)
    log.close()
    timings['pieces_s'] = round(time.monotonic() - t0, 1)
    end_only = dict(exit_code=end_only_code, files_identical=redone == exported, telemetry_lines=[lines, end_only_lines],
                    nothing_to_do_exit_code=nothing_code, nothing_to_do='nothing to do' in nothing_text,
                    beyond_exit_code=beyond_code,
                    summary_kept=(pieces / TRAIN / 'summary.json').read_bytes() == final_summary)
    REPORT.update(timings=timings, interrupted=dict(exit_code=interrupted_code, status=interrupted_summary['status'],
                                                    at_update=interrupted_summary['step']), end_only=end_only)
    yield dict(reference=reference, pieces=pieces, interrupted_code=interrupted_code,
               interrupted_summary=interrupted_summary, end_only=end_only)

    REPORT['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    (ROOT / 'report.json').write_text(json.dumps(REPORT, indent=1) + '\n')
    if os.environ.get('ROAD_KRAKEN_KEEP_TRAIN_TEST') != '1':
        for run in (reference, pieces):
            for name in ('checkpoints', 'endpoints'):
                shutil.rmtree(run / TRAIN / name, ignore_errors=True)
            shutil.rmtree(run / 'crops', ignore_errors=True)


def _recipe_for(endpoint):
    """The inference recipe, unchanged: a trained endpoint must pass the reader's own config check."""
    from models.kraken import predict
    recipe, _ = predict.load_recipe()
    config = json.loads((endpoint / 'config.json').read_text())
    assert predict.check_config(dict(config=endpoint / 'config.json'), recipe) == config['model']['classes']
    assert config['inference'] == recipe['inference']
    return recipe, config


def _tensors(path):
    from safetensors import safe_open
    with safe_open(str(path), framework='pt') as f:
        return {key.split('.', 1)[1]: f.get_tensor(key) for key in f.keys()}


def test_one_update_from_the_base(runs):
    from models.kraken import train
    _, t, _ = train.load_training_recipe()
    first = [r for r in _telemetry(runs['pieces']) if r['step'] == 1]
    inventory = json.loads((runs['pieces'] / TRAIN / 'inventory.json').read_text())
    assert len(first) == 1 and math.isfinite(first[0]['loss']) and math.isfinite(first[0]['grad_norm'])
    assert first[0]['grad_norm'] > 0 and first[0]['lr_factor'] == 1 / inventory['warmup']
    base = _tensors(train.base_path(t))
    after = _tensors(_endpoint(runs['pieces'], 1) / 'model.safetensors')
    assert set(base) == set(after)
    stats = [k for k in base if k.endswith(('.running_mean', '.running_var', '.num_batches_tracked'))]
    assert len(stats) == 3 * inventory['batch_norm_layers']
    assert all(torch.equal(base[k], after[k]) for k in stats), 'batch-norm statistics changed'
    weights = [k for k in base if k not in stats]
    changed = [k for k in weights if not torch.equal(base[k], after[k])]
    for part in ('backbone', 'neck', 'head'):
        assert any(k.startswith(f'nn.{part}.') for k in changed), f'no {part} tensor changed'
    REPORT['one_update'] = dict(loss=first[0]['loss'], grad_norm=first[0]['grad_norm'],
                                lr_factor=first[0]['lr_factor'], batch_norm_statistics=len(stats),
                                statistics_unchanged=True, weight_tensors=len(weights), changed=len(changed),
                                classes=inventory['codec']['classes'], new_characters=inventory['codec']['new_characters'])


@pytest.mark.parametrize('which,step', [('pieces', 1), ('reference', UPDATES), ('pieces', UPDATES)])
def test_endpoint_reloads_with_identical_emissions(runs, which, step):
    from models.kraken.codec import read_codec_file
    from models.kraken.model import Reader, configure_torch
    configure_torch()
    endpoint = _endpoint(runs[which], step)
    recipe, config = _recipe_for(endpoint)
    info = json.loads((endpoint / 'training.json').read_text())
    from common.io import sha256
    assert all(sha256(endpoint / n) == h for n, h in info['files'].items())
    reader = Reader(endpoint / 'model.safetensors', recipe, 'cuda:0')
    c2l, classes = read_codec_file(endpoint / 'codec.json')
    assert c2l == reader.codec.c2l and classes == reader.reader.num_classes == config['model']['classes']
    with np.load(endpoint / 'probe.npz') as probes:
        assert sorted(probes.files) == sorted(info['probe_rows']) and len(probes.files) == 2
        for row_id in probes.files:
            again = reader.emissions(paths.image_path(row_id))
            assert again.shape == probes[row_id].shape and np.array_equal(again, probes[row_id])
    REPORT.setdefault('reload', {})[f'{which}@{step}'] = dict(rows=2, identical=True, classes=classes)
    del reader
    torch.cuda.empty_cache()


def test_interrupted_and_resumed_run_equals_the_reference(runs):
    assert runs['interrupted_code'] == 75 and runs['interrupted_summary']['status'] == 'interrupted'
    stopped_at = runs['interrupted_summary']['step']
    assert 2 <= stopped_at < UPDATES
    ref, got = _summary(runs['reference']), _summary(runs['pieces'])
    assert ref['status'] == got['status'] == 'stopped' and ref['step'] == got['step'] == UPDATES
    for key in ('cursor', 'trace_sha256', 'model_state_sha256', 'optimizer_state_sha256', 'rng_sha256'):
        assert ref[key] == got[key], key
    fields = ('epoch', 'batch', 'kind', 'loss', 'grad_norm', 'lr_factor', 'rows')
    a = {r['step']: {f: r[f] for f in fields} for r in _telemetry(runs['reference'])}
    b_lines = _telemetry(runs['pieces'])
    b = {r['step']: {f: r[f] for f in fields} for r in b_lines}
    assert sorted(a) == sorted(b) == list(range(1, UPDATES + 1)) and len(b_lines) == UPDATES
    assert a == b
    assert sorted({r['attempt'] for r in b_lines}) == [1, 2, 3]
    ea, eb = _endpoint(runs['reference'], UPDATES), _endpoint(runs['pieces'], UPDATES)
    from common.io import sha256
    assert sha256(ea / 'model.safetensors') == sha256(eb / 'model.safetensors')
    REPORT['resume'] = dict(stopped_by_sigterm_at=stopped_at, exit_code=runs['interrupted_code'], updates=UPDATES,
                            identical=['cursor', 'trace', 'model', 'optimizer', 'rng', 'rows per update',
                                       'endpoint file'], model_state_sha256=ref['model_state_sha256'],
                            trace=[{k: a[s][k] for k in ('loss', 'grad_norm', 'lr_factor')} for s in sorted(a)])


def test_two_test_rows_with_the_language_model_beam(runs):
    from models.kenlm import fusion
    from models.kraken import predict
    from models.kraken.model import Reader, configure_torch
    configure_torch()
    endpoint = _endpoint(runs['reference'], UPDATES)
    recipe, _ = _recipe_for(endpoint)
    lms = predict.check_language_models(recipe, {'char6_all'})
    d = recipe['decode']
    lm = fusion.CharLM(lms['char6_all']['path'], d['lm_alpha'], d['length_bonus'], d['space_token'])
    settings = dict(beam=d['beam'], prune=d['prune'], frame_topk=d['frame_topk'], nbest=d['nbest'])
    reader = Reader(endpoint / 'model.safetensors', recipe, 'cuda:0')
    rows = {}
    for row_id in data.test_ids()[:2]:
        emissions = reader.emissions(paths.image_path(row_id))
        assert np.isfinite(emissions).all()
        alternatives = fusion.nbest(emissions, reader.index_to_char, lm, settings)
        scores = [x['score'] for x in alternatives]
        assert 1 <= len(alternatives) <= d['nbest'] and scores == sorted(scores, reverse=True)
        assert len({x['text'] for x in alternatives}) == len(alternatives) and np.isfinite(scores).all()
        rows[row_id] = dict(alternatives=len(alternatives), best=alternatives[0]['text'],
                            greedy=reader.greedy(emissions))
    REPORT['two_row_prediction'] = rows


def test_resume_finishes_a_run_stopped_before_its_endpoint(runs):
    """A stop between the last checkpoint and the endpoint is finished by --resume (the same package files,
    no update repeated); a further --resume has nothing to do; no command ends successfully without a
    verified endpoint at its stop (here: newest checkpoint at update 5, --max-steps 3, no endpoint at 3)."""
    end_only = runs['end_only']
    assert end_only['exit_code'] == 0 and end_only['files_identical']
    assert end_only['telemetry_lines'][0] == end_only['telemetry_lines'][1] == 1
    assert end_only['nothing_to_do_exit_code'] == 0 and end_only['nothing_to_do']
    assert end_only['beyond_exit_code'] not in (0, 75) and end_only['summary_kept']
    assert not _endpoint(runs['pieces'], 3).exists()
