"""Bounded GPU training tests for the cut models and the ConvNeXt-large reader.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venvs/seg/bin/python -m pytest tests/gpu/test_seg_train_smoke.py -m gpu

For each training path (convnext_large fold 0, count_short, count_tall, gap finder fold 0) the real
command runs three times from the pinned public base: an uninterrupted 3-step run, and a 2-step run
followed by ``--resume`` to step 3. Checked: the first update changes the parameters with a finite
loss; the restored RNG and data order; the same batches in the same order in both runs; identical
values up to the stop; bit-identical step-3 states of both runs (raw and EMA weights, optimizer,
trainer state, endpoint hash); the endpoint reloads with identical outputs; no operation without a
deterministic GPU version was met (the deterministic mode raises an error, and no warning appears);
and a 2-row prediction with the saved endpoint. Then a stop between the last checkpoint and the
endpoint is simulated (endpoint/ and summary-3.json removed): ``--resume`` must redo only the end with
the same endpoint file and no new step, and a further ``--resume`` must have nothing to do.
Runs write under ``<ROAD_TEST_DIR>/seg-train-smoke/`` (default ``outputs/runs/``); checkpoints and
endpoint weights are deleted at the end (telemetry, summaries and the comparison report stay). The gap
finder needs the word boundaries of ``ROAD_ALIGN_RELEASE`` (default bundle-001, from scripts/train/align.sh).
"""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import pytest

torch = pytest.importorskip('torch')
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')]

from common import paths  # noqa: E402

ALIGN_RELEASE = os.environ.get('ROAD_ALIGN_RELEASE', 'bundle-001')
OUT = Path(os.environ.get('ROAD_TEST_DIR') or paths.RUNS) / 'seg-train-smoke'
CASES = {
    'convnext_large': (['-m', 'models.convnext.train', '--fold', '0'], 'convnext_large_f0'),
    'count_short': (['-m', 'models.segmenter.train', '--model', 'count_short'], 'count_short'),
    'count_tall': (['-m', 'models.segmenter.train', '--model', 'count_tall'], 'count_tall'),
    'gap': (['-m', 'models.segmenter.train', '--model', 'gap', '--fold', '0', '--align-from', ALIGN_RELEASE], 'gap_f0'),
}


def command(case, variant, *extra, tag=None):
    args, _ = CASES[case]
    env = dict(os.environ, ROAD_RUN_DIR=str(OUT / case / variant), PYTHONPATH=str(paths.ROOT), HF_HUB_OFFLINE='1')
    cmd = [sys.executable, '-u', *args, '--release', 'smoke', '--workers', '4', *extra]
    done = subprocess.run(cmd, cwd=paths.ROOT, env=env, capture_output=True, text=True)
    name = tag or f'{variant}{"-resume" if "--resume" in extra else ""}'
    (OUT / case / f'{name}.log').write_text(done.stdout + done.stderr)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
    return done.stdout + done.stderr


def interrupted_command(case):
    """Exercise an actual stop request between scheduled checkpoints, then leave recovery to command()."""
    args, name = CASES[case]
    run = OUT / case / 'signal'
    env = dict(os.environ, ROAD_RUN_DIR=str(run), PYTHONPATH=str(paths.ROOT), HF_HUB_OFFLINE='1')
    telemetry = run / 'train' / name / 'telemetry.jsonl'
    with open(OUT / case / 'signal.log', 'w') as stream:
        proc = subprocess.Popen([sys.executable, '-u', *args, '--release', 'smoke', '--workers', '4',
                                 '--max-steps', '3'], cwd=paths.ROOT, env=env, stdout=stream, stderr=stream)
        try:
            deadline = time.monotonic() + 600
            while not (telemetry.exists() and telemetry.stat().st_size):
                assert proc.poll() is None, 'trainer exited before its first update'
                assert time.monotonic() < deadline, 'no first update within 10 minutes'
                time.sleep(0.01)
            proc.send_signal(signal.SIGTERM)
            assert proc.wait(timeout=600) == 75
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    summary = json.loads((run / 'train' / name / 'summary.json').read_text())
    assert summary['status'] == 'interrupted' and 1 <= summary['step'] <= 3
    assert (run / 'train' / name / summary['checkpoint'] / 'ready.json').is_file()
    return summary


def compare_states(a, b):
    from safetensors.torch import load_file

    report = {}
    for name in ('model_raw.safetensors', 'model_ema.safetensors'):
        ta, tb = load_file(str(a / name)), load_file(str(b / name))
        assert ta.keys() == tb.keys()
        diffs = [float((ta[k].double() - tb[k].double()).abs().max()) for k in ta]
        report[name] = dict(identical=all(torch.equal(ta[k], tb[k]) for k in ta), max_abs_diff=max(diffs))
    oa = torch.load(a / 'optimizer.pt', weights_only=True)['state']
    ob = torch.load(b / 'optimizer.pt', weights_only=True)['state']
    report['optimizer'] = dict(identical=all(torch.equal(oa[k][n], ob[k][n]) for k in oa for n in ('exp_avg', 'exp_avg_sq')),
                               steps_equal=all(torch.equal(oa[k]['step'], ob[k]['step']) for k in oa))
    sa, sb = json.loads((a / 'trainer_state.json').read_text()), json.loads((b / 'trainer_state.json').read_text())
    report['trainer_state_equal'] = sa == sb
    report['data_position_equal'] = all(sa[k] == sb[k] for k in ('step', 'epoch', 'cursor', 'permutation_sha256'))
    return report


def predict_two_rows(case, endpoint):
    from common import data

    if case == 'gap':
        from models.convnext.model import load_reader
        from models.segmenter.model import CutModels, cut_row, load_gap_finder, prepare_row
        from models.segmenter.predict import load_recipe

        recipe, _ = load_recipe()
        root = paths.release_dir('bundle-001') / 'segmenter'
        readers = {s['name']: load_reader(root / s['name'], 'cuda', name=s['name']) for s in recipe['count_readers']}
        gates = [(s['name'], s.get('min_source_height'), s.get('max_source_height')) for s in recipe['count_readers']]
        models = CutModels(readers, gates, [load_gap_finder(endpoint, 'cuda', name='trained')], [1.0],
                           dict(recipe['policy']), dict(recipe['band']), int(recipe['output']['round_cuts']), 'cuda')
        ids = list(data.test_ids())[:2]
        rows = [cut_row(models, prepare_row(models, i, paths.image_path(i))) for i in ids]
        assert all(r['cuts'] == sorted(r['cuts']) for r in rows)
        return [dict(ID=r['ID'], word_count=r['word_count'], cuts=len(r['cuts'])) for r in rows]
    from models.convnext.model import load_reader
    from models.convnext.predict import load_recipe, predict_part

    class Quiet:
        def begin(self, *a):
            pass

        def advance(self, *a):
            pass

    recipe, _ = load_recipe()
    reader = load_reader(endpoint, 'cuda')
    ids, texts, _ = predict_part(reader, list(data.test_ids()), recipe, 2, 4, Quiet(), 'test')
    assert len(texts) == 2 and all(isinstance(t, str) for t in texts)
    return [dict(ID=i, text=t) for i, t in zip(ids, texts)]


@pytest.mark.parametrize('case', list(CASES))
def test_bounded_training(case):
    folder = OUT / case
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    _, name = CASES[case]
    command(case, 'whole', '--max-steps', '3')
    command(case, 'split', '--max-steps', '2')
    command(case, 'split', '--max-steps', '3', '--resume')
    whole = folder / 'whole' / 'train' / name
    split = folder / 'split' / 'train' / name
    s_whole = json.loads((whole / 'summary.json').read_text())
    s_first = json.loads((split / 'summary-2.json').read_text())
    s_second = json.loads((split / 'summary-3.json').read_text())
    health = json.loads((whole / 'health-1.json').read_text())
    assert health['parameters_changed'] and health['loss'] == health['loss'] and abs(health['loss']) < float('inf')
    assert s_first['status'] == 'stopped' and s_first['step'] == 2
    resumed = s_second['resumed']
    assert resumed['step'] == 2 and all(resumed['rng_checks'].values())
    tw = [json.loads(x) for x in (whole / 'telemetry.jsonl').read_text().splitlines()]
    ts = [json.loads(x) for x in (split / 'telemetry.jsonl').read_text().splitlines()]
    losses_whole, losses_split = [r['loss'] for r in tw], [r['loss'] for r in ts]
    states = compare_states(whole / 'checkpoint-3', split / 'checkpoint-3')
    signal_check = None
    signal_run = None
    if case == 'convnext_large':  # the same stop/checkpoint loop serves all four tasks
        interrupted = interrupted_command(case)
        command(case, 'signal', '--max-steps', '3', '--resume')
        signal_run = folder / 'signal' / 'train' / name
        signal_states = compare_states(whole / 'checkpoint-3', signal_run / 'checkpoint-3')
        assert all(signal_states[n]['identical'] for n in ('model_raw.safetensors', 'model_ema.safetensors', 'optimizer'))
        assert signal_states['trainer_state_equal']
        signal_check = dict(stopped_at=interrupted['step'], states=signal_states,
                            endpoint_equal=json.loads((signal_run / 'summary.json').read_text())['endpoint']['sha256']
                            == s_whole['endpoint']['sha256'])
        assert signal_check['endpoint_equal']
    # a stop after the last checkpoint, before the endpoint and summary: --resume redoes only the end
    shutil.rmtree(split / 'endpoint')
    (split / 'summary-3.json').unlink()
    command(case, 'split', '--max-steps', '3', '--resume', tag='split-end-only')
    s_end = json.loads((split / 'summary-3.json').read_text())
    end_lines = len((split / 'telemetry.jsonl').read_text().splitlines())
    summary_bytes = (split / 'summary-3.json').read_bytes()
    again = command(case, 'split', '--max-steps', '3', '--resume', tag='split-nothing-to-do')
    end_only = dict(resumed_end_only=s_end['resumed']['end_only'], health=s_end['health'],
                    endpoint_sha256=s_end['endpoint']['sha256'], reload_identical=s_end['endpoint']['reload_identical'],
                    telemetry_lines=end_lines, nothing_to_do='nothing to do' in again,
                    summary_unchanged=(split / 'summary-3.json').read_bytes() == summary_bytes,
                    seconds=s_end['seconds'])
    rows = predict_two_rows(case, split / 'endpoint')
    warnings = sorted({line.strip() for log in folder.glob('*.log') for line in log.read_text().splitlines()
                       if 'deterministic implementation' in line or 'deterministic_algorithms' in line})
    report = dict(case=case, total_steps=s_whole['total_steps'], steps_per_epoch=s_whole['steps_per_epoch'],
                  first_loss=tw[0]['loss'], losses_whole=losses_whole, losses_split=losses_split,
                  losses_equal=losses_whole == losses_split, same_batches=[r['batch_sha256'] for r in tw] ==
                  [r['batch_sha256'] for r in ts], states=states, rows_per_step=[r['rows'] for r in tw],
                  step_seconds_whole=[r['seconds'] for r in tw], nondeterministic_op_warnings=warnings,
                  endpoint_sha_whole=s_whole['endpoint']['sha256'], endpoint_sha_split=s_second['endpoint']['sha256'],
                  peak_gpu_memory_bytes=max(s_whole['peak_gpu_memory_bytes'], s_second['peak_gpu_memory_bytes']),
                  seconds=dict(whole=s_whole['seconds'], first=s_first['seconds'], resumed=s_second['seconds']),
                  end_only=end_only, signal_check=signal_check, prediction=rows)
    (folder / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    for run in [whole, split] + ([signal_run] if signal_run else []):  # keep logs and summaries, drop weights
        for checkpoint in run.glob('checkpoint-*'):
            shutil.rmtree(checkpoint)
        (run / 'endpoint' / 'model_ema.safetensors').unlink()
    assert report['same_batches']                                      # same batches, same order
    # the resumed run must repeat the uninterrupted run bit for bit
    assert losses_whole == losses_split and states['trainer_state_equal'] and states['data_position_equal']
    assert states['model_raw.safetensors']['identical'] and states['model_ema.safetensors']['identical']
    assert states['optimizer']['identical'] and s_whole['endpoint']['sha256'] == s_second['endpoint']['sha256']
    assert s_whole['endpoint']['reload_identical'] and s_second['endpoint']['reload_identical']
    assert not warnings, warnings                                     # deterministic mode met no exception
    # the end-only resume: the same endpoint file, no repeated step, and nothing to do afterwards
    assert end_only['resumed_end_only'] and end_only['health'] is None and end_only['reload_identical']
    assert end_only['endpoint_sha256'] == s_second['endpoint']['sha256'] and end_only['telemetry_lines'] == len(ts)
    assert end_only['nothing_to_do'] and end_only['summary_unchanged']
