"""run_training.sh and its stage plan (scripts/train/stages.py): order, commands, refusals, finished runs, the GPU
queue and stop requests. CPU only: trainers are replaced by fixtures or by small fake trainer commands."""
import json
import os
import subprocess
import sys
import textwrap
import threading
import time

import pytest

from common import paths
from tests import training_fakes as fakes_lib

REL = 'unit-run'
ROOT = paths.ROOT


@pytest.fixture
def repo(tmp_path, monkeypatch):
    return fakes_lib.fake_repository(tmp_path, monkeypatch)


def stages_module():
    from scripts.train import stages
    return stages


# ---------------------------------------------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------------------------------------------


def test_stage_order_and_selection():
    S = stages_module()
    assert S.STAGES == ('data', 'bases', 'convnext', 'align', 'boundaries', 'lm', 'cuts', 'models', 'release')
    assert S.selected_stages() == list(S.STAGES)
    assert S.selected_stages('cuts') == ['cuts', 'models', 'release']
    assert S.selected_stages(only=['release', 'bases']) == ['bases', 'release']
    with pytest.raises(S.StageError, match='unknown stage'):
        S.selected_stages('train')


def test_runs_of_each_stage():
    S = stages_module()
    assert [j.name for j in S.convnext_jobs()] == [f'convnext_large_f{k}' for k in range(5)]
    assert [j.name for j in S.boundary_jobs()] == ['count_short', 'count_tall'] + [f'gap_f{k}' for k in range(5)]
    jobs = S.model_jobs((0, 3))
    assert len(jobs) == 14 and {j.role for j in jobs} == set(S.OTHER_MODELS) and {j.fold for j in jobs} == {0, 3}
    assert [j.folder() for j in S.role_jobs('segmenter', (0,))][:3] == ['segmenter/count_short', 'segmenter/count_tall',
                                                                        'segmenter/gap_f0']
    assert [j.folder() for j in S.role_jobs('convnext_large', (2,))] == [f'convnext_large/f{k}' for k in range(5)]
    assert [j.folder() for j in S.role_jobs('lighton_nine', (2,))] == ['lighton_nine/f2']
    assert {j.step for j in S.model_jobs((1,))} >= {'train_qwen3vl_nine_f1', 'train_kraken_medium_f1'}


def test_trainer_commands(repo):
    S = stages_module()
    full, bounded = S.Settings(REL), S.Settings(REL, max_steps=3, eval_limit=2)
    jobs = {j.name: j for j in S.convnext_jobs() + S.boundary_jobs() + S.model_jobs((0,))}
    assert S.job_command(jobs['convnext_large_f2'], full, '1', 8) == [
        'bash', 'scripts/train/convnext_large.sh', '--release', REL, '--gpus', '1', '--workers', '8', '--fold', '2',
        '--resume']
    assert S.job_command(jobs['count_short'], bounded, '0', 4) == [
        'bash', 'scripts/train/count_short.sh', '--release', REL, '--gpus', '0', '--workers', '4', '--resume',
        '--max-steps', '3']
    assert S.job_command(jobs['qwen3vl_nine_f0'], bounded, '3', 4)[-7:] == ['--fold', '0', '--resume', '--max-steps', '3',
                                                                             '--eval-limit', '2']
    assert S.job_command(jobs['qwen35_strip_f0'], bounded, '0', 4)[-2:] == ['--eval-limit', '2']
    assert S.job_command(jobs['lighton_nine_f0'], bounded, '0', 4)[-2:] == ['--eval-rows', '2']
    assert S.job_command(jobs['kraken_medium_f0'], bounded, '0', 4)[-2:] == ['--eval-rows', '2']
    assert '--resume' not in S.job_command(jobs['lighton_nine_f0'], full, '0', 4)       # no checkpoint yet: fresh
    assert '--force' in S.job_command(jobs['qwen35_nine_f0'], full, '0', 4, force=True)
    # LightOn and Kraken resume only from a saved checkpoint; Kraken keeps an unusable earlier folder (--force)
    run = jobs['lighton_nine_f0'].run_dir(REL)
    (run / 'checkpoint-00000200').mkdir(parents=True)
    assert '--resume' not in S.job_command(jobs['lighton_nine_f0'], full, '0', 4)
    (run / 'checkpoint-00000200' / 'ready.json').write_text('{}')
    assert '--resume' in S.job_command(jobs['lighton_nine_f0'], full, '0', 4)
    run = jobs['kraken_medium_f0'].run_dir(REL)
    assert not {'--resume', '--force'} & set(S.job_command(jobs['kraken_medium_f0'], full, '0', 4))
    (run / 'binding.json').parent.mkdir(parents=True)
    (run / 'binding.json').write_text('{}')
    assert '--force' in S.job_command(jobs['kraken_medium_f0'], full, '0', 4)
    (run / 'checkpoints' / 'step-000200').mkdir(parents=True)
    (run / 'checkpoints' / 'step-000200' / 'ready.json').write_text('{}')
    assert '--resume' in S.job_command(jobs['kraken_medium_f0'], full, '0', 4)


def test_step_commands(repo):
    S = stages_module()
    s = S.Settings(REL)
    assert S.stage_commands('data', s, ['2'], (0,), 8) == [('data', ['bash', 'scripts/00_get_data.sh', '--release', REL])]
    assert S.stage_commands('bases', s, ['2'], (0,), 8) == [
        ('bases', ['bash', 'scripts/01_get_weights.sh', '--release', 'bundle-001', '--training', '--bases-only'])]
    (label, align), = S.stage_commands('align', s, ['2', '3'], (0,), 8)
    assert align[:6] == ['bash', 'scripts/train/align.sh', '--release', REL, '--gpus', '2']
    assert align[align.index('--folds') + 1] == '0-4'
    assert align[align.index('--reader-dir') + 1] == 'outputs/runs/{release}/train/convnext_large_f{fold}/endpoint'
    (label, crops), = S.stage_commands('boundaries', s, ['2'], (0, 3), 8)
    assert crops[crops.index('--gpus') + 1] == '' and crops[crops.index('--folds') + 1] == '0,3'
    labels = S.stage_commands('cuts', s, ['1', '2'], (0, 3), 8, force=True)
    release, cuts, views = (cmd for _, cmd in labels)
    assert release[release.index('--roles') + 1] == 'segmenter,convnext_large' and '--force' not in release
    assert cuts[:2] == ['bash', 'scripts/02_cuts.sh'] and cuts[cuts.index('--gpus') + 1] == '1'
    assert cuts[cuts.index('--rows') + 1] == 'oof' and cuts[cuts.index('--folds') + 1] == '0,3' and '--force' in cuts
    assert views[:2] == ['bash', 'scripts/03_views.sh'] and views[views.index('--rows') + 1] == 'oof'
    (label, final), = S.stage_commands('release', s, ['0'], (3,), 8, release_folds=(0, 3))
    assert final[final.index('--folds') + 1] == '0,3'                # every fold trained for the release so far
    assert S.stage_commands('lm', s, ['0'], (0,), 8) == [('lm', ['bash', 'scripts/train/lm_build.sh', '--release', REL,
                                                                 '--workers', '8'])]
    # a run bounded by --max-steps aligns with the published ConvNeXt models, which stage bases also fetches
    bounded = S.Settings(REL, max_steps=3, eval_limit=2)
    (_, bases), (_, models) = S.stage_commands('bases', bounded, ['0'], (0,), 8)
    assert models == ['bash', 'scripts/01_get_weights.sh', '--release', 'bundle-001', '--roles', 'convnext_large']
    (_, align), = S.stage_commands('align', bounded, ['0'], (0,), 8)
    assert align[align.index('--reader-dir') + 1] == 'weights/releases/bundle-001/convnext_large/f{fold}'
    (_, align), = S.stage_commands('align', S.Settings(REL, eval_limit=2), ['0'], (0,), 8)
    assert align[align.index('--reader-dir') + 1] == S.READER_DIR       # --eval-limit alone: the new models
    assert S.stage_jobs('convnext', (0,)) and not S.stage_jobs('lm', (0,))


def test_arguments():
    S = stages_module()
    args = S.parse_args(['--release', REL, '--gpus', '0,2', '--folds', '1,3', '--max-steps', '3'])
    assert args.gpus == ['0', '2'] and args.folds == (1, 3) and args.eval_limit == S.DEFAULT_EVAL_LIMIT
    assert S.parse_args(['--release', REL, '--eval-limit', '2']).max_steps is None
    for bad in (['--gpus', ''], ['--gpus', '0,0'], ['--gpus', 'a'], ['--force'], ['--max-steps', '0']):
        with pytest.raises(SystemExit):
            S.parse_args(['--release', REL, *bad])
    assert S.parse_args(['--release', REL, '--force', '--only', 'models']).force


# ---------------------------------------------------------------------------------------------------------------
# which releases may be written
# ---------------------------------------------------------------------------------------------------------------


def test_release_names_and_who_may_write_them(repo):
    S = stages_module()
    for name in ('bundle-001', 'parts', 'replay-reference', 'x-limit20', '.hidden', 'a/b', ''):
        with pytest.raises(S.StageError):
            S.check_release(S.Settings(name))
    assert S.check_release(S.Settings(REL)) is None                     # a new release
    with pytest.raises(S.StageError, match='never started'):
        S.check_release(S.Settings(REL), resume=True)
    (paths.RUNS / 'someone').mkdir(parents=True)
    with pytest.raises(S.StageError, match='not started by run_training.sh'):
        S.check_release(S.Settings('someone'))
    (paths.ARTIFACTS / 'manifests' / 'other.json').write_text(json.dumps(dict(release='other', repository=dict(id='o/r'))))
    with pytest.raises(S.StageError, match='was not built by run_training.sh'):
        S.check_release(S.Settings('other'))
    paths.release_dir('copied').mkdir(parents=True)
    with pytest.raises(S.StageError, match='not started by run_training.sh'):
        S.check_release(S.Settings('copied'))
    marker, _ = repo.marker(REL, folds=(0,), max_steps=3, eval_limit=2)
    assert S.check_release(S.Settings(REL, 3, 2), resume=True)['smoke'] is True
    with pytest.raises(S.StageError, match='bounded settings --max-steps 3 --eval-limit 2'):
        S.check_release(S.Settings(REL))                                 # a bounded release stays bounded
    with pytest.raises(S.StageError, match='bounded settings'):
        S.check_release(S.Settings(REL, 5, 2))
    updated = S.write_marker(S.Settings(REL, 3, 2), (1, 2), marker)
    assert updated['folds'] == [0, 1, 2] and updated['created'] == marker['created']


def test_claim_marks_a_new_release_and_check_writes_nothing(repo, capsys):
    S = stages_module()
    assert S.main(['--release', REL, '--gpus', '0', '--check']) == 0
    assert not (paths.RUNS / REL).exists()
    assert S.main(['--release', REL, '--gpus', '0', '--folds', '2', '--claim']) == 0
    marker = json.loads(S.marker_path(REL).read_text())
    assert marker['built_by'] == 'run_training.sh' and marker['folds'] == [2] and marker['smoke'] is False
    with pytest.raises(SystemExit, match='bundle-001'):
        S.main(['--release', 'bundle-001', '--gpus', '0', '--claim'])


# ---------------------------------------------------------------------------------------------------------------
# finished runs
# ---------------------------------------------------------------------------------------------------------------


def test_finished_runs_of_every_trainer(repo):
    S = stages_module()
    repo.whole_release(REL, folds=(0,))
    full = S.Settings(REL)
    jobs = S.convnext_jobs() + S.boundary_jobs() + S.model_jobs((0,))
    states = {j.name: S.finished(j, full) for j in jobs}
    assert all(ok for ok, _ in states.values()), {k: v for k, v in states.items() if not v[0]}
    # the same runs do not satisfy a bounded request (another end, other held-out rows)
    assert not any(S.finished(j, S.Settings(REL, 3, 2))[0] for j in jobs)
    # changed bytes, a missing held-out decode, an interrupted run
    weights = S.convnext_jobs()[0].run_dir(REL) / 'endpoint' / 'model_ema.safetensors'
    raw = bytearray(weights.read_bytes())
    raw[-1] ^= 1
    weights.write_bytes(bytes(raw))
    ok, why = S.finished(S.convnext_jobs()[0], full)
    assert not ok and 'SHA-256' in why
    summary = S.model_jobs((0,))[1].run_dir(REL) / 'summary.json'              # qwen3vl_nine_f0
    record = json.loads(summary.read_text())
    summary.write_text(json.dumps(dict(record, heldout=None)))
    assert S.finished(S.model_jobs((0,))[1], full) == (False, 'qwen3vl_nine_f0: the held-out decode is missing')
    summary.write_text(json.dumps(dict(record, status='interrupted', step=10)))
    assert not S.finished(S.model_jobs((0,))[1], full)[0]


def test_bounded_runs_finish_at_their_end(repo):
    S = stages_module()
    repo.whole_release(REL, folds=(1,), bounded=3, eval_limit=2)
    bounded = S.Settings(REL, 3, 2)
    for job in S.convnext_jobs() + S.boundary_jobs() + S.model_jobs((1,)):
        ok, found = S.finished(job, bounded)
        assert ok, found
        assert found.step == 3 and found.complete is False
    assert S.finished(S.model_jobs((1,))[0], S.Settings(REL, 3, 4))[0] is False      # other held-out rows


@pytest.mark.parametrize('trainer', ['convnext_large', 'count_short', 'count_tall', 'gap',
                                     'qwen3vl_strip', 'qwen3vl_nine', 'qwen35_strip', 'qwen35_nine',
                                     'lighton_strip', 'lighton_nine', 'kraken_medium'])
def test_changed_training_recipe_refuses_completed_endpoint(repo, monkeypatch, tmp_path, trainer):
    import shutil
    import yaml
    from scripts.train import make_release as M
    S = stages_module()
    repo.marker(REL, folds=(0,))
    repo.whole_release(REL, folds=(0,))
    job = next(j for j in S.convnext_jobs() + S.boundary_jobs() + S.model_jobs((0,)) if j.trainer == trainer)
    assert S.finished(job, S.Settings(REL))[0]
    local = tmp_path / 'changed-configs'
    shutil.copytree(paths.CONFIGS, local)
    monkeypatch.setattr(paths, 'CONFIGS', local)
    name = job.role + ('_train' if job.spec.kind in ('qwen3vl', 'lighton', 'kraken') else '')
    path = local / 'recipes' / f'{name}.yaml'
    recipe = yaml.safe_load(path.read_text())
    if job.spec.kind == 'ctc':
        section = recipe['training']
        if job.role == 'segmenter':
            section = section['gap_finder' if trainer == 'gap' else trainer]
        section['loop']['base_lr'] *= 0.5
    elif job.spec.kind == 'qwen35':
        recipe['train']['optimizer']['learning_rate'] *= 0.5
    elif job.spec.kind == 'qwen3vl':
        recipe['optimizer']['lora_learning_rate'] *= 0.5
    elif job.spec.kind == 'lighton':
        recipe['optimizer']['learning_rate'] *= 0.5
    else:
        recipe['learning_rate'] *= 0.5
    path.write_text(yaml.safe_dump(recipe))
    ok, why = S.finished(job, S.Settings(REL))
    assert not ok and 'saved training recipe differs' in why
    with pytest.raises(M.BuildError, match='saved training recipe differs'):
        M.build(REL, roles=[job.role], folds=(0,))


# ---------------------------------------------------------------------------------------------------------------
# the GPU queue, with small fake trainers
# ---------------------------------------------------------------------------------------------------------------

FAKE_TRAINER = textwrap.dedent('''
    import json, os, sys, time, hashlib, struct
    from pathlib import Path
    name, gpu, seconds, code, journal = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    with open(journal, 'a') as f:
        f.write(json.dumps(dict(name=name, gpu=gpu, event='start', at=time.time())) + '\\n')
    print(f"step train_{name} . release unit . attempt 1 . log: tail -f /x/{name}.log", flush=True)
    stop = []
    import signal
    signal.signal(signal.SIGTERM, lambda *a: stop.append(1))
    end = time.time() + seconds
    while time.time() < end and not stop:
        time.sleep(0.05)
    if stop:
        sys.exit(75)
    run = Path(os.environ['ROAD_RUN_DIR']) / 'train' / name / 'endpoint'
    run.mkdir(parents=True, exist_ok=True)
    weights = run / 'model_ema.safetensors'
    weights.write_bytes(struct.pack('<Q', 2) + b'{}')
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    (run / 'config.json').write_text(json.dumps(dict(weights=dict(file=weights.name, bytes=weights.stat().st_size, sha256=digest))))
    (run / 'training.json').write_text(json.dumps(dict(step=5, weights_sha256=digest)))
    (run.parent / 'summary.json').write_text(json.dumps(dict(status='complete', step=5, total_steps=5, endpoint=dict(sha256=digest))))
    with open(journal, 'a') as f:
        f.write(json.dumps(dict(name=name, gpu=gpu, event='end', at=time.time())) + '\\n')
    sys.exit(code)
''')


def fake_trainers(monkeypatch, tmp_path, seconds=None, codes=None):
    S = stages_module()
    monkeypatch.setattr(S, 'check_recipe_binding', lambda *args: None)  # these fixtures exercise the queue only
    script = tmp_path / 'fake_trainer.py'
    script.write_text(FAKE_TRAINER)
    journal = tmp_path / 'journal.jsonl'

    def command(job, settings, gpu, workers, force=False):
        return [sys.executable, str(script), job.name, str(gpu), str((seconds or {}).get(job.name, 0.3)),
                str((codes or {}).get(job.name, 0)), str(journal)]
    monkeypatch.setattr(S, 'job_command', command)
    return journal


def events(journal):
    return [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []


def test_queue_runs_one_job_per_gpu_longest_first(repo, monkeypatch, tmp_path):
    S = stages_module()
    journal = fake_trainers(monkeypatch, tmp_path, seconds={'gap_f0': 0.8})
    runner = S.Runner(S.Settings(REL), ['0', '1'], (0,), 2, False, status_every=0.2)
    runner.trainers('boundaries', S.boundary_jobs())
    seen = events(journal)
    starts = [e for e in seen if e['event'] == 'start']
    assert [e['name'] for e in starts][:2] == ['gap_f0', 'gap_f1']        # the longest runs first
    assert {e['name'] for e in starts} == {j.name for j in S.boundary_jobs()}
    for gpu in ('0', '1'):                                                 # never two runs on one card at once
        spans = sorted((e['at'], e['event']) for e in seen if e['gpu'] == gpu)
        depth = 0
        for _, event in spans:
            depth += 1 if event == 'start' else -1
            assert depth <= 1
    # a rerun skips every finished run
    journal.unlink()
    runner.trainers('boundaries', S.boundary_jobs())
    assert events(journal) == []


def test_queue_reports_failed_runs_after_the_others(repo, monkeypatch, tmp_path, capsys):
    S = stages_module()
    journal = fake_trainers(monkeypatch, tmp_path, codes={'convnext_large_f1': 3})
    runner = S.Runner(S.Settings(REL), ['0'], (0,), 2, False)
    with pytest.raises(S.StageError, match=r'convnext_large_f1 \(exit 3; log: /x/convnext_large_f1.log\)'):
        runner.trainers('convnext', S.convnext_jobs())
    assert {e['name'] for e in events(journal) if e['event'] == 'start'} == {f'convnext_large_f{k}' for k in range(5)}
    assert 'convnext_large_f1 FAILED (exit 3' in capsys.readouterr().out


def test_stop_request_reaches_each_running_job_once(repo, monkeypatch, tmp_path):
    S = stages_module()
    journal = fake_trainers(monkeypatch, tmp_path, seconds={j.name: 30 for j in S.convnext_jobs()})
    runner = S.Runner(S.Settings(REL), ['0', '1'], (0,), 2, False)
    timer = threading.Timer(1.0, runner.request_stop)
    timer.start()
    started = time.monotonic()
    with pytest.raises(SystemExit) as stopped:
        runner.trainers('convnext', S.convnext_jobs())
    assert stopped.value.code == S.INTERRUPTED_EXIT and time.monotonic() - started < 20
    seen = events(journal)
    assert len([e for e in seen if e['event'] == 'start']) == 2 and not [e for e in seen if e['event'] == 'end']


def test_a_step_that_fails_stops_the_stage(repo):
    S = stages_module()
    runner = S.Runner(S.Settings(REL), ['0'], (0,), 2, False)
    with pytest.raises(S.StageError, match='lm failed'):
        runner.step('lm', [sys.executable, '-c', 'import sys; sys.exit(4)'])
    runner.step('ok', [sys.executable, '-c', 'print("fine")'])


# ---------------------------------------------------------------------------------------------------------------
# run_training.sh
# ---------------------------------------------------------------------------------------------------------------


def shell(*args):
    env = {k: v for k, v in os.environ.items() if k not in ('ROAD_RUN_DIR', 'STEP_LOG_DIR', 'STEP_ATTEMPT')}
    return subprocess.run(['bash', str(ROOT / 'run_training.sh'), *args], cwd=ROOT, env=env, capture_output=True,
                          text=True, timeout=120)


def test_run_training_usage_and_refusals():
    help_text = shell('--help')
    assert help_text.returncode == 0
    for stage in stages_module().STAGES:
        assert f' {stage} ' in help_text.stdout
    assert 'scripts/train/release.sh' in help_text.stdout and '--max-steps N' in help_text.stdout
    missing = shell('--gpus', '0')
    assert missing.returncode == 2 and '--release NAME is required' in missing.stderr
    limited = shell('--release', 'x', '--limit', '2')
    assert limited.returncode == 2 and 'does not apply to training' in limited.stderr
    unknown = shell('--release', 'x', '--gpus', '0', '--frobnicate')
    assert unknown.returncode == 2 and 'unknown flag' in unknown.stderr
    if not (ROOT / '.venvs' / 'core' / 'bin' / 'python').exists():
        pytest.skip('core environment not installed')
    published = shell('--release', 'bundle-001', '--gpus', '0')
    assert published.returncode != 0 and 'published release' in published.stderr
    assert not (paths.RUNS / 'bundle-001' / 'training.json').exists()
