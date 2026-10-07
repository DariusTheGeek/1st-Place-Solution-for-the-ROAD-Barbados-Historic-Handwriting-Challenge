"""The training workflow behind run_training.sh: every model from its public base, then a new weight release.

    python -m scripts.train.stages --release NAME --gpus 0,1 [--folds 0-4] [--max-steps N] [--eval-limit N]
           [--resume] [--force] [--from STAGE] [--only STAGE] [--workers N]
    (normally through: bash run_training.sh ..., which logs this module to outputs/runs/<release>/logs/run_training/)

Stages, in order. Each one runs the scripts of scripts/ for the release, with --release <release>:

  data        scripts/00_get_data.sh: download and verify the competition images from configs/data.yaml
  bases       scripts/01_get_weights.sh --release <published> --training --bases-only: the public bases in
              weights/upstream/ (shared by every release), downloaded when missing, verified by SHA-256
  convnext    scripts/train/convnext_large.sh --fold K, K = 0-4 (the aligner needs every fold's model)
  align       scripts/train/align.sh --folds 0-4 --reader-dir outputs/runs/{release}/train/convnext_large_f{fold}/endpoint
              (in a run bounded by --max-steps: the published ConvNeXt models, see below)
  boundaries  scripts/train/crops.sh --folds <folds>, then count_short.sh, count_tall.sh and gap_finder.sh --fold K
              (K = 0-4: step 02 averages all five boundary finders)
  lm          scripts/train/lm_build.sh: the six character language models, checked against configs/kenlm.yaml
  cuts        scripts/train/release.sh --roles segmenter,convnext_large: a first, partial release, so that step 02
              loads the new word-boundary models; then scripts/02_cuts.sh and scripts/03_views.sh --rows oof
              --folds <folds>: the windows the nine-view trainers decode their held-out lines with
  models      scripts/train/<model>.sh --fold K for the other 7 models and every K in <folds>
  release     scripts/train/release.sh --folds <folds>: every model -> weights/releases/<release>/ and
              artifacts/manifests/<release>.json (scripts/train/make_release.py)

The trainers of a stage run as one job per GPU, spread over --gpus, longest first; the aligner and step 02 use
the first GPU; the other steps run on the CPU. A trainer whose run already reached its end (its own record says
so and every endpoint file matches the SHA-256 it lists) is skipped; an unfinished one is continued with --resume
where the trainer supports it. The other steps check their own outputs and skip work that already verifies, so
rerunning the same command after any stop continues where it stopped. --force redoes the stages named with
--only or --from (each trainer starts over; its old run folder is kept under a new name).

Every step logs to outputs/runs/<release>/logs/<step>/; this module's own progress, heartbeat and run.json go to
logs/run_training/. A stop request (Ctrl-C or SIGTERM to run_training.sh) reaches every running job once: the
trainers write a checkpoint and stop (exit 75), and so does this module.

The release name must be new or one that run_training.sh started (outputs/runs/<release>/training.json); the
published release (configs/pipeline.yaml), any release with another manifest and any folder that run_training.sh
did not create are refused. Bounded runs (--max-steps N or --eval-limit N; with --max-steps the held-out decodes
default to the first 4 rows of each fold) build a smoke release: marked "smoke" in training.json, in every
fragment and in the manifest, so that its models are read only by bounded (--limit) runs and it never feeds a
submission. The bounded settings of a release never change after its first run. A ConvNeXt model trained for a
few updates does not yet read the spaces between words (after 600 updates the aligner still accepts none of its
word boundaries), and the boundary finders and word-span crops train only on accepted ones; so a run bounded by
--max-steps aligns its training lines with the published release's ConvNeXt models (each held out on its fold,
as its manifest fragment shows), which stage "bases" then also fetches (scripts/01_get_weights.sh --roles).
"""
import argparse
from collections import deque
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time

import yaml

from common import data, paths
from common.io import read_json, write_json
from common.progress import INTERRUPTED_EXIT, now

STAGES = ('data', 'bases', 'convnext', 'align', 'boundaries', 'lm', 'cuts', 'models', 'release')
STAGE_TEXT = {
    'data': 'competition files and verified line images',
    'bases': 'public base models',
    'convnext': 'ConvNeXt CTC model, 5 folds',
    'align': 'aligner: word boundaries of the training lines, from held-out ConvNeXt models',
    'boundaries': 'word-span crops, word counters, boundary finders (5 folds)',
    'lm': 'character language models',
    'cuts': 'word boundaries and views of the held-out lines, for the nine-view models',
    'models': 'the other 7 models, one run per fold of --folds',
    'release': 'weights/releases/<release>/ and artifacts/manifests/<release>.json',
}
READER_DIR = 'outputs/runs/{release}/train/convnext_large_f{fold}/endpoint'
MARKER = 'training.json'             # outputs/runs/<release>/training.json: written by this module only
LOCK = '.run_training.lock'
BUILT_BY = 'run_training.sh'
DEFAULT_EVAL_LIMIT = 4               # held-out rows decoded per fold in a bounded (--max-steps) run
NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*')
OTHER_MODELS = ('qwen3vl_strip', 'qwen3vl_nine', 'qwen35_strip', 'qwen35_nine', 'lighton_strip', 'lighton_nine',
                'kraken_medium')
ROLES = OTHER_MODELS + ('convnext_large', 'segmenter')
SEGMENTER_MODELS = ('count_short', 'count_tall', 'gap_f0', 'gap_f1', 'gap_f2', 'gap_f3', 'gap_f4')


class StageError(Exception):
    """A stage could not finish; the message says what to do."""


class NotFinished(Exception):
    """A trainer's run has not (verifiably) reached its end."""


# ----------------------------------------------------------------------------------------------
# trainers and their records
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Trainer:
    script: str              # scripts/train/<script>
    kind: str                # layout of the run's records: ctc | kraken | lighton | qwen3vl | qwen35
    hours: float             # rough time of one run on one RTX A6000 (orders the GPU queue, longest first)
    eval_flag: str = None    # the trainer's flag for a bounded held-out decode


TRAINERS = {
    'convnext_large': Trainer('convnext_large.sh', 'ctc', 1.0),
    'count_short': Trainer('count_short.sh', 'ctc', 1.25),
    'count_tall': Trainer('count_tall.sh', 'ctc', 0.35),
    'gap': Trainer('gap_finder.sh', 'ctc', 2.8),
    'qwen3vl_strip': Trainer('qwen3vl_strip.sh', 'qwen3vl', 3.2, '--eval-limit'),
    'qwen3vl_nine': Trainer('qwen3vl_nine.sh', 'qwen3vl', 21.0, '--eval-limit'),
    'qwen35_strip': Trainer('qwen35_strip.sh', 'qwen35', 2.1, '--eval-limit'),
    'qwen35_nine': Trainer('qwen35_nine.sh', 'qwen35', 14.0, '--eval-limit'),
    'lighton_strip': Trainer('lighton_strip.sh', 'lighton', 3.5, '--eval-rows'),
    'lighton_nine': Trainer('lighton_nine.sh', 'lighton', 14.0, '--eval-rows'),
    'kraken_medium': Trainer('kraken_medium.sh', 'kraken', 2.0, '--eval-rows'),
}


@dataclass(frozen=True)
class Job:
    """One training run: its folder outputs/runs/<release>/train/<name>/ and the release role it belongs to."""
    name: str
    role: str
    trainer: str
    fold: int = None         # held-out fold; None for the word counters (trained on every fold)

    @property
    def spec(self):
        return TRAINERS[self.trainer]

    @property
    def step(self):
        """The trainer's step name (its log folder logs/<step>/)."""
        return f'train_{self.name}'

    def run_dir(self, release):
        return paths.run_dir(release) / 'train' / self.name

    def folder(self):
        """Its folder in the release, relative to weights/releases/<release>/."""
        return f'segmenter/{self.name}' if self.role == 'segmenter' else f'{self.role}/f{self.fold}'


def convnext_jobs():
    return [Job(f'convnext_large_f{k}', 'convnext_large', 'convnext_large', k) for k in data.FOLDS]


def boundary_jobs():
    return [Job('count_short', 'segmenter', 'count_short'), Job('count_tall', 'segmenter', 'count_tall')] + \
           [Job(f'gap_f{k}', 'segmenter', 'gap', k) for k in data.FOLDS]


def model_jobs(folds):
    return [Job(f'{role}_f{k}', role, role, k) for role in OTHER_MODELS for k in folds]


def role_jobs(role, folds):
    """The runs whose endpoints make one role of a release (word-boundary models and ConvNeXt: always all)."""
    if role == 'segmenter':
        return boundary_jobs()
    if role == 'convnext_large':
        return convnext_jobs()
    return [Job(f'{role}_f{k}', role, role, k) for k in folds]


@dataclass
class Settings:
    release: str
    max_steps: int = None
    eval_limit: int = None

    @property
    def smoke(self):
        return self.max_steps is not None or self.eval_limit is not None

    def bounded(self):
        return dict(max_steps=self.max_steps, eval_limit=self.eval_limit)


@dataclass
class Endpoint:
    """What a finished run left for the release, as its trainer listed it."""
    folder: Path             # the trainer's endpoint folder
    files: dict              # {file name: (bytes or None, sha256 or None)} as listed (None: not listed)
    step: int                # the update the endpoint was written at
    complete: bool           # the run went through its whole schedule
    record: Path             # the trainer's record that binds the endpoint
    heldout_rows: int = None  # held-out rows decoded at the end of the run (None: none)


_HASHES = {}


def file_sha256(path):
    """SHA-256 of a file, computed once per process for an unchanged file (path, size, modification time)."""
    stat = os.stat(path)
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _HASHES:
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 22), b''):
                h.update(chunk)
        _HASHES[key] = h.hexdigest()
    return _HASHES[key]


def _record(path):
    try:
        value = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        raise NotFinished(f'{shown(path)} is missing or unreadable') from None
    if not isinstance(value, dict):
        raise NotFinished(f'{shown(path)} is not a record')
    return value


def shown(path):
    return os.path.relpath(Path(path), paths.ROOT)


def heldout_rows(fold, limit):
    """Held-out rows a run decodes at its end: all of fold ``fold``'s rows, or the first ``limit``."""
    n = len(data.fold_ids(fold))
    return min(limit, n) if limit else n


def _end(max_steps, total, name):
    if not isinstance(total, int) or total < 1:
        raise NotFinished(f'{name}: its record names no schedule length')
    return total if max_steps is None else min(max_steps, total)


def _expect(summary, name, want, total, done, stopped):
    if summary.get('step') != want:
        raise NotFinished(f'{name}: at update {summary.get("step")} of {want} ({summary.get("status")})')
    if summary.get('status') != (done if want == total else stopped):
        raise NotFinished(f'{name}: status {summary.get("status")!r}')


def _ctc(job, s):
    """models/convnext/train.py runs (ConvNeXt, word counters, boundary finders): summary.json + endpoint/."""
    run = job.run_dir(s.release)
    summary = _record(run / 'summary.json')
    total = summary.get('total_steps')
    want = _end(s.max_steps, total, job.name)
    _expect(summary, job.name, want, total, 'complete', 'stopped')
    folder = run / 'endpoint'
    info, config = _record(folder / 'training.json'), _record(folder / 'config.json')
    digest, weights = (summary.get('endpoint') or {}).get('sha256'), config.get('weights') or {}
    if info.get('step') != want or info.get('weights_sha256') != digest or weights.get('sha256') != digest:
        raise NotFinished(f'{job.name}: endpoint/ does not match its training record')
    return Endpoint(folder, {weights['file']: (weights.get('bytes'), digest), 'config.json': (None, None)}, want,
                    want == total, folder / 'training.json')


def _kraken(job, s):
    """models/kraken/train.py runs: summary.json + endpoints/step-<N>/ (training.json binds the files)."""
    run = job.run_dir(s.release)
    summary = _record(run / 'summary.json')
    total = summary.get('updates')
    want = _end(s.max_steps, total, job.name)
    _expect(summary, job.name, want, total, 'completed', 'stopped')
    folder = run / 'endpoints' / f'step-{want:06d}'
    info = _record(folder / 'training.json')
    files = info.get('files') or {}
    if info.get('step') != want or info.get('binding_sha256') != summary.get('binding_sha256') \
            or info.get('fold') != job.fold or sorted(files) != ['codec.json', 'config.json', 'model.safetensors',
                                                                  'probe.npz']:
        raise NotFinished(f'{job.name}: {shown(folder)} does not match its training record')
    rows = None
    if want == total or s.eval_limit:
        evaluation = _record(run / 'evaluation' / f'step-{want:06d}.json')
        rows = evaluation.get('rows')
        if rows != heldout_rows(job.fold, s.eval_limit):
            raise NotFinished(f'{job.name}: the held-out evaluation of update {want} is missing')
    return Endpoint(folder, {n: (None, d) for n, d in files.items()}, want, want == total, folder / 'training.json',
                    rows)


def _lighton(job, s):
    """models/lighton/train.py runs: summary.json + endpoints/step-<N>/package.json."""
    run = job.run_dir(s.release)
    summary = _record(run / 'summary.json')
    total = summary.get('total_updates')
    want = _end(s.max_steps, total, job.name)
    _expect(summary, job.name, want, total, 'completed', 'stopped_at_max_steps')
    if summary.get('end_step') != want or summary.get('evaluation_rows_requested') != s.eval_limit:
        raise NotFinished(f'{job.name}: run with other bounded settings')
    rows = (summary.get('evaluation') or {}).get('rows')
    if rows != heldout_rows(job.fold, s.eval_limit):
        raise NotFinished(f'{job.name}: the held-out decode is missing')
    if not summary.get('endpoint'):
        raise NotFinished(f'{job.name}: no endpoint listed in its summary')
    folder = paths.ROOT / summary['endpoint']
    package = _record(folder / 'package.json')
    if package.get('step') != want or package.get('state_sha256') != summary.get('package_state_sha256'):
        raise NotFinished(f'{job.name}: {shown(folder)} does not match its run')
    files = {name: (info.get('bytes'), info.get('sha256')) for name, info in (package.get('files') or {}).items()}
    return Endpoint(folder, files, want, want == total, folder / 'package.json', rows)


def _qwen3vl(job, s):
    """models/qwen3vl/train.py runs: summary.json (endpoint files, held-out decode) + endpoint/."""
    run = job.run_dir(s.release)
    summary = _record(run / 'summary.json')
    total = summary.get('horizon')
    want = _end(s.max_steps, total, job.name)
    _expect(summary, job.name, want, total, 'complete', 'stopped')
    if summary.get('limit') != want:
        raise NotFinished(f'{job.name}: ended at another update')
    files = {f['name']: (f.get('bytes'), f.get('sha256')) for f in (summary.get('endpoint') or {}).get('files', [])}
    if sorted(files) != ['README.md', 'adapter_config.json', 'adapter_model.safetensors']:
        raise NotFinished(f'{job.name}: no endpoint listed in its summary')
    rows = (summary.get('heldout') or {}).get('rows')
    if rows != heldout_rows(job.fold, s.eval_limit):
        raise NotFinished(f'{job.name}: the held-out decode is missing')
    return Endpoint(run / 'endpoint', files, want, want == total, run / 'summary.json', rows)


def _qwen35(job, s):
    """models/qwen35/train.py runs: summary.json (endpoint files, held-out decode) + endpoint/."""
    run = job.run_dir(s.release)
    summary = _record(run / 'summary.json')
    total = summary.get('horizon')
    want = _end(s.max_steps, total, job.name)
    _expect(summary, job.name, want, total, 'complete', 'stopped')
    if summary.get('goal') != want:
        raise NotFinished(f'{job.name}: ended at another update')
    files = {f['path']: (f.get('bytes'), f.get('sha256')) for f in (summary.get('endpoint') or {}).get('files', [])}
    if sorted(files) != ['adaptation.json', 'adaptation.safetensors']:
        raise NotFinished(f'{job.name}: no endpoint listed in its summary')
    rows = None
    if want == total or s.eval_limit:
        rows = (summary.get('heldout') or {}).get('rows')
        if rows != heldout_rows(job.fold, s.eval_limit):
            raise NotFinished(f'{job.name}: the held-out decode is missing')
    return Endpoint(run / 'endpoint', files, want, want == total, run / 'summary.json', rows)


KINDS = dict(ctc=_ctc, kraken=_kraken, lighton=_lighton, qwen3vl=_qwen3vl, qwen35=_qwen35)


def recipe_binding(job):
    """Current recipe identity in the trainer's existing record format; no model-stack imports."""

    def read(name):
        return yaml.safe_load((paths.CONFIGS / 'recipes' / f'{name}.yaml').read_text(encoding='utf-8'))

    def digest(value):
        raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
        return hashlib.sha256(raw.encode('utf-8')).hexdigest()

    kind = job.spec.kind
    if kind == 'qwen3vl':
        train_path = paths.CONFIGS / 'recipes' / f'{job.role}_train.yaml'
        inference_path = paths.ROOT / read(job.role + '_train')['inference_recipe']
        return dict(inference_sha256=file_sha256(inference_path), train_sha256=file_sha256(train_path))
    recipe = read(job.role)
    if kind == 'ctc':
        value = recipe['training']
        if job.role == 'segmenter':
            value = value['gap_finder' if job.trainer == 'gap' else job.trainer]
    elif kind == 'qwen35':
        value = recipe
    elif kind == 'lighton':
        value = dict(training=read(job.role + '_train'), inference_sha256=digest(recipe))
    elif kind == 'kraken':
        training = {k: v for k, v in read(job.role + '_train').items() if k not in ('role', 'inference_recipe')}
        value = dict(model={k: recipe['model'][k] for k in ('architecture', 'variant')},
                     preprocess=recipe['preprocess'], inference=recipe['inference'], training=training)
    else:
        raise NotFinished(f'{job.name}: unknown recipe binding format')
    return dict(recipe_sha256=digest(value))


def check_recipe_binding(job, settings, found):
    run, kind = job.run_dir(settings.release), job.spec.kind
    if kind == 'ctc':
        saved = _record(found.record).get('bindings') or {}
    elif kind == 'kraken':
        saved = _record(found.record).get('binding') or {}
    elif kind == 'lighton':
        saved = _record(run / 'binding.json')
    elif kind == 'qwen3vl':
        saved = _record(run / 'config.json').get('recipes') or {}
    else:
        saved = _record(run / 'summary.json').get('bindings') or {}
    expected = recipe_binding(job)
    if any(saved.get(key) != value for key, value in expected.items()):
        raise NotFinished(f'{job.name}: saved training recipe differs from the current recipe; use --force '
                          'with the affected training stage')


def endpoint(job, settings, verify=True):
    """The endpoint of a finished run (``NotFinished`` otherwise). With ``verify`` every listed file is
    checked: a regular file with the listed size and SHA-256."""
    found = KINDS[job.spec.kind](job, settings)
    check_recipe_binding(job, settings, found)
    if verify:
        for name, (size, digest) in found.files.items():
            path = found.folder / name
            if path.is_symlink() or not path.is_file():
                raise NotFinished(f'{job.name}: {shown(path)} is missing')
            if size is not None and path.stat().st_size != int(size):
                raise NotFinished(f'{job.name}: {shown(path)} has another size than its record')
            if digest is not None and file_sha256(path) != digest:
                raise NotFinished(f'{job.name}: {shown(path)} differs from the SHA-256 its trainer listed')
    return found


def finished(job, settings):
    """``(True, endpoint)`` for a run that reached its end with verified files, else ``(False, reason)``."""
    try:
        return True, endpoint(job, settings)
    except NotFinished as reason:
        return False, str(reason)


def resume_flags(job, release, force):
    """The flags that continue a run where its trainer supports it (every trainer starts fresh without one)."""
    if force:
        return ['--force']
    run = job.run_dir(release)
    if job.spec.kind == 'lighton':      # --resume needs a verified checkpoint-<8 digits>/ of the run
        return ['--resume'] if any((p / 'ready.json').is_file() for p in run.glob('checkpoint-*')) else []
    if job.spec.kind == 'kraken':       # --resume needs checkpoints/step-*/; an earlier folder is kept by --force
        if any((p / 'ready.json').is_file() for p in run.glob('checkpoints/step-*')):
            return ['--resume']
        return ['--force'] if run.is_dir() and any(run.iterdir()) else []
    return ['--resume']                 # ctc, qwen3vl, qwen35: --resume starts fresh when nothing is saved


def job_command(job, settings, gpu, workers, force=False):
    cmd = ['bash', f'scripts/train/{job.spec.script}', '--release', settings.release, '--gpus', str(gpu),
           '--workers', str(workers)]
    if job.fold is not None:
        cmd += ['--fold', str(job.fold)]
    cmd += resume_flags(job, settings.release, force)
    if settings.max_steps is not None:
        cmd += ['--max-steps', str(settings.max_steps)]
    if settings.eval_limit is not None and job.spec.eval_flag:
        cmd += [job.spec.eval_flag, str(settings.eval_limit)]
    return cmd


# ----------------------------------------------------------------------------------------------
# releases this module may build
# ----------------------------------------------------------------------------------------------


def reader_dir(settings):
    """The fold readers of the aligner: this release's ConvNeXt models; the published ones in a run bounded by
    --max-steps (a few updates teach a ConvNeXt model no word boundary the aligner accepts)."""
    if settings.max_steps is not None:
        return f'weights/releases/{published_release()}/convnext_large/f{{fold}}'
    return READER_DIR


def published_release():
    """The release configs/pipeline.yaml names: the published one, never trained here."""
    return yaml.safe_load((paths.CONFIGS / 'pipeline.yaml').read_text(encoding='utf-8'))['release']


def folds_text(folds):
    return ','.join(str(k) for k in folds)


def marker_path(release):
    return paths.RUNS / release / MARKER


def check_release(settings, *, resume=False):
    """The marker of an earlier run (or None for a new release) after refusing every release this module may not
    write: a bad name, the published release, a release built another way and any folder it did not create."""
    release = settings.release
    if not NAME.fullmatch(release or '') or release.endswith('.json'):
        raise StageError(f'--release {release!r}: use letters, digits, ".", "_" and "-" (starting with a letter or '
                         'digit)')
    if release in (published_release(), 'parts', 'replay-reference') or re.search(r'-limit\d+$', release):
        raise StageError(f'--release {release}: that name belongs to the published release or to the inference '
                         'pipeline; training writes a new release: choose another name')
    marker = None
    if marker_path(release).is_file():
        marker = read_json(marker_path(release))
        if marker.get('built_by') != BUILT_BY or marker.get('release') != release:
            raise StageError(f'{shown(marker_path(release))} was not written by run_training.sh for {release}')
    manifest = paths.ARTIFACTS / 'manifests' / f'{release}.json'
    if manifest.is_file():
        repo = read_json(manifest).get('repository') or {}
        if repo.get('kind') != 'local' or repo.get('built_by') != BUILT_BY or marker is None:
            raise StageError(f'release {release} already exists ({shown(manifest)}) and was not built by '
                             'run_training.sh: choose another name')
    for folder in (paths.release_dir(release), paths.ARTIFACTS / 'manifests' / release, paths.RUNS / release):
        if folder.exists() and marker is None:
            raise StageError(f'{shown(folder)} exists but was not started by run_training.sh: choose another name')
    if marker is None:
        if resume:
            raise StageError(f'--resume: release {release} was never started by run_training.sh (no '
                             f'{shown(marker_path(release))})')
        return None
    if marker.get('bounded') != settings.bounded():
        bounded = marker.get('bounded') or {}
        given = ' '.join(f'--{k.replace("_", "-")} {v}' for k, v in bounded.items() if v is not None) or 'none'
        raise StageError(f'release {release} was started with the bounded settings {given}; rerun with exactly '
                         'those (or train a new release name)')
    return marker


def write_marker(settings, folds, marker):
    folds = sorted(set(folds) | set((marker or {}).get('folds', [])))
    record = dict(release=settings.release, built_by=BUILT_BY, created=(marker or {}).get('created') or now(),
                  updated=now(), bounded=settings.bounded(), smoke=settings.smoke, folds=folds)
    write_json(marker_path(settings.release), record)
    return record


def read_marker(release):
    """The marker of a release started by run_training.sh (StageError otherwise)."""
    path = marker_path(release)
    if not path.is_file():
        raise StageError(f'{shown(path)} is missing: release {release} was not started by run_training.sh')
    marker = read_json(path)
    if marker.get('built_by') != BUILT_BY or marker.get('release') != release:
        raise StageError(f'{shown(path)} was not written by run_training.sh for {release}')
    return marker


def settings_from_marker(marker):
    bounded = marker.get('bounded') or {}
    return Settings(marker['release'], bounded.get('max_steps'), bounded.get('eval_limit'))


def selected_stages(start=None, only=()):
    for name in [start, *only]:
        if name is not None and name not in STAGES:
            raise StageError(f'unknown stage {name!r}; stages: {", ".join(STAGES)}')
    if only:
        return [s for s in STAGES if s in only]
    return list(STAGES[STAGES.index(start):]) if start else list(STAGES)


# ----------------------------------------------------------------------------------------------
# running steps
# ----------------------------------------------------------------------------------------------


class Child:
    """One step script in its own session, so that a stop request reaches it exactly once (forwarded by us)."""

    def __init__(self, label, cmd, env, keep_fds=(), echo=True):
        self.label, self.cmd, self.echo = label, cmd, echo
        self.tail, self.log = deque(maxlen=40), None
        self.started = time.monotonic()
        self.proc = subprocess.Popen(cmd, cwd=paths.ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     start_new_session=True, pass_fds=tuple(keep_fds), text=True, errors='replace')
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        for line in self.proc.stdout:
            line = line.rstrip('\n')
            self.tail.append(line)
            match = re.search(r' log: tail -f (\S+)$', line) if self.log is None else None
            if match:
                self.log = match.group(1)
                if not self.echo:
                    print(f'[{self.label}] log: tail -f {self.log}', flush=True)
            if self.echo:
                print(f'[{self.label}] {line}', flush=True)

    def stop(self):
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass

    def wait(self):
        code = self.proc.wait()
        self.reader.join(timeout=10)
        return code


class Runner:
    def __init__(self, settings, gpus, folds, workers, force, log=None, status_every=60.0, lock_fd=None,
                 release_folds=None):
        self.settings, self.gpus, self.folds, self.workers = settings, list(gpus), tuple(folds), workers
        self.release_folds = tuple(release_folds or folds)    # every fold trained for the release so far
        self.force, self.log, self.status_every, self.lock_fd = force, log, status_every, lock_fd
        self.stopping = 0
        self.children = set()
        self.env = dict(os.environ, ROAD_RUN_DIR=str(paths.RUNS / settings.release))
        for name in ('STEP_LOG_DIR', 'STEP_ATTEMPT'):
            self.env.pop(name, None)

    @property
    def release(self):
        return self.settings.release

    def request_stop(self, signum=None, frame=None):
        """First request: stop starting jobs and pass the request on once; a second one is passed on again."""
        self.stopping += 1
        print(f'stop requested ({self.stopping}): passing it on to {len(self.children)} running job(s)', flush=True)
        for child in list(self.children):
            child.stop()

    def start(self, label, cmd, echo=True):
        if self.stopping:
            raise SystemExit(INTERRUPTED_EXIT)
        print(f'[{label}] {" ".join(cmd)}', flush=True)
        child = Child(label, cmd, self.env, () if self.lock_fd is None else (self.lock_fd,), echo)
        self.children.add(child)
        return child

    def step(self, label, cmd):
        """Run one step to its end (output shown live); StageError when it fails."""
        child = self.start(label, cmd)
        code = child.wait()
        self.children.discard(child)
        if self.stopping or code == INTERRUPTED_EXIT:
            raise SystemExit(INTERRUPTED_EXIT)
        if code != 0:
            raise StageError(f'{label} failed (exit {code}); log: {child.log or "see the output above"}')

    def trainers(self, stage, jobs):
        """Run the unfinished trainers of a stage, one per GPU, longest first; StageError when any fails."""
        todo, skipped = [], 0
        for job in jobs:
            done, why = (False, 'forced') if self.force else finished(job, self.settings)
            if done:
                skipped += 1
            else:
                print(f'[{stage}] {job.name}: to run ({why})', flush=True)
                todo.append(job)
        print(f'[{stage}] {len(jobs)} runs: {skipped} already finished, {len(todo)} to run on GPU(s) '
              f'{",".join(self.gpus)}', flush=True)
        if not todo:
            return
        todo.sort(key=lambda j: (-j.spec.hours, OTHER_MODELS.index(j.role) if j.role in OTHER_MODELS else -1,
                                 j.fold if j.fold is not None else -1))
        echo = len(self.gpus) == 1
        free, running, failed = list(self.gpus), {}, []
        if self.log is not None:
            self.log.begin(stage, len(todo))
        last_status = time.monotonic()
        while todo or running:
            while todo and free and not self.stopping:
                gpu, job = free.pop(0), todo.pop(0)
                cmd = job_command(job, self.settings, gpu, self.workers, self.force)
                running[gpu] = (job, self.start(f'{job.name} · GPU {gpu}', cmd, echo))
            time.sleep(0.5)
            for gpu, (job, child) in list(running.items()):
                code = child.proc.poll()
                if code is None:
                    continue
                child.wait()
                self.children.discard(child)
                del running[gpu]
                free.append(gpu)
                minutes = (time.monotonic() - child.started) / 60
                if code == 0:
                    ok, why = finished(job, self.settings)
                    if ok:
                        print(f'[{stage}] {job.name} finished in {minutes:.1f} min', flush=True)
                        if self.log is not None:
                            self.log.advance()
                        continue
                    code = f'0, but {why}'
                if code != INTERRUPTED_EXIT or not self.stopping:
                    failed.append((job, code, child))
                    print(f'[{stage}] {job.name} FAILED (exit {code}) after {minutes:.1f} min; last lines:', flush=True)
                    for line in child.tail:
                        print(f'    {line}', flush=True)
            if self.stopping and not running:
                break
            if running and time.monotonic() - last_status >= self.status_every:
                last_status = time.monotonic()
                self.status(stage, running, len(todo))
        if self.stopping:
            raise SystemExit(INTERRUPTED_EXIT)
        if failed:
            lines = '; '.join(f'{job.name} (exit {code}; log: {child.log or "n/r"})' for job, code, child in failed)
            raise StageError(f'stage {stage}: {len(failed)} run(s) failed: {lines}. Rerun the same command to '
                             'continue; a run whose inputs changed starts over with --force --only ' + stage)

    def status(self, stage, running, waiting):
        """A plain progress line per running job (its own heartbeat: phase, percent, ETA)."""
        if self.log is not None:
            self.log.event(force=True)
        for gpu, (job, child) in running.items():
            beat = paths.RUNS / self.release / 'logs' / job.step / 'heartbeat.json'
            detail = 'no heartbeat yet'
            try:
                b = read_json(beat)
                eta = b.get('eta_s')
                eta = f'{eta / 3600:.1f} h' if isinstance(eta, (int, float)) else 'unknown'
                detail = f'{b.get("phase")} {b.get("percent")}% ETA {eta}'
            except (OSError, ValueError):
                pass
            print(f'[{stage}] running {job.name} on GPU {gpu} for {(time.monotonic() - child.started) / 60:.0f} min: '
                  f'{detail}', flush=True)
        if waiting:
            print(f'[{stage}] {waiting} run(s) waiting for a free GPU', flush=True)


# ----------------------------------------------------------------------------------------------
# the stages
# ----------------------------------------------------------------------------------------------


def stage_commands(stage, settings, gpus, folds, workers, force=False, release_folds=None):
    """The step commands of a CPU or single-GPU stage, in order (the trainers of a stage are listed apart).
    ``release_folds``: every fold trained for the release so far (the release holds them all)."""
    r, w, f = settings.release, str(workers), folds_text(folds)
    again = ['--force'] if force else []
    first = str(gpus[0])
    if stage == 'data':
        return [('data', ['bash', 'scripts/00_get_data.sh', '--release', r, *again])]
    if stage == 'bases':
        steps = [('bases', ['bash', 'scripts/01_get_weights.sh', '--release', published_release(), '--training',
                            '--bases-only'])]
        if settings.max_steps is not None:     # the aligner of a bounded run reads the published ConvNeXt models
            steps.append(('bases (published ConvNeXt models)', ['bash', 'scripts/01_get_weights.sh', '--release',
                                                                published_release(), '--roles', 'convnext_large']))
        return steps
    if stage == 'align':
        return [('align', ['bash', 'scripts/train/align.sh', '--release', r, '--gpus', first, '--folds', '0-4',
                           '--workers', w, '--reader-dir', reader_dir(settings), *again])]
    if stage == 'boundaries':
        return [('crops', ['bash', 'scripts/train/crops.sh', '--release', r, '--gpus', '', '--folds', f, '--workers', w,
                           *again])]
    if stage == 'lm':
        return [('lm', ['bash', 'scripts/train/lm_build.sh', '--release', r, '--workers', w, *again])]
    if stage == 'cuts':
        return [('release (word-boundary models)', ['bash', 'scripts/train/release.sh', '--release', r, '--roles',
                                                   'segmenter,convnext_large', '--workers', w]),
                ('02_cuts', ['bash', 'scripts/02_cuts.sh', '--release', r, '--gpus', first, '--rows', 'oof', '--folds', f,
                             '--workers', w, *again]),
                ('03_views', ['bash', 'scripts/03_views.sh', '--release', r, '--rows', 'oof', '--folds', f, '--workers', w,
                              *again])]
    if stage == 'release':
        return [('release', ['bash', 'scripts/train/release.sh', '--release', r, '--folds',
                             folds_text(release_folds or folds), '--workers', w])]
    return []


def stage_jobs(stage, folds):
    if stage == 'convnext':
        return convnext_jobs()
    if stage == 'boundaries':
        return boundary_jobs()
    if stage == 'models':
        return model_jobs(folds)
    return []


def run_stage(runner, stage):
    for label, cmd in stage_commands(stage, runner.settings, runner.gpus, runner.folds, runner.workers, runner.force,
                                     runner.release_folds):
        runner.step(label, cmd)
    jobs = stage_jobs(stage, runner.folds)
    if jobs:
        runner.trainers(stage, jobs)


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog='run_training.sh', description='The training workflow behind run_training.sh '
                                                                   '(see: bash run_training.sh --help).')
    p.add_argument('--release', required=True)
    p.add_argument('--gpus', default='0', help='GPU indices, e.g. 0,1,2,3: one job per card')
    p.add_argument('--folds', default='0-4', type=data.parse_folds, help='folds of the 7 other models')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--max-steps', type=int, default=None)
    p.add_argument('--eval-limit', type=int, default=None)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--force', action='store_true')
    p.add_argument('--from', dest='start', default=None)
    p.add_argument('--only', action='append', default=[])
    p.add_argument('--check', action='store_true', help='check the flags and the release name only; write nothing')
    p.add_argument('--claim', action='store_true',
                   help='check, then mark a new release as started by run_training.sh (run_training.sh does this '
                        'before its log folder exists)')
    p.add_argument('--status-every', type=float, default=60.0, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    for name in ('max_steps', 'eval_limit'):
        value = getattr(args, name)
        if value is not None and value < 1:
            p.error(f'--{name.replace("_", "-")} must be at least 1')
    if args.max_steps is not None and args.eval_limit is None:
        args.eval_limit = DEFAULT_EVAL_LIMIT
    args.gpus = [g.strip() for g in str(args.gpus).split(',') if g.strip()]
    if not args.gpus or not all(g.isdigit() for g in args.gpus) or len(set(args.gpus)) != len(args.gpus):
        p.error('training needs GPUs: --gpus takes distinct GPU indices, e.g. 0 or 0,1,2,3')
    if args.force and not (args.start or args.only):
        p.error('--force redoes stages: name them with --only STAGE or --from STAGE')
    if args.workers < 1:
        p.error('--workers must be at least 1')
    return args


def main(argv=None):
    args = parse_args(argv)
    settings = Settings(args.release, args.max_steps, args.eval_limit)
    try:
        stages = selected_stages(args.start, args.only)
        marker = check_release(settings, resume=args.resume)
    except StageError as error:
        raise SystemExit(f'error: {error}') from None
    if args.check or args.claim:
        state = 'continues' if marker else 'starts'
        print(f'release {settings.release}: training {state}' + (' (bounded: a smoke release)' if settings.smoke else '')
              + f'; stages {", ".join(stages)}', flush=True)
        if args.claim and marker is None:
            write_marker(settings, args.folds, None)
        return 0

    run = paths.RUNS / settings.release
    run.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(run / LOCK, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f'error: another run_training.sh (or a job it started) is still running for release '
                         f'{settings.release}') from None
    os.set_inheritable(lock_fd, True)    # held by every job too: a rerun waits until the last one has stopped
    marker = write_marker(settings, args.folds, marker)

    from common.progress import StepLog
    runner = Runner(settings, args.gpus, args.folds, args.workers, args.force, status_every=args.status_every,
                    lock_fd=lock_fd, release_folds=marker['folds'])
    signal.signal(signal.SIGTERM, runner.request_stop)
    signal.signal(signal.SIGINT, runner.request_stop)
    extra = dict(stages=stages, gpus=args.gpus, folds=list(args.folds), bounded=settings.bounded(),
                 smoke=settings.smoke, force=args.force, marker=shown(marker_path(settings.release)))
    with StepLog(settings.release, 'run_training', packages=('PyYAML',), extra=extra) as log:
        runner.log = log
        if settings.smoke:
            print(f'bounded run: release {settings.release} is a smoke release (--max-steps {settings.max_steps}, '
                  f'--eval-limit {settings.eval_limit}); it never feeds a submission', flush=True)
        started = time.monotonic()
        for n, stage in enumerate(stages, 1):
            print(f'=== stage {STAGES.index(stage) + 1} {stage}: {STAGE_TEXT[stage]} ({n}/{len(stages)}; '
                  f'{(time.monotonic() - started) / 60:.1f} min elapsed)', flush=True)
            try:
                run_stage(runner, stage)
            except StageError as error:
                log.metric(failed_stage=stage)
                raise SystemExit(f'error: {error}') from None
            log.metric(**{f'stage_{stage}': 'done'})
        log.metric(finished_stages=stages)
    print(f'=== run_training finished: stages {", ".join(stages)} in {(time.monotonic() - started) / 3600:.2f} h',
          flush=True)
    if 'release' in stages:
        print(f'next: bash run_inference.sh --release {settings.release}'
              + (' --limit N (a smoke release is read only in bounded runs)' if settings.smoke else ''), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
