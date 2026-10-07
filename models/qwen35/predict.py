"""Steps 12 and 13: Qwen3.5-9B readers (single strip and nine-view), pinned base + one adapter package per fold.

    python -m models.qwen35.predict --role qwen35_strip --release bundle-001 --folds 0-4 --rows test
    python -m models.qwen35.predict --role qwen35_nine  --release bundle-001 --folds 0-4 --rows all

Normally started through scripts/12_qwen35_strip.sh and scripts/13_qwen35_nine.sh, which set the GPU, the
deterministic environment and the log. Writes, per fold k and part (test | oof):
    <run dir>/predictions/<role>/<part>/f<k>.csv    ID,text  (raw model text, no clean-up)
    <run dir>/predictions/<role>/<part>/f<k>.json   sidecar: role, fold, release, recipe hash, weights,
                                                    inputs, rows, CSV SHA-256, decode counts, times
    <run dir>/work/<role>/<part>/f<k>.details.jsonl per-row diagnostics (tokens, scores, guard, fallback)
where <run dir> is common.paths.run_dir(release). Test rows follow Test.csv order; oof rows are fold k's
held-out rows in Train.csv order. An output that already verifies (same recipe, weights, reader code, inputs
and rows; a full output also covers any --limit) is kept unless --force. With --limit the output is a smoke
artifact (sidecar "smoke": true), never a submission input. With --ids FILE only the listed rows are decoded
(in the part's order); the output is partial (sidecar "partial": true) and each of its texts equals what a
full run writes for that row (rows are decoded one at a time, independently). This reader never returns
"no answer": every row gets the decoded text (sidecar "no_answer" is always empty).

Rows are decoded one at a time; each finished row is appended to a work file
(<run dir>/work/<role>/<part>/f<k>.jsonl), so an interrupted run resumes where it stopped. A finished row
is reused only with the same recipe, weights, reader code (CODE_FILES) and row inputs. Rows that hit the
256-token cap without a repeating tail are decoded again greedily in a fresh process, after the beam pass
of the fold has finished and released the GPU.

--package-dir decodes with an adapter package folder outside the release (models.qwen35.train evaluates
its endpoint this way); the base still comes from the role's weights manifest. Such a decode must name
--output-dir, a folder outside every run folder's own outputs (the trainer uses train/<role>_f<k>/heldout/),
which receives its predictions/, work/ and logs/: it never writes into the release's predictions. Its
sidecar is marked "development", and the combination step (20) never uses it.

The nine-view reader needs the six windows of every row: step 03's verified <run dir>/views/<part>.jsonl
(shared geometry, preprocessing/views.py, built from step 02's word cuts); no other source is accepted.

With several GPUs visible (--gpus 0,2), folds are spread over them, one process per GPU.
"""
import argparse
import gc
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from models.qwen35 import model as qwen_model  # sets the deterministic CUDA environment first

import yaml

from common import data, paths, provenance
from common.cli import parts as parts_for, read_ids, step_parser
from common.data import fold_ids, test_ids
from common.io import atomic_write_bytes, read_csv, read_json, sha256, write_csv, write_json, write_jsonl
from common.progress import StepLog, now
from common.provenance import canonical_hash

ROLES = {
    'qwen35_strip': {'step': '12_qwen35_strip', 'view': 'strip'},
    'qwen35_nine': {'step': '13_qwen35_nine', 'view': 'nine'},
}
PACKAGES = ('torch', 'torchvision', 'transformers', 'tokenizers', 'peft', 'safetensors', 'flash-linear-attention',
            'causal-conv1d', 'triton', 'pillow', 'numpy')
CSV_HEADER = ['ID', 'text']
CODE_FILES = ('model.py', 'predict.py', 'prompts.py', 'render.py')   # the code that turns a row into text


# ----------------------------------------------------------------------------------------- configuration

def code_sha256():
    return provenance.reader_code('qwen35')


def load_recipe(role):
    path = paths.CONFIGS / 'recipes' / f'{role}.yaml'
    recipe = yaml.safe_load(path.read_text(encoding='utf-8'))
    check_recipe(recipe, role)
    # The train section (models/qwen35/train.py) does not change decoding, so it is left out of the hash.
    return recipe, path, canonical_hash({k: v for k, v in recipe.items() if k != 'train'})


def check_recipe(r, role):
    """The code implements one decoding policy; refuse recipe values it does not implement."""
    view = ROLES[role]['view']
    fixed = {
        ('role',): role, ('family',): 'qwen35', ('view',): view, ('prompt',): view,
        ('base', 'repo'): 'Qwen/Qwen3.5-9B', ('base', 'revision'): 'c202236235762e1c871ad0ccb60c8ee5ba337b9a',
        ('base', 'name'): 'Qwen--Qwen3.5-9B@c2022362', ('base', 'dtype'): 'bfloat16',
        ('package', 'format'): 'adapter', ('package', 'dtype'): 'float32',
        ('package', 'lora_rank'): 32, ('package', 'lora_alpha'): 32,
        ('render', 'grid'): 32, ('render', 'resample'): 'lanczos', ('render', 'pad'): 'centred_border_median',
        ('render', 'height'): 160, ('render', 'width_cap'): 5120,
        ('decode', 'num_beams'): 4, ('decode', 'max_new_tokens'): 256, ('decode', 'length_penalty'): 1.0,
        ('decode', 'early_stopping'): False, ('decode', 'sampling'): False, ('decode', 'physical_batch'): 1,
        ('decode', 'precision'): 'bf16_autocast_fp32_adapter', ('decode', 'attention'): 'sdpa',
        ('decode', 'context_limit'): 16384,
        ('decode', 'guard', 'min_repeats'): 3, ('decode', 'guard', 'max_period'): 60,
        ('decode', 'fallback', 'num_beams'): 1, ('decode', 'fallback', 'fresh_process'): True,
        ('determinism', 'seed'): 20260811, ('determinism', 'cublas_workspace_config'): ':4096:8',
        ('determinism', 'deterministic_algorithms'): True, ('determinism', 'tf32'): False,
        ('determinism', 'cpu_threads'): 1,
    }
    if view == 'nine':
        from preprocessing import views
        fixed.update({('render', 'detail_height'): 448, ('render', 'detail_width_cap'): 1792,
                      ('render', 'windows', 'count'): views.COUNT, ('render', 'windows', 'policy'): views.METHOD,
                      ('render', 'windows', 'overlap'): views.OVERLAP,
                      ('render', 'filters'): ['illumination_flat', 'ink_residual']})
    for keys, expected in fixed.items():
        value = r
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        if value != expected:
            raise ValueError(f"recipe {role}: {'.'.join(keys)} must be {expected!r}, found {value!r}")


def package_files(directory):
    """File list of an adapter package folder outside the release manifest (a training endpoint)."""
    descriptor_path = Path(directory) / 'adaptation.json'
    weights = read_json(descriptor_path)['weights']
    return [{'path': weights['file'], 'bytes': weights['bytes'], 'sha256': weights['sha256']},
            {'path': 'adaptation.json', 'bytes': descriptor_path.stat().st_size, 'sha256': sha256(descriptor_path)}]


def weights_manifest(role, release=None):
    """The role's weights manifest fragment for ``release`` (models/releases.py); the published one without."""
    from models import releases
    return read_json(releases.fragment_file(release, role))


def fetch_command(role, release=None):
    """The command that downloads (or, for a release built by run_training.sh, verifies) this role's base and
    packages. The Qwen3.5 base is a base the readers load on (not a training-only starting point), so the
    plain release download fetches it: no --training."""
    return f'bash scripts/01_get_weights.sh --release {weights_manifest(role, release).get("release")}'


def require_files(directory, files, fetch):
    """Fail early, naming the command that fetches them, when listed weight files are absent (sizes and
    SHA-256 are checked when the reader loads them)."""
    missing = [f['path'] for f in files if not (Path(directory) / Path(f['path']).name).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} of {len(files)} weight files are missing in {directory} '
                                f'(first: {missing[0]}); fetch them with: {fetch}')


def weights_for(weights_release, role, fold, recipe, package_dir=None, allow_smoke=False):
    """(base dir, base files, package dir, package files) from the release's manifest fragment of the role
    (models/releases.py); with package_dir ('{fold}' is replaced by the fold), the package comes from that folder
    instead. A smoke release (bounded training) is read only with ``allow_smoke`` (a --limit run)."""
    from models import releases
    manifest = weights_manifest(role, weights_release)
    if package_dir is None and manifest.get('release') != weights_release:
        raise ValueError(f"weights manifest for {role} describes release {manifest.get('release')!r}, "
                         f"not {weights_release!r}")
    if package_dir is None:
        releases.check_smoke(manifest, allow_smoke)
    base = manifest['upstream'][0]
    if (base['repo'], base['revision'], base['name']) != (recipe['base']['repo'], recipe['base']['revision'],
                                                          recipe['base']['name']):
        raise ValueError('the weights manifest names another base than the recipe')
    if package_dir is not None:
        directory = Path(str(package_dir).format(fold=fold))
        return paths.UPSTREAM / base['name'], base['files'], directory, package_files(directory)
    entry = next((f for f in manifest['folds'] if f['fold'] == fold), None)
    if entry is None:
        raise KeyError(f'fold {fold} is not in the {role} weights manifest')
    return paths.UPSTREAM / base['name'], base['files'], paths.release_dir(weights_release) / role / f'f{fold}', entry['files']


# ----------------------------------------------------------------------------------------- rows and inputs

def expected_ids(part, fold):
    return list(test_ids()) if part == 'test' else fold_ids(fold)


def load_windows(release, part, ids, smoke):
    """{ID: views record} (width, height, edges, six windows, dropped cuts) and a description of the source:
    step 03's verified views file (preprocessing/views.py), built from the run's step-02 cuts."""
    from preprocessing import views
    _, records = views.load_views(release, part, allow_smoke=smoke)
    path = views.views_dir(release) / f'{part}.jsonl'
    source = {'kind': 'views', 'method': views.METHOD, 'path': os.path.relpath(path, paths.ROOT),
              'sha256': sha256(path), 'stamp_sha256': sha256(path.with_suffix('.json'))}
    missing = [i for i in ids if i not in records]
    if missing:
        raise KeyError(f'{len(missing)} requested rows have no windows in {source["path"]} (first: {missing[0]})')
    return records, source


def row_input(view, row_id, windows):
    """What a row's output depends on besides the image, recipe and weights."""
    if view == 'strip':
        return {'image_sha256': data.image_sha256(row_id)}
    w = windows[row_id]
    return {'image_sha256': data.image_sha256(row_id), 'width': w['width'], 'height': w['height'], 'windows': [list(x) for x in w['windows']]}


# ----------------------------------------------------------------------------------------- verification

def check_output_dir(release, output_dir):
    """A --package-dir decode writes under its own folder, never into a run folder's outputs."""
    out, runs = Path(output_dir).resolve(), paths.RUNS.resolve()
    if out in (paths.run_dir(release).resolve(), runs) or out.parent == runs:
        raise ValueError(f'--output-dir {output_dir} is a run folder; a decode with a package outside the '
                         'release must write elsewhere (for example the training run folder)')


def output_paths(release, role, part, fold, output_dir=None):
    """CSV and sidecar of one (role, part, fold): in the run folder, or under output_dir (--package-dir)."""
    if output_dir is None:
        csv_path = paths.predictions_file(release, role, part, fold)
    elif part in ('test', 'oof'):
        csv_path = Path(output_dir) / 'predictions' / role / part / f'f{fold}.csv'
    else:
        raise ValueError(part)
    return csv_path, csv_path.with_suffix('.json')


def work_dir(release, role, part, output_dir=None):
    return (paths.run_dir(release) if output_dir is None else Path(output_dir)) / 'work' / role / part


def existing_satisfies(release, role, part, fold, requested, full_ids, binding, inputs_of, output_dir=None):
    """True when the saved output verifies and covers the requested rows (a full output covers any --limit)."""
    csv_path, side_path = output_paths(release, role, part, fold, output_dir)
    if not csv_path.is_file() or not side_path.is_file():
        return False
    try:
        side = read_json(side_path)
        if (side.get('release') != release
                or side.get('release_signature') != provenance.release_signature(release, role)):
            return False
        if side.get('status') != 'complete' or sha256(csv_path) != side.get('csv_sha256'):
            return False
        for key in ('role', 'fold', 'part', 'recipe_sha256', 'weights_digest', 'code_sha256'):
            if side.get(key) != binding[key]:
                return False
        ids = [r['ID'] for r in read_csv(csv_path)]
        present = set(ids)
        if len(ids) != side.get('rows') or ids != [i for i in full_ids if i in present] or not present >= set(requested):
            return False
        return canonical_hash([[i, inputs_of(i)] for i in ids]) == side.get('inputs_sha256')
    except (KeyError, ValueError, OSError):
        return False


# ----------------------------------------------------------------------------------------- decoding

class WorkFile:
    """Append-only per-row results of one (fold, part). A row is reused only when its own binding (recipe,
    weights, reader code, row inputs) matches, so a resumed run may change --limit without losing finished rows.

    A stop during an append (killed process, power loss) can leave the last line cut short, even inside a
    multi-byte character. On the next start that line is dropped (its row is decoded again) and the file is
    rewritten to end on a complete line; every finished row before it is kept. A damaged line elsewhere
    stops the run."""

    def __init__(self, path, force):
        self.path = path
        self.done = {}
        if force and path.exists():
            path.unlink()
        if path.exists():
            self._load()
        path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self):
        lines = self.path.read_bytes().split(b'\n')
        tail = lines.pop()  # b'' when the file ends with a newline; otherwise a line whose append did not finish
        candidates = lines + ([tail] if tail else [])
        kept = []
        for number, line in enumerate(candidates, start=1):
            if not line.strip():
                continue
            try:  # bytes are decoded per line: a cut can also split a multi-byte character
                item = json.loads(line.decode('utf-8'))
                key, result = (item['stage'], item['ID'], item['binding']), item['result']
            except (ValueError, KeyError, TypeError):
                if tail and number == len(candidates):
                    print(f'{self.path}: dropped a last line cut short by an interruption; '
                          'its row is decoded again', flush=True)
                    break
                raise ValueError(f'{self.path}: line {number} is damaged; delete this file '
                                 '(its rows are then decoded again)') from None
            self.done[key] = result
            kept.append(line)
        if tail:  # end the file on a complete line before anything else is appended to it
            atomic_write_bytes(self.path, b''.join(line + b'\n' for line in kept))

    def get(self, stage, row_id, binding):
        return self.done.get((stage, row_id, binding))

    def add(self, stage, row_id, binding, result):
        self.done[(stage, row_id, binding)] = result
        line = json.dumps({'binding': binding, 'stage': stage, 'ID': row_id, 'result': result},
                          ensure_ascii=False) + '\n'
        with open(self.path, 'a', encoding='utf-8') as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())


def views_for(row_id, view, recipe, inputs):
    from PIL import Image
    from models.qwen35.render import render
    path = paths.image_path(row_id)
    if not path.is_file():
        raise FileNotFoundError(f'image missing: {path} (run scripts/00_get_data.sh)')
    with Image.open(path) as im:
        image = im.convert('RGB')
    windows = None
    if view == 'nine':
        if [image.width, image.height] != [inputs['width'], inputs['height']]:
            raise ValueError(f'windows of row {row_id} were made for a {inputs["width"]}x{inputs["height"]} image, '
                             f'the image is {image.width}x{image.height}')
        windows = inputs['windows']
    return render(image, view, recipe['render'], windows)


class Job:
    """One (fold, part) of one role: requested rows, their inputs and bindings."""

    def __init__(self, args, recipe_hash, weights_digest, code_hash, fold, part, view, smoke_ok):
        self.fold, self.part, self.view = fold, part, view
        self.full_ids = expected_ids(part, fold)
        if args.wanted is not None:                       # --ids: the listed rows of this part, in part order
            self.requested = [i for i in self.full_ids if i in args.wanted]
        else:
            self.requested = self.full_ids[:args.limit] if args.limit else self.full_ids
        self.windows, self.source = {}, None
        if view == 'nine':
            self.windows, self.source = load_windows(args.release, part, self.requested, smoke_ok)
        self.binding = {'role': args.role, 'fold': fold, 'part': part, 'recipe_sha256': recipe_hash,
                        'weights_digest': weights_digest, 'code_sha256': code_hash}
        self.recipe_hash, self.weights_digest, self.code_hash = recipe_hash, weights_digest, code_hash
        self.work = None
        self.decoded_now = 0

    def inputs_of(self, row_id):
        return row_input(self.view, row_id, self.windows)

    def dropped_cuts(self, row_id):
        return self.windows[row_id].get('dropped_cuts', 0) if self.view == 'nine' else 0

    def row_binding(self, row_id):
        return canonical_hash({'recipe_sha256': self.recipe_hash, 'weights_digest': self.weights_digest,
                               'code_sha256': self.code_hash, 'input': self.inputs_of(row_id)})


def beam_pass(reader, job, recipe, log, label):
    """Beam-4 answers for every requested row (reusing finished rows of the work file)."""
    import torch
    log.begin(f'{label} beam', len(job.requested))
    seconds, decoded = 0.0, 0
    for row_id in job.requested:
        binding = job.row_binding(row_id)
        if job.work.get('beam', row_id, binding) is None:
            started = time.monotonic()
            views = views_for(row_id, job.view, recipe, job.inputs_of(row_id))
            result = reader.read(views)
            result['seconds'] = round(time.monotonic() - started, 3)
            seconds += result['seconds']
            decoded += 1
            job.work.add('beam', row_id, binding, result)
        log.peak_gpu_memory = torch.cuda.max_memory_reserved()
        log.advance()
    return seconds, decoded


def fallback_pass(reader, job, recipe, log, label):
    """Greedy answers for the beam rows that ended capped without a repeating tail (fresh process only)."""
    pending = [i for i in job.requested if job.work.get('beam', i, job.row_binding(i))['needs_fallback']
               and job.work.get('fallback', i, job.row_binding(i)) is None]
    log.begin(f'{label} fallback', len(pending))
    for row_id in pending:
        started = time.monotonic()
        views = views_for(row_id, job.view, recipe, job.inputs_of(row_id))
        result = reader.read(views, num_beams=recipe['decode']['fallback']['num_beams'])
        result['seconds'] = round(time.monotonic() - started, 3)
        job.work.add('fallback', row_id, job.row_binding(row_id), result)
        log.advance()
    return len(pending)


def run_fallback_process(args, fold, parts):
    """Run the greedy fallback for one fold's parts in a fresh process (same arguments, --fallback-pass)."""
    rows = parts[0] if len(parts) == 1 else 'all'
    argv = [sys.executable, '-u', '-m', 'models.qwen35.predict', '--role', args.role, '--release', args.release,
            '--folds', str(fold), '--rows', rows, '--workers', str(args.workers), '--fallback-pass']
    if args.limit:
        argv += ['--limit', str(args.limit)]
    if args.package_dir:
        argv += ['--package-dir', args.package_dir, '--output-dir', args.output_dir]
    if args.ids:
        argv += ['--ids', args.ids]
    log_dir = os.environ.get('STEP_LOG_DIR') or str(paths.run_dir(args.release) / 'logs' / ROLES[args.role]['step'])
    env = {**os.environ, 'STEP_LOG_DIR': f'{log_dir}/fallback-f{fold}'}
    print(f'fold {fold}: greedy fallback in a fresh process', flush=True)
    code = subprocess.run(argv, cwd=paths.ROOT, env=env).returncode
    if code:
        raise RuntimeError(f'fallback process for fold {fold} failed (exit {code})')


def finish(args, job, recipe, recipe_path, weights_release, package_dir, reader_info, log):
    """Merge beam and fallback answers, write CSV + sidecar + details, drop the work log."""
    rows, details = [], []
    counts = {'capped_rows': [], 'guarded_rows': [], 'fallback_rows': [], 'unresolved_cap_rows': [],
              'cuts_adjusted_rows': []}
    for row_id in job.requested:
        binding = job.row_binding(row_id)
        beam = job.work.get('beam', row_id, binding)
        item = {'ID': row_id, 'text': beam['text'], 'beam': beam}
        if beam['capped']:
            counts['capped_rows'].append(row_id)
        if beam['guard_changed']:
            counts['guarded_rows'].append(row_id)
        if job.dropped_cuts(row_id):
            counts['cuts_adjusted_rows'].append(row_id)
        if beam['needs_fallback']:
            greedy = job.work.get('fallback', row_id, binding)
            if greedy is None:
                raise RuntimeError(f'row {row_id} needs the greedy fallback but has no fallback result')
            item.update(text=greedy['text'], fallback=greedy)
            counts['fallback_rows'].append(row_id)
            if greedy['needs_fallback']:
                counts['unresolved_cap_rows'].append(row_id)
        rows.append([row_id, item['text']])
        details.append(item)
    csv_path, side_path = output_paths(args.release, args.role, job.part, job.fold, args.output_dir)
    write_csv(csv_path, CSV_HEADER, rows)
    details_path = work_dir(args.release, args.role, job.part, args.output_dir) / f'f{job.fold}.details.jsonl'
    write_jsonl(details_path, details)
    complete = len(job.requested) == len(job.full_ids)
    beams = [d['beam'] for d in details]
    timed = [b['seconds'] for b in beams if 'seconds' in b]
    sidecar = {
        'role': args.role, 'fold': job.fold, 'part': job.part, 'release': args.release,
        'status': 'complete', 'rows': len(job.requested), 'limit': args.limit,
        'smoke': not complete and args.ids is None, 'partial': not complete and args.ids is not None,
        'ids_file_sha256': sha256(args.ids) if args.ids else None,
        'csv': os.path.relpath(csv_path, paths.ROOT), 'csv_sha256': sha256(csv_path),
        'ids_sha256': canonical_hash(job.requested),
            'images_sha256': data.images_sha256(job.requested),
            'release_signature': provenance.release_signature(args.release, args.role),
        'recipe': os.path.relpath(recipe_path, paths.ROOT), 'recipe_sha256': job.recipe_hash,
        'code_sha256': job.code_hash,
        'weights_release': weights_release, 'weights': os.path.relpath(package_dir, paths.ROOT),
        'development': args.package_dir is not None,
        'weights_digest': job.weights_digest, 'adapter_state_sha256': reader_info.get('state_sha256'),
        'base': {'repo': recipe['base']['repo'], 'revision': recipe['base']['revision']},
        'inputs': job.source or {'kind': 'images only'},
        'inputs_sha256': canonical_hash([[i, job.inputs_of(i)] for i in job.requested]),
        'no_answer': [],
        'decode': {'num_beams': recipe['decode']['num_beams'], 'max_new_tokens': recipe['decode']['max_new_tokens'],
                   **counts},
        'details': os.path.relpath(details_path, paths.ROOT),
        'timing': {'load_seconds': reader_info.get('load_seconds'), 'rows_decoded_now': job.decoded_now,
                   'rows_reused': len(job.requested) - job.decoded_now, 'rows_timed': len(timed),
                   'seconds_per_row': round(sum(timed) / len(timed), 3) if timed else None},
        'peak_gpu_memory_bytes': reader_info.get('peak_gpu_memory_bytes'),
        'device': reader_info.get('device'), 'kernels': reader_info.get('kernels'),
        'started': reader_info.get('started'), 'finished': now(),
    }
    write_json(side_path, sidecar)
    try:
        log.output(csv_path, sidecar['csv_sha256'])
    except ValueError:   # run folder outside the repository (ROAD_RUN_DIR)
        log.metric(**{f'output:{csv_path}': sidecar['csv_sha256']})
    log.metric(**{f'f{job.fold}_{job.part}_rows': len(job.requested),
                  f'f{job.fold}_{job.part}_seconds_per_row': sidecar['timing']['seconds_per_row'],
                  f'f{job.fold}_{job.part}_peak_gpu_memory_bytes': sidecar['peak_gpu_memory_bytes']})
    job.work.path.unlink(missing_ok=True)
    print(f'{args.role} f{job.fold} {job.part}: {len(job.requested)} rows -> {sidecar["csv"]} '
          f'({job.decoded_now} decoded now, {len(job.requested) - job.decoded_now} reused from the work file; '
          f'{sidecar["timing"]["seconds_per_row"]} s/row; capped {len(counts["capped_rows"])}, '
          f'guarded {len(counts["guarded_rows"])}, fallback {len(counts["fallback_rows"])}, '
          f'unresolved {len(counts["unresolved_cap_rows"])})', flush=True)
    if counts['unresolved_cap_rows']:
        print(f'warning: {len(counts["unresolved_cap_rows"])} rows still end at the token cap after the greedy '
              f'fallback; their capped text is kept: {counts["unresolved_cap_rows"][:5]}', flush=True)


def make_reader(args, recipe, fold):
    import torch
    weights_release = args.release
    base_dir, base_files, package_dir, files = weights_for(weights_release, args.role, fold, recipe, args.package_dir,
                                                           allow_smoke=args.limit is not None)
    fetch = fetch_command(args.role, None if args.package_dir else weights_release)
    require_files(base_dir, base_files, fetch)
    if args.package_dir is None:
        require_files(package_dir, files, fetch)
    torch.cuda.reset_peak_memory_stats()
    reader = qwen_model.Reader(base_dir, base_files, package_dir, files, recipe)
    props = torch.cuda.get_device_properties(0)
    info = {'load_seconds': round(reader.load_seconds, 1), 'state_sha256': reader.state_sha256,
            'device': {'name': props.name, 'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')},
            'kernels': {k: v['module'] for k, v in reader.kernels['symbols'].items()}}
    print(f'{args.role} f{fold}: base + package loaded and verified in {reader.load_seconds:.1f}s on {props.name}',
          flush=True)
    return reader, info, weights_release, package_dir


# ----------------------------------------------------------------------------------------- one fold

def run_fold(args, recipe, recipe_path, recipe_hash, fold, log):
    import torch
    view = ROLES[args.role]['view']
    weights_release = args.release
    manifest_entry = weights_for(weights_release, args.role, fold, recipe, args.package_dir,
                                 allow_smoke=args.limit is not None)
    weights_digest = canonical_hash({'base': manifest_entry[1], 'package': manifest_entry[3]})
    jobs = []
    for part in parts_for(args.rows):
        job = Job(args, recipe_hash, weights_digest, args.code_sha256, fold, part, view,
                  smoke_ok=args.limit is not None)
        if not job.requested:
            print(f'{args.role} f{fold} {part}: no listed rows in this part; skipped', flush=True)
            continue
        if not args.force and existing_satisfies(args.release, args.role, part, fold, job.requested, job.full_ids,
                                                 job.binding, job.inputs_of, args.output_dir):
            print(f'{args.role} f{fold} {part}: verified output present ({len(job.requested)} requested rows); '
                  f'skipped', flush=True)
            continue
        job.work = WorkFile(work_dir(args.release, args.role, part, args.output_dir) / f'f{fold}.jsonl', args.force)
        jobs.append(job)
    if not jobs:
        return
    started = now()
    reader, info, weights_release, package_dir = make_reader(args, recipe, fold)
    info['started'] = started
    log.metric(**{f'f{fold}_load_seconds': info['load_seconds']})
    for job in jobs:
        _, job.decoded_now = beam_pass(reader, job, recipe, log, f'f{fold}/{job.part}')
    info['peak_gpu_memory_bytes'] = torch.cuda.max_memory_reserved()
    del reader   # free the GPU before a fallback process loads its own copy
    gc.collect()
    torch.cuda.empty_cache()
    needs = sorted({job.part for job in jobs for i in job.requested
                    if job.work.get('beam', i, job.row_binding(i))['needs_fallback']
                    and job.work.get('fallback', i, job.row_binding(i)) is None})
    if needs:
        run_fallback_process(args, fold, needs)
        for job in jobs:   # pick up the fallback results the fresh process appended
            job.work = WorkFile(job.work.path, force=False)
    for job in jobs:
        finish(args, job, recipe, recipe_path, weights_release, package_dir, info, log)


def run_fallback_only(args, recipe, recipe_hash, fold, log):
    """--fallback-pass: greedy decode of this fold's pending capped rows; appends to the work files."""
    view = ROLES[args.role]['view']
    weights_release = args.release
    manifest_entry = weights_for(weights_release, args.role, fold, recipe, args.package_dir,
                                 allow_smoke=args.limit is not None)
    weights_digest = canonical_hash({'base': manifest_entry[1], 'package': manifest_entry[3]})
    jobs = []
    for part in parts_for(args.rows):
        job = Job(args, recipe_hash, weights_digest, args.code_sha256, fold, part, view,
                  smoke_ok=args.limit is not None)
        if not job.requested:
            continue
        job.work = WorkFile(work_dir(args.release, args.role, part, args.output_dir) / f'f{fold}.jsonl', force=False)
        if any(job.work.get('beam', i, job.row_binding(i)) is None for i in job.requested):
            raise RuntimeError(f'fold {fold} {part}: the beam pass is incomplete; run the step normally')
        jobs.append(job)
    reader, _, _, _ = make_reader(args, recipe, fold)
    for job in jobs:
        fallback_pass(reader, job, recipe, log, f'f{fold}/{job.part}')


# ----------------------------------------------------------------------------------------- several GPUs

def spread_over_gpus(args, gpus):
    """One child process per GPU, folds dealt round-robin; returns {gpu: exit code}."""
    folds = list(args.folds)
    log_dir = os.environ.get('STEP_LOG_DIR') or str(paths.run_dir(args.release) / 'logs' / ROLES[args.role]['step'])
    children = []
    for n, gpu in enumerate(gpus):
        mine = folds[n::len(gpus)]
        if not mine:
            continue
        argv = [sys.executable, '-u', '-m', 'models.qwen35.predict', '--role', args.role, '--release', args.release,
                '--folds', ','.join(map(str, mine)), '--rows', args.rows, '--workers', str(args.workers)]
        if args.limit:
            argv += ['--limit', str(args.limit)]
        if args.force:
            argv.append('--force')
        if args.package_dir:
            argv += ['--package-dir', args.package_dir, '--output-dir', args.output_dir]
        if args.ids:
            argv += ['--ids', args.ids]
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': gpu, 'STEP_LOG_DIR': f'{log_dir}/gpu{gpu}'}
        child = subprocess.Popen(argv, cwd=paths.ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, bufsize=1)

        def relay(stream, tag=f'[gpu {gpu}] '):
            for line in stream:
                print(tag + line, end='', flush=True)

        thread = threading.Thread(target=relay, args=(child.stdout,), daemon=True)
        thread.start()
        children.append((gpu, child, thread))
        print(f'GPU {gpu}: folds {mine}, pid {child.pid}', flush=True)
    codes = {}
    for gpu, child, thread in children:
        codes[gpu] = child.wait()
        thread.join()
    return codes


def _terminated(signum, frame):
    raise SystemExit(128 + signum)


def main():
    p = step_parser('Qwen3.5-9B readers: strip (step 12) or nine-view (step 13).')
    p.add_argument('--role', required=True, choices=sorted(ROLES))
    p.add_argument('--package-dir', default=None,
                   help="decode with the adapter package in this folder (e.g. a training run's endpoint/; "
                        "'{fold}' is replaced by the fold) instead of the release's package; needs --output-dir")
    p.add_argument('--output-dir', default=None,
                   help='with --package-dir: folder for predictions/, work/ and logs/ (never a run folder, so the '
                        "release's own outputs are never replaced)")
    p.add_argument('--fallback-pass', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.limit is not None and args.limit <= 0:
        p.error('--limit must be positive')
    if bool(args.package_dir) != bool(args.output_dir):
        p.error('--package-dir and --output-dir go together: a package outside the release writes under its own '
                'folder, and release outputs go to the run folder')
    if args.output_dir:
        try:
            check_output_dir(args.release, args.output_dir)
        except ValueError as error:
            p.error(str(error))
        args.output_dir = str(Path(args.output_dir).resolve())   # child processes start in the repository root
    args.wanted = None
    if args.ids:
        if args.limit is not None:
            p.error('--ids and --limit cannot be combined')
        listed = read_ids(args.ids)
        known = set()
        for part in parts_for(args.rows):
            known.update(test_ids() if part == 'test' else [i for k in args.folds for i in fold_ids(k)])
        unknown = [i for i in listed if i not in known]
        if unknown:
            p.error(f'{len(unknown)} listed IDs are not rows of the requested parts/folds (first: {unknown[0]})')
        args.wanted = set(listed)
        args.ids = str(Path(args.ids).resolve())  # child processes start in the repository root
    recipe, recipe_path, recipe_hash = load_recipe(args.role)
    args.code_sha256 = code_sha256()
    gpus = [g.strip() for g in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') if g.strip()]
    if not gpus:
        p.error('no GPU visible: pass --gpus to the step script (or set CUDA_VISIBLE_DEVICES)')
    step = ROLES[args.role]['step']
    if args.output_dir and not os.environ.get('STEP_LOG_DIR'):   # logs stay with the outputs, not in the run folder
        os.environ['STEP_LOG_DIR'] = str(Path(args.output_dir) / 'logs' / step)
    signal.signal(signal.SIGTERM, _terminated)   # note an interruption in run.json; finished rows stay reusable
    extra = {'role': args.role, 'recipe_sha256': recipe_hash, 'code_sha256': args.code_sha256,
             'weights_release': args.release, 'package_dir': args.package_dir, 'output_dir': args.output_dir,
             'ids_file': args.ids, 'mode': 'fallback' if args.fallback_pass else 'decode'}
    with StepLog(args.release, step, packages=PACKAGES, extra=extra) as log:
        if args.fallback_pass:
            if len(gpus) != 1 or len(args.folds) != 1:
                raise SystemExit('--fallback-pass runs one fold on one GPU')
            run_fallback_only(args, recipe, recipe_hash, args.folds[0], log)
            return
        if len(gpus) > 1:
            codes = spread_over_gpus(args, gpus)
            log.metric(child_exit_codes=codes)
            if any(codes.values()):
                raise SystemExit(f'{step}: a GPU process failed: {codes}')
            return
        for fold in args.folds:
            run_fold(args, recipe, recipe_path, recipe_hash, fold, log)


if __name__ == '__main__':
    main()
