"""Steps 14 and 15: LightOnOCR-2 readers (single strip and nine-view), one complete checkpoint per fold.

    python -m models.lighton.predict --role lighton_strip --release bundle-001 --folds 0-4 --rows test
    python -m models.lighton.predict --role lighton_nine  --release bundle-001 --folds 0-4 --rows all

Normally started through scripts/14_lighton_strip.sh and scripts/15_lighton_nine.sh, which set the GPU and
the log. Writes, per fold k and part (test | oof):
    outputs/runs/<release>/predictions/<role>/<part>/f<k>.csv    ID,text  (raw model text, no clean-up)
    outputs/runs/<release>/predictions/<role>/<part>/f<k>.json   sidecar: role, fold, release, recipe hash,
                                                                 weights, inputs, rows, CSV SHA-256, times
Test rows follow Test.csv order; oof rows are fold k's held-out rows in Train.csv order. An output that
already verifies (same recipe, weights, reader code, inputs and rows) is kept unless --force. With --limit the output
is a smoke artifact (sidecar "smoke": true), never a submission input. With --ids FILE only the listed rows
are decoded (in the part's order); the output is partial (sidecar "partial": true) and each of its texts
equals what a full run writes for that row (rows are decoded one at a time, independently).

Rows are decoded one at a time; each finished row is appended to a work file
(outputs/runs/<release>/work/<role>/<part>/f<k>.jsonl), so an interrupted run resumes where it stopped
(a last line cut short by the stop is dropped and its row decoded again).

Nine-view rows need their word cuts: step 02's verified cuts/<part>.jsonl, read through the shared loader
(preprocessing/cuts.py). The six windows are computed from them with the shared nine-view geometry
(preprocessing/views.py, the same function step 03 uses). No other source of word cuts is accepted.

With several GPUs visible (--gpus 0,2), folds are spread over them, one process per GPU.
"""
import gc
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from models.lighton import model as lighton_model  # sets the deterministic CUDA environment first

import yaml

from common import data, paths, provenance
from common.cli import parts as parts_for, read_ids, step_parser
from common.data import fold_ids, test_ids
from common.io import atomic_write_bytes, read_json, sha256, write_csv, write_json
from common.progress import StepLog, now
from common.provenance import canonical_hash

ROLES = {
    'lighton_strip': {'step': '14_lighton_strip', 'view': 'strip'},
    'lighton_nine': {'step': '15_lighton_nine', 'view': 'nine'},
}
PACKAGES = ('torch', 'torchvision', 'transformers', 'tokenizers', 'safetensors', 'pillow', 'numpy')
CSV_HEADER = ['ID', 'text']


# ----------------------------------------------------------------------------------------- configuration

def code_sha256():
    return provenance.reader_code('lighton')


def load_recipe(role):
    path = paths.CONFIGS / 'recipes' / f'{role}.yaml'
    recipe = yaml.safe_load(path.read_text(encoding='utf-8'))
    check_recipe(recipe, role)
    return recipe, path, canonical_hash(recipe)


def check_recipe(r, role):
    """The code implements one decoding policy; refuse recipe values it does not implement."""
    fixed = {
        ('role',): role, ('family',): 'lighton', ('view',): ROLES[role]['view'],
        ('package', 'format'): 'full', ('package', 'dtype'): 'float32',
        ('render', 'grid'): 28, ('render', 'resample'): 'lanczos', ('render', 'pad_colour'): 'border_median',
        ('decode', 'physical_batch'): 1, ('decode', 'sampling'): False,
        ('decode', 'precision'): 'bf16_autocast_fp32_weights', ('decode', 'attention'): 'eager',
        ('decode', 'repair', 'physical_batch'): 1,
        ('determinism', 'cublas_workspace_config'): ':4096:8', ('determinism', 'deterministic_algorithms'): True,
        ('determinism', 'tf32'): False,
    }
    if r.get('view') == 'nine':
        from preprocessing import views
        fixed.update({('render', 'windows', 'count'): views.COUNT, ('render', 'windows', 'policy'): views.METHOD,
                      ('render', 'windows', 'overlap'): views.OVERLAP,
                      ('render', 'filters'): ['illumination_flat', 'ink_residual']})
    for keys, expected in fixed.items():
        value = r
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        if value != expected:
            raise ValueError(f"recipe {role}: {'.'.join(keys)} must be {expected!r}, found {value!r}")
    if r['processor']['longest_edge'] < r['render']['width_cap']:
        raise ValueError('processor longest_edge would shrink the rendered strip')


def weights_entry(weights_release, role, fold, allow_smoke=False):
    """(package directory, manifest entry) for one fold, from the release's manifest fragment of the role
    (models/releases.py). A smoke release (bounded training) is read only with ``allow_smoke`` (a --limit run)."""
    from models import releases
    manifest = read_json(releases.fragment_file(weights_release, role))
    if manifest.get('release') != weights_release:
        raise ValueError(f"weights manifest for {role} describes release {manifest.get('release')!r}, "
                         f"not {weights_release!r}")
    releases.check_smoke(manifest, allow_smoke)
    entry = manifest['folds'][str(fold)]
    directory = paths.release_dir(weights_release) / role / f'f{fold}'
    return directory, entry


# ----------------------------------------------------------------------------------------- rows and inputs

def expected_ids(part, fold):
    return list(test_ids()) if part == 'test' else fold_ids(fold)


class _WindowsFromCuts(dict):
    """Views records (shared preprocessing/views.row_views, as in step 03) computed on first use from cut records."""

    def __init__(self, raw):
        super().__init__()
        self.raw = raw

    def __missing__(self, row_id):
        from preprocessing import views
        value = views.row_views(self.raw[row_id])
        self[row_id] = value
        return value

    def __contains__(self, row_id):
        return row_id in self.raw

    def get(self, row_id, default=None):
        return self[row_id] if row_id in self.raw else default


def load_windows(release, part, smoke):
    """({ID: views record with width, height, windows, dropped_cuts}, source) for nine-view rows.

    The word cuts come from step 02's verified file through the shared loader (preprocessing/cuts.py:
    stamp, row coverage, cut-model files; a --limit cut file only for a --limit run). The six windows are
    computed from them with the shared nine-view geometry (preprocessing/views.py, row_views), the same
    function step 03 uses."""
    from preprocessing import cuts as cut_files, views
    geometry = {'method': views.METHOD, 'geometry_code_sha256': sha256(Path(views.__file__))}
    raw = cut_files.load_cuts(release, part, allow_smoke=smoke)
    directory = cut_files.cuts_dir(release)
    return _WindowsFromCuts(raw), {'kind': 'cuts', **geometry,
                                   'path': os.path.relpath(directory / f'{part}.jsonl', paths.ROOT),
                                   'jsonl_sha256': sha256(directory / f'{part}.jsonl'),
                                   'stamp_sha256': sha256(directory / f'{part}.json')}


def row_input(view, row_id, windows):
    """What a row's output depends on besides its image, the recipe and the weights."""
    if view == 'strip':
        return {'image_sha256': data.image_sha256(row_id)}
    if row_id not in windows:
        raise KeyError(f'no nine-view windows for row {row_id}')
    w = windows[row_id]
    return {'image_sha256': data.image_sha256(row_id), 'width': w['width'], 'height': w['height'], 'windows': [list(map(int, b)) for b in w['windows']]}


# ----------------------------------------------------------------------------------------- verification

def output_paths(release, role, part, fold):
    csv_path = paths.predictions_file(release, role, part, fold)
    return csv_path, csv_path.with_suffix('.json')


def work_path(release, role, part, fold):
    return paths.run_dir(release) / 'work' / role / part / f'f{fold}.jsonl'


def existing_satisfies(release, role, part, fold, requested, full_ids, binding, inputs_of):
    """True when the saved output verifies and covers the requested rows (a full output covers any --limit)."""
    csv_path, side_path = output_paths(release, role, part, fold)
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
        from common.io import read_csv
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
    weights, row inputs) matches, so a resumed run may change --limit without losing finished rows.

    A stop during an append (killed process, power loss) can leave the last line cut short. On the next
    start that line is dropped (its row is decoded again) and the file is rewritten to end on a complete
    line; every finished row before it is kept. A damaged line elsewhere stops the run."""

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
    from models.lighton.render import render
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
    views, _ = render(image, recipe['render'], view, windows)
    return views


def decode_rows(reader, rows, view, recipe, inputs_of, row_binding, work, log, label):
    """Beam pass over every row, then the greedy repair pass over unfinished rows. Returns {ID: result}."""
    import torch
    results = {}
    log.begin(f'{label} decode', len(rows))
    decode_seconds, decoded = 0.0, 0
    for row_id in rows:
        binding = row_binding(row_id)
        result = work.get('beam', row_id, binding)
        if result is None:
            started = time.monotonic()
            views = views_for(row_id, view, recipe, inputs_of(row_id))
            result = reader.read(views)
            result['seconds'] = round(time.monotonic() - started, 3)
            decode_seconds += result['seconds']
            decoded += 1
            work.add('beam', row_id, binding, result)
        results[row_id] = result
        log.peak_gpu_memory = torch.cuda.max_memory_reserved()
        log.advance()
    pending = [i for i in rows if results[i]['needs_repair']]
    if pending:
        log.begin(f'{label} repair', len(pending))
        for row_id in pending:
            binding = row_binding(row_id)
            fixed = work.get('repair', row_id, binding)
            if fixed is None:
                views = views_for(row_id, view, recipe, inputs_of(row_id))
                fixed = reader.repair(views)
                work.add('repair', row_id, binding, fixed)
            if fixed['needs_repair']:
                raise RuntimeError(f'row {row_id} is still unfinished after the greedy repair pass '
                                   f'({fixed["generated_tokens"]} tokens); no output is written')
            results[row_id] = {**results[row_id], 'text': fixed['text'], 'repaired': True,
                               'repair_generated_tokens': fixed['generated_tokens'],
                               'repair_capped': fixed['capped'], 'repair_guard_changed': fixed['guard_changed']}
            log.advance()
    return results, decode_seconds, decoded


# ----------------------------------------------------------------------------------------- one fold

def run_fold(args, recipe, recipe_path, recipe_hash, fold, log):
    import torch
    role, view = args.role, ROLES[args.role]['view']
    weights_release = args.release
    directory, entry = weights_entry(weights_release, role, fold, allow_smoke=args.limit is not None)
    weights_digest = canonical_hash(entry['files'])
    code = code_sha256()
    jobs = []
    for part in parts_for(args.rows):
        full_ids = expected_ids(part, fold)
        requested = full_ids[:args.limit] if args.limit else full_ids
        if args.wanted is not None:
            requested = [i for i in full_ids if i in args.wanted]
            if not requested:
                print(f'{role} f{fold} {part}: none of the listed IDs belongs to this part; nothing to do', flush=True)
                continue
        windows, window_source = ({}, None)
        if view == 'nine':
            windows, window_source = load_windows(args.release, part, smoke=bool(args.limit))
        inputs_of = (lambda c: (lambda i: row_input(view, i, c)))(windows)
        binding = {'role': role, 'fold': fold, 'part': part, 'recipe_sha256': recipe_hash,
                   'weights_digest': weights_digest, 'code_sha256': code}
        if not args.force and existing_satisfies(args.release, role, part, fold, requested, full_ids, binding,
                                                 inputs_of):
            print(f'{role} f{fold} {part}: verified output present ({len(requested)} requested rows); skipped',
                  flush=True)
            continue
        jobs.append((part, full_ids, requested, inputs_of, window_source, windows, binding))
    if not jobs:
        return
    reader_started = now()
    torch.cuda.reset_peak_memory_stats()
    reader = lighton_model.Reader(directory, entry, recipe)
    device = torch.cuda.get_device_properties(0)
    print(f'{role} f{fold}: package loaded and verified in {reader.load_seconds:.1f}s on {device.name}', flush=True)
    log.metric(**{f'f{fold}_load_seconds': round(reader.load_seconds, 1)})
    for part, full_ids, requested, inputs_of, window_source, windows, binding in jobs:
        started = now()
        inputs_hash = canonical_hash([[i, inputs_of(i)] for i in requested])
        row_binding = (lambda f: (lambda i: canonical_hash({'recipe_sha256': recipe_hash, 'weights_digest': weights_digest,
                                                            'code_sha256': code, 'input': f(i)})))(inputs_of)
        work = WorkFile(work_path(args.release, role, part, fold), args.force)
        results, seconds, decoded = decode_rows(reader, requested, view, recipe, inputs_of, row_binding,
                                                work, log, f'f{fold}/{part}')
        csv_path, side_path = output_paths(args.release, role, part, fold)
        write_csv(csv_path, CSV_HEADER, [[i, results[i]['text']] for i in requested])
        complete = len(requested) == len(full_ids)
        sidecar = {
            'role': role, 'fold': fold, 'part': part, 'release': args.release,
            'status': 'complete', 'rows': len(requested), 'limit': args.limit,
            'smoke': not complete and args.ids is None, 'partial': not complete and args.ids is not None,
            'ids_file_sha256': sha256(args.ids) if args.ids else None,
            'csv': os.path.relpath(csv_path, paths.ROOT), 'csv_sha256': sha256(csv_path),
            'ids_sha256': canonical_hash(requested),
            'images_sha256': data.images_sha256(requested),
            'release_signature': provenance.release_signature(args.release, role),
            'recipe': os.path.relpath(recipe_path, paths.ROOT), 'recipe_sha256': recipe_hash, 'code_sha256': code,
            'weights_release': weights_release, 'weights': os.path.relpath(directory, paths.ROOT),
            'weights_digest': weights_digest, 'weights_state_sha256': entry['state_sha256'],
            'weights_state_checked': reader.state_checked,
            'inputs': window_source or {'kind': 'images only'}, 'inputs_sha256': inputs_hash,
            'no_answer': [],
            'decode': {
                'num_beams': recipe['decode']['num_beams'], 'max_new_tokens': recipe['decode']['max_new_tokens'],
                'capped_rows': [i for i in requested if results[i]['capped']],
                'guarded_rows': [i for i in requested if results[i]['guard_changed']],
                'repaired_rows': [i for i in requested if results[i].get('repaired')],
                'dropped_cut_rows': [i for i in requested if windows.get(i, {}).get('dropped_cuts')],
            },
            'timing': {'load_seconds': round(reader.load_seconds, 1), 'rows_decoded_now': decoded,
                       'decode_seconds': round(seconds, 1),
                       'seconds_per_row': round(seconds / decoded, 3) if decoded else None},
            'peak_gpu_memory_bytes': torch.cuda.max_memory_reserved(),
            'device': {'name': device.name, 'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')},
            'started': started, 'reader_started': reader_started, 'finished': now(),
        }
        write_json(side_path, sidecar)
        try:
            log.output(csv_path, sidecar['csv_sha256'])
        except ValueError:  # run folder outside the repository (ROAD_RUN_DIR)
            log.metric(**{f'output {csv_path}': sidecar['csv_sha256']})
        log.metric(**{f'f{fold}_{part}_rows': len(requested),
                      f'f{fold}_{part}_seconds_per_row': sidecar['timing']['seconds_per_row'],
                      f'f{fold}_{part}_peak_gpu_memory_bytes': sidecar['peak_gpu_memory_bytes']})
        work.path.unlink(missing_ok=True)
        print(f'{role} f{fold} {part}: {len(requested)} rows -> {sidecar["csv"]} '
              f'({sidecar["timing"]["seconds_per_row"]} s/row, peak {sidecar["peak_gpu_memory_bytes"] / 2**30:.1f} GiB, '
              f'repaired {len(sidecar["decode"]["repaired_rows"])}, guarded {len(sidecar["decode"]["guarded_rows"])})',
              flush=True)
    del reader
    gc.collect()
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------- several GPUs

def spread_over_gpus(args, gpus):
    """One child process per GPU, folds dealt round-robin; returns the worst exit code."""
    folds = list(args.folds)
    log_dir = os.environ.get('STEP_LOG_DIR') or str(paths.run_dir(args.release) / 'logs' / ROLES[args.role]['step'])
    children = []
    for n, gpu in enumerate(gpus):
        mine = folds[n::len(gpus)]
        if not mine:
            continue
        argv = [sys.executable, '-u', '-m', 'models.lighton.predict', '--role', args.role, '--release', args.release,
                '--folds', ','.join(map(str, mine)), '--rows', args.rows, '--workers', str(args.workers)]
        if args.limit:
            argv += ['--limit', str(args.limit)]
        if args.force:
            argv.append('--force')
        if args.ids:
            argv += ['--ids', args.ids]
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': gpu, 'STEP_LOG_DIR': f'{log_dir}/process{n}-gpu{gpu}'}
        child = subprocess.Popen(argv, cwd=paths.ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, bufsize=1)

        def relay(stream, tag=f'[gpu {gpu}] '):
            for line in stream:
                print(tag + line, end='', flush=True)

        thread = threading.Thread(target=relay, args=(child.stdout,), daemon=True)
        thread.start()
        children.append((gpu, mine, child, thread))
        print(f'GPU {gpu}: folds {mine}, pid {child.pid}', flush=True)
    codes = {}
    for gpu, mine, child, thread in children:
        codes[gpu] = child.wait()
        thread.join()
    return codes


def main():
    p = step_parser('LightOnOCR-2 readers: strip (step 14) or nine-view (step 15).')
    p.add_argument('--role', required=True, choices=sorted(ROLES))
    args = p.parse_args()
    if args.limit is not None and args.limit <= 0:
        p.error('--limit must be positive')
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
        args.ids = str(Path(args.ids).resolve())  # children of a multi-GPU run start in the repository root
    recipe, recipe_path, recipe_hash = load_recipe(args.role)
    gpus = [g.strip() for g in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') if g.strip()]
    if not gpus:
        p.error('no GPU visible: pass --gpus to the step script (or set CUDA_VISIBLE_DEVICES)')
    step = ROLES[args.role]['step']
    extra = {'role': args.role, 'recipe_sha256': recipe_hash, 'ids_file': args.ids,
             'run_dir': str(paths.run_dir(args.release))}
    with StepLog(args.release, step, packages=PACKAGES, extra=extra) as log:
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
