"""Qwen3-VL readers, step 10 (qwen3vl_strip) and step 11 (qwen3vl_nine): beam-4 decoding.

    python -m models.qwen3vl.predict --role qwen3vl_strip --release R --folds 0-4 --rows test|oof|all
           [--limit N] [--force] [--ids FILE]

GPUs come from CUDA_VISIBLE_DEVICES (``scripts/common.sh`` sets it from ``--gpus``). With several
GPUs the (fold, part) jobs run in parallel, one decode process per GPU.

Rows: test rows in Test.csv order; held-out rows of fold k in Train.csv order (``--rows oof``).
Outputs: ``predictions/<role>/<part>/f<k>.csv`` (``ID,text``) and the sidecar ``f<k>.json``.

Decoding policy, per fold and part (``configs/recipes/<role>.yaml``). Every pass runs in a fresh
process that loads the reader and runs the warm-up forward pass of ``model.py`` first.
  1. Beam pass in a fresh process: batches of 4 rows in file order, 4 beams, no sampling, length
     penalty 1, at most 192 new tokens. Text = generated tokens decoded without special tokens.
  2. Guard: a row that used all 192 new tokens (no end token) has a repeated tail cut by the cycle
     guard (period up to 60 characters, at least 3 repeats); the cut text is the answer.
  3. Fallback in a fresh process: rows that used all 192 tokens and that the guard could not
     shorten are decoded greedily (1 beam) together with their original batch of 4 rows. The
     greedy text replaces the row's text when the greedy pass ends before 192 tokens.
  4. No answer: when the greedy pass also uses all 192 tokens, the reader gives no answer for that
     row: empty text in the CSV and the ID listed under ``no_answer`` in the sidecar.
An empty decoded text is an ordinary (empty) answer. Texts are written exactly as decoded.

A part whose CSV and sidecar already verify (same rows, recipe, weights, views and code) is not
decoded again unless ``--force``. ``--limit N`` decodes the first N rows of each part: a smoke
artifact, marked in the sidecar. With N a multiple of 4 every batch holds the same rows as in a full
run, so the texts equal the full run's; otherwise the last batch is shorter (less left padding) and
its texts can differ. Nine-view windows come only from step 03's verified views file.

Weights: the base and every package file must match the requested release's manifest fragment of the
role (``models/releases.py``; sizes and SHA-256); other weights are refused, and a smoke release (bounded
training) is read only with ``--limit``. Each pass starts from an empty
compile cache. When the step is stopped (SIGTERM or Ctrl-C), its running decode processes are
stopped too; rerunning the same command redoes the unfinished parts.

``--ids FILE`` (JSON list or one ID per line) writes a partial output holding only the listed rows
of each part, in part order (sidecar ``"partial": true``). Each listed row is decoded inside its
original batch of 4 (the same consecutive rows of the part as in a full run, ``--limit`` included)
and only batches holding a listed row are decoded, so every text equals the full run's. The
fallback applies to listed rows. A partial output never replaces a complete full output at the
same path unless ``--force``.
"""
import argparse
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import yaml

from common import data, paths, provenance
from common.cli import parts as parts_of
from common.cli import read_ids, step_parser
from common.io import read_json, sha256, write_csv, write_json
from common.progress import now

ROLES = {'qwen3vl_strip': '10_qwen3vl_strip', 'qwen3vl_nine': '11_qwen3vl_nine'}
HERE = Path(__file__).resolve().parent
CODE_FILES = ('predict.py', 'model.py', 'render.py', 'prompts.py')
PACKAGES = ('torch', 'torchvision', 'transformers', 'unsloth', 'unsloth_zoo', 'peft', 'bitsandbytes', 'accelerate',
            'safetensors', 'tokenizers', 'triton', 'xformers', 'numpy', 'pillow')


def load_recipe(role):
    path = paths.CONFIGS / 'recipes' / f'{role}.yaml'
    recipe = yaml.safe_load(path.read_text())
    check_recipe(recipe, role)
    return recipe, sha256(path)


def check_recipe(recipe, role):
    """Reject settings the fixed renderer/prompt does not implement, before loading a GPU model."""
    view = {'qwen3vl_strip': 'strip', 'qwen3vl_nine': 'nine'}[role]
    render = (dict(height=160, width_cap=5120, grid=32, resample='lanczos', pad_colour='border_median')
              if view == 'strip' else dict(
                  overview=dict(height=160, width_cap=5120),
                  windows=dict(method='balanced6', count=6, overlap=.35, height=320, width_cap=1280),
                  filters=['illumination_flat', 'ink_residual'], filter_view=dict(height=160, width_cap=5120),
                  grid=32, resample='lanczos'))
    for name, expected in dict(role=role, family='qwen3vl', view=view, prompt=view, render=render).items():
        if recipe.get(name) != expected:
            raise ValueError(f'recipe {role}: {name} must be {expected!r}; the fixed renderer/prompt '
                             'does not implement the requested settings')


def code_sha256():
    return provenance.reader_code('qwen3vl')


def shown(path):
    """A path relative to the repository when it is inside it."""
    try:
        return str(Path(path).resolve().relative_to(paths.ROOT))
    except ValueError:
        return str(path)


def record_output(log, path, digest):
    """run.json output entry; a run folder outside the repository (ROAD_RUN_DIR) goes to metrics."""
    try:
        log.output(path, digest)
    except ValueError:
        log.metric(**{f'output {Path(path).name}': digest})


def visible_gpus():
    value = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
    gpus = [g.strip() for g in value.split(',') if g.strip()]
    if not gpus:
        raise SystemExit('error: no GPU selected; pass --gpus (for example --gpus 0)')
    return gpus


# ----------------------------------------------------------------------------------------------
# guard and decoding helpers (shared by both passes)
# ----------------------------------------------------------------------------------------------


def cycle_guard(text, repeats_needed=3, max_period=60):
    """Cut a tail made of one repeated unit (length <= max_period, >= repeats_needed copies).

    The longest removable repetition wins; the text up to and including the first copy is kept
    (right-trimmed). Unchanged when no unit repeats often enough.
    """
    best, n = None, len(text)
    for length in range(1, min(n // repeats_needed, max_period) + 1):
        for partial in range(length):
            end = n - partial
            if end < length * repeats_needed or (partial and text[end:] != text[end - length:end - length + partial]):
                continue
            cycle, count, start = text[end - length:end], 1, end - length
            while start >= length and text[start - length:start] == cycle:
                count, start = count + 1, start - length
            removed = count * length + partial
            if count >= repeats_needed and (best is None or removed > best[0]):
                best = (removed, length, start)
    if best is None:
        return text
    _, length, start = best
    return text[:start + length].rstrip() or text[start:start + length].strip() or text.rstrip() or text


def completion_profile(ids, eos, pad, max_new_tokens):
    """``(generated tokens before the first end/pad token, used all new tokens, end reason)``."""
    count, reason = 0, 'length'
    for token in ids:
        if token in eos or token == pad:
            reason = 'eos' if token in eos else 'pad'
            break
        count += 1
    return count, reason == 'length' and count >= max_new_tokens, reason


def unresolved(row):
    """Used all new tokens and the guard could not shorten it."""
    return bool(row['HitMaxTokens']) and row['Target'] == row['RawTarget']


# ----------------------------------------------------------------------------------------------
# weights
# ----------------------------------------------------------------------------------------------


def manifest_part(role, release=None):
    """The role's weights manifest fragment for ``release`` (models/releases.py); the published one without."""
    from models import releases
    path = releases.fragment_file(release, role)
    return read_json(path) if path.exists() else None


def verify_files(directory, files, cache):
    """Check sizes and SHA-256 of ``files`` ([{name, bytes, sha256}]) in ``directory``.

    ``cache`` maps (path, size, mtime) to a verified hash so unchanged files are hashed once.
    """
    out = {}
    for f in files:
        path = Path(directory) / f['name']
        if not path.is_file() or path.is_symlink():
            raise SystemExit(f'error: missing weight file {path} (run scripts/01_get_weights.sh)')
        stat = path.stat()
        if stat.st_size != f['bytes']:
            raise SystemExit(f'error: {path} has {stat.st_size} bytes, expected {f["bytes"]}')
        key = f'{path}|{stat.st_size}|{stat.st_mtime_ns}'
        digest = cache.get(key) or sha256(path)
        if digest != f['sha256']:
            raise SystemExit(f'error: {path} does not match its SHA-256 in the manifest')
        cache[key] = digest
        out[f['name']] = digest
    return out


def weights_for(release, role, folds, recipe, cache, allow_smoke=False):
    """Verified base folder, package folders and the adapter hash per fold (release manifest only). A smoke
    release (bounded training) is read only with ``allow_smoke`` (a --limit run)."""
    from models import releases
    part = manifest_part(role, release)
    base_dir = paths.UPSTREAM / recipe['base']['dir']
    packages = {k: paths.release_dir(release) / role / f'f{k}' for k in folds}
    if part is None or part.get('release') != release:
        described = part.get('release') if part else None
        raise SystemExit(f'error: the weights manifest {releases.shown(releases.fragment_file(release, role))} '
                         f'describes release {described!r}, not {release!r}; only weights listed for the requested '
                         'release are read')
    if part.get('smoke') and not allow_smoke:
        raise SystemExit(f'error: {releases.smoke_message(part)}')
    if part['base']['revision'] != recipe['base']['revision'] or part['base']['dir'] != recipe['base']['dir']:
        raise SystemExit('error: the manifest base differs from the recipe base')
    verify_files(base_dir, part['base']['files'], cache)
    adapters = {}
    for k, d in packages.items():
        entry = part['folds'].get(str(k))
        if entry is None:
            raise SystemExit(f'error: fold {k} of {role} is not in release {release!r}')
        adapters[k] = verify_files(d, entry['files'], cache)['adapter_model.safetensors']
    return base_dir, packages, adapters


# ----------------------------------------------------------------------------------------------
# orchestration
# ----------------------------------------------------------------------------------------------


def rows_for(part, fold, limit):
    from common.data import fold_ids, test_ids
    ids = list(test_ids()) if part == 'test' else list(fold_ids(fold))
    return ids[:limit] if limit is not None else ids


def sidecar_identity(release, role, fold, part, ids, recipe_sha, adapter_sha, views_sha, limit, frame=None,
                     partial=False):
    """What an output file was made from: listed rows, batch frame (the part's rows), recipe, weights, code."""
    from preprocessing.cuts import ids_digest
    frame = ids if frame is None else frame
    return dict(role=role, fold=fold, part=part, release=release, ids_sha256=ids_digest(ids), rows=len(ids),
                images_sha256=data.images_sha256(ids), release_signature=provenance.release_signature(release, role),
                frame_images_sha256=data.images_sha256(frame), frame_sha256=ids_digest(frame), frame_rows=len(frame), partial=bool(partial),
                recipe_sha256=recipe_sha, adapter_sha256=adapter_sha, views_sha256=views_sha, limit=limit,
                code_sha256=code_sha256())


def batch_starts_for(frame, listed, size):
    """Starts (positions in the part's row order) of the batches of ``size`` rows that hold ``listed``."""
    position = {key: i for i, key in enumerate(frame)}
    return sorted({position[key] // size * size for key in listed})


def batch_rows(frame, starts, size):
    """Rows of the given batches, in order (every batch when ``starts`` is None)."""
    starts = range(0, len(frame), size) if starts is None else starts
    return [key for start in starts for key in frame[start:start + size]]


def sidecar_verifies(csv_path, sidecar_path, identity):
    try:
        side = read_json(sidecar_path)
    except (OSError, ValueError):
        return False
    if not csv_path.is_file() or side.get('csv_sha256') != sha256(csv_path) or not side.get('complete'):
        return False
    return all(side.get(k) == v for k, v in identity.items())


class Job:
    def __init__(self, role, release, fold, part, ids, views, base_dir, package_dir, recipe, recipe_sha,
                 adapter_sha, views_sha, limit, csv_path, out_ids=None, starts=None, ids_file=None):
        self.role, self.release, self.fold, self.part, self.ids = role, release, fold, part, ids
        self.views, self.base_dir, self.package_dir = views, base_dir, package_dir
        self.recipe, self.recipe_sha, self.adapter_sha, self.views_sha = recipe, recipe_sha, adapter_sha, views_sha
        self.limit, self.csv_path = limit, csv_path
        self.partial = out_ids is not None          # --ids: only the listed rows are written
        self.out_ids = ids if out_ids is None else out_ids
        self.starts = starts                         # beam-pass batch starts; None = every batch
        self.ids_file = ids_file
        self.decoded = len(batch_rows(ids, starts, recipe['decode']['batch']))
        self.work = paths.run_dir(release) / 'work' / role / part / f'f{fold}'
        self.label = f'{role} f{fold} {part}' + (' (listed rows)' if self.partial else '')

    def worker_spec(self, phase, batch_starts=None):
        return dict(phase=phase, role=self.role, fold=self.fold, part=self.part, ids=self.ids, views=self.views,
                    base_dir=str(self.base_dir), package_dir=str(self.package_dir), recipe=self.recipe,
                    adapter_sha256=self.adapter_sha, batch_starts=batch_starts, label=self.label,
                    out=str(self.work / f'{phase}.json'), progress=str(self.work / f'{phase}.progress.json'),
                    cache=str(paths.run_dir(self.release) / 'cache' / 'qwen3vl' / f'{self.role}-f{self.fold}-{self.part}-{phase}'))


_WORKERS = set()                  # decode processes started by this process and still running
_WORKERS_LOCK = threading.Lock()
_STOPPING = threading.Event()     # set when this step stops: no further decode process is started


def stop_workers():
    """Stop every decode process this process started (the step itself is stopping or has finished)."""
    with _WORKERS_LOCK:
        _STOPPING.set()
        running = [p for p in _WORKERS if p.poll() is None]
    for process in running:
        process.terminate()
    for process in running:
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _terminated(signum, frame):
    raise SystemExit(128 + signum)


def run_worker_process(job, phase, gpu, batch_starts=None):
    """Run one decode pass in a fresh process on one GPU; returns its result dict."""
    job.work.mkdir(parents=True, exist_ok=True)
    spec = job.worker_spec(phase, batch_starts)
    spec_path = job.work / f'{phase}.job.json'
    write_json(spec_path, spec)
    out = Path(spec['out'])
    for stale in (out, Path(spec['progress'])):
        if stale.exists():
            stale.unlink()
    shutil.rmtree(spec['cache'], ignore_errors=True)   # every pass compiles from an empty cache
    from models.qwen3vl.model import process_environment
    env = dict(os.environ, **process_environment(spec['cache']), CUDA_VISIBLE_DEVICES=str(gpu))
    cmd = [sys.executable, '-u', '-m', 'models.qwen3vl.predict', '--release', job.release, '--role', job.role,
           '--worker', phase, '--job', str(spec_path)]
    size = job.recipe['decode']['batch']
    print(f'[{job.label}] {phase} pass on GPU {gpu}: {len(batch_starts or range(0, len(job.ids), size))} batches', flush=True)
    with _WORKERS_LOCK:
        if _STOPPING.is_set():
            raise RuntimeError(f'{job.label}: not started, the step is stopping')
        process = subprocess.Popen(cmd, env=env, cwd=paths.ROOT)
        _WORKERS.add(process)
    try:
        status = process.wait()
    finally:
        with _WORKERS_LOCK:
            _WORKERS.discard(process)
        if process.poll() is None:                     # interrupted while waiting: never leave the pass running
            process.kill()
            process.wait()
    if status != 0 or not out.is_file():
        raise RuntimeError(f'{job.label}: {phase} pass failed (exit {status})')
    shutil.rmtree(spec['cache'], ignore_errors=True)
    return read_json(out)


def finish_job(job, beam, fallback, started):
    """Apply the fallback / no-answer rule, then write the CSV and its sidecar."""
    size = job.recipe['decode']['batch']
    if [r['ID'] for r in beam['rows']] != batch_rows(job.ids, job.starts, size):
        raise RuntimeError(f'{job.label}: beam pass rows differ from the requested batches')
    listed = set(job.out_ids)
    rows = [r for r in beam['rows'] if r['ID'] in listed]
    final = {r['ID']: r['Target'] for r in rows}
    triggered = [r['ID'] for r in rows if unresolved(r)]
    no_answer, decisions = [], []
    if triggered:
        greedy = {r['ID']: r for r in fallback['rows']}
        for key in triggered:
            replacement = greedy[key]
            if replacement['HitMaxTokens']:
                no_answer.append(key)
                final[key] = ''
            else:
                final[key] = replacement['Target']
            decisions.append(dict(ID=key, beam=next(r for r in rows if r['ID'] == key), greedy=replacement,
                                  outcome='no_answer' if replacement['HitMaxTokens'] else 'greedy'))
    write_csv(job.csv_path, ['ID', 'text'], [[key, final[key]] for key in job.out_ids])
    side = sidecar_identity(job.release, job.role, job.fold, job.part, job.out_ids, job.recipe_sha, job.adapter_sha,
                            job.views_sha, job.limit, frame=job.ids, partial=job.partial)
    side.update(csv=job.csv_path.name, csv_sha256=sha256(job.csv_path), no_answer=no_answer,
                ids_file=job.ids_file, batches_decoded=len(beam['batch_starts']), rows_decoded=len(beam['rows']),
                empty_answers=[k for k in job.out_ids if final[k] == '' and k not in no_answer],
                capped_rows=[r['ID'] for r in rows if r['HitMaxTokens']],
                guard_changed=[r['ID'] for r in rows if r['Target'] != r['RawTarget']],
                fallback=decisions, smoke=job.limit is not None,
                base=dict(repo=job.recipe['base']['repo'], revision=job.recipe['base']['revision']),
                recipe=f"configs/recipes/{job.role}.yaml", decode=dict(num_beams=job.recipe['decode']['num_beams'],
                batch=job.recipe['decode']['batch'], max_new_tokens=job.recipe['decode']['max_new_tokens']),
                timing=dict(beam=beam['timing'], fallback=fallback['timing'] if fallback else None),
                peak_gpu_bytes=max(beam['peak_gpu_bytes'], fallback['peak_gpu_bytes'] if fallback else 0),
                warmup=dict(beam=beam['warmup'], fallback=fallback['warmup'] if fallback else None),
                gpu=beam['gpu'], packages=beam['packages'], started=started, finished=now(), complete=True)
    write_json(job.csv_path.with_suffix('.json'), side)
    return side


def orchestrate(args):
    from common.progress import StepLog
    signal.signal(signal.SIGTERM, _terminated)    # stop through an exception, so the decode processes stop too
    recipe, recipe_sha = load_recipe(args.role)
    gpus = visible_gpus()
    step = ROLES[args.role]
    with StepLog(args.release, step, packages=PACKAGES) as log:
        cache_path = paths.run_dir(args.release) / 'work' / args.role / 'verified_weights.json'
        cache = read_json(cache_path) if cache_path.exists() else {}
        base_dir, packages, adapters = weights_for(args.release, args.role, args.folds, recipe, cache,
                                                   allow_smoke=args.limit is not None)
        write_json(cache_path, cache)
        jobs, skipped = [], []
        listed = read_ids(args.ids)
        listed_set = None if listed is None else set(listed)
        ids_file = None if listed is None else dict(name=Path(args.ids).name, sha256=sha256(args.ids), ids=len(listed))
        size = recipe['decode']['batch']
        found = set()
        for fold in args.folds:
            for part in parts_of(args.rows):
                ids = rows_for(part, fold, args.limit)
                out_ids, starts = None, None
                if listed_set is not None:
                    out_ids = [key for key in ids if key in listed_set]
                    found.update(out_ids)
                    if not out_ids:
                        print(f'{args.role} f{fold} {part}: none of the listed IDs; nothing to decode', flush=True)
                        continue
                    starts = batch_starts_for(ids, out_ids, size)
                needed = batch_rows(ids, starts, size)
                views, views_sha = None, None
                if recipe['view'] == 'nine':
                    from preprocessing.views import load_views
                    stamp, by_id = load_views(args.release, part, needed, allow_smoke=args.limit is not None)
                    views, views_sha = by_id, stamp['jsonl_sha256']
                missing = [i for i in needed if not paths.image_path(i).is_file()]
                if missing:
                    raise SystemExit(f'error: {len(missing)} images missing (first {missing[0]}); run scripts/00_get_data.sh')
                csv_path = paths.predictions_file(args.release, args.role, part, fold)
                identity = sidecar_identity(args.release, args.role, fold, part, out_ids or ids, recipe_sha,
                                            adapters[fold], views_sha, args.limit, frame=ids, partial=out_ids is not None)
                if not args.force and sidecar_verifies(csv_path, csv_path.with_suffix('.json'), identity):
                    skipped.append(f'{part}/f{fold}')
                    continue
                if out_ids is not None and not args.force and csv_path.is_file():
                    try:
                        previous = read_json(csv_path.with_suffix('.json'))
                    except (OSError, ValueError):
                        previous = {}
                    if previous.get('complete') and not previous.get('partial'):
                        raise SystemExit(f'error: {shown(csv_path)} is a complete output; a listed-rows run would '
                                         'replace it (use another release folder or --force)')
                jobs.append(Job(args.role, args.release, fold, part, ids, views, base_dir, packages[fold], recipe,
                                recipe_sha, adapters[fold], views_sha, args.limit, csv_path, out_ids=out_ids,
                                starts=starts, ids_file=ids_file))
        if listed_set is not None and len(found) < len(listed_set):
            print(f'warning: {len(listed_set) - len(found)} listed IDs are not in the requested rows '
                  f'(first: {sorted(listed_set - found)[0]})', flush=True)
        if skipped:
            print(f'{args.role}: already verified, skipped (use --force to redo): {", ".join(skipped)}', flush=True)
        total = sum(j.decoded for j in jobs)
        log.begin('decode', total)
        pending, errors, done = queue.Queue(), [], []
        for job in jobs:
            pending.put(job)
        lock = threading.Lock()

        def gpu_loop(gpu):
            while not _STOPPING.is_set():
                try:
                    job = pending.get_nowait()
                except queue.Empty:
                    return
                try:
                    started = now()
                    beam = run_worker_process(job, 'beam', gpu, job.starts)
                    size = job.recipe['decode']['batch']
                    listed = set(job.out_ids)
                    starts = batch_starts_for(job.ids, [r['ID'] for r in beam['rows']
                                                        if r['ID'] in listed and unresolved(r)], size)
                    fallback = run_worker_process(job, 'fallback', gpu, starts) if starts else None
                    side = finish_job(job, beam, fallback, started)
                    with lock:
                        done.append(job)
                        record_output(log, job.csv_path, side['csv_sha256'])
                    print(f"[{job.label}] wrote {shown(job.csv_path)}: {side['rows']} rows"
                          f"{' (partial: listed rows only)' if side['partial'] else ''}, "
                          f"{len(side['no_answer'])} without answer, {len(side['guard_changed'])} guard cuts, "
                          f"load {side['timing']['beam']['load_s']} s, {side['timing']['beam']['per_row_s']} s/row, "
                          f"peak {side['peak_gpu_bytes'] / 2**30:.1f} GiB", flush=True)
                except Exception as error:  # reported after the other GPUs finish
                    with lock:
                        errors.append(f'{job.label}: {error}')
                    print(f'[{job.label}] FAILED: {error}', flush=True)

        threads = [threading.Thread(target=gpu_loop, args=(g,), daemon=True) for g in gpus]
        try:
            for t in threads:
                t.start()
            while any(t.is_alive() for t in threads):
                time.sleep(15)
                current = 0
                for job in jobs:
                    p = job.work / 'beam.progress.json'
                    if job in done:
                        current += job.decoded
                    elif p.exists():
                        try:
                            current += read_json(p).get('rows_done', 0)
                        except (OSError, ValueError):
                            pass
                with lock:
                    log.current = current
                    log.event()
            for t in threads:
                t.join()
        finally:
            stop_workers()          # a stopped step (SIGTERM, Ctrl-C, error) leaves no decode process behind
        log.current = sum(j.decoded for j in done)
        log.event(force=True)
        log.metric(jobs=len(jobs), skipped=skipped, failed=errors)
        if errors:
            raise RuntimeError('; '.join(errors))


# ----------------------------------------------------------------------------------------------
# decode process
# ----------------------------------------------------------------------------------------------


def run_worker(phase, spec_path):
    spec = read_json(spec_path)
    if sys.flags.hash_randomization:
        raise SystemExit('error: PYTHONHASHSEED=0 is required')
    from models.qwen3vl.model import check_adapter_config, load_reader, process_environment
    os.environ.update(process_environment(spec['cache']))
    recipe = spec['recipe']
    decode = recipe['decode']
    t0 = time.monotonic()
    if sha256(Path(spec['package_dir']) / 'adapter_model.safetensors') != spec['adapter_sha256']:
        raise SystemExit('error: adapter bytes changed since verification')
    check_adapter_config(spec['package_dir'], recipe)
    model, processor, info = load_reader(spec['base_dir'], spec['package_dir'], recipe, decode['seed'])
    import torch
    from models.qwen3vl import prompts, render
    load_s = time.monotonic() - t0

    eos = {int(processor.tokenizer.eos_token_id)}
    extra = model.generation_config.eos_token_id
    eos.update([extra] if isinstance(extra, int) else extra or [])
    pad = processor.tokenizer.pad_token_id
    max_new = decode['max_new_tokens']
    beams = decode['num_beams'] if phase == 'beam' else decode['fallback']['num_beams']
    batch = decode['batch']
    ids = spec['ids']
    starts = spec['batch_starts'] if spec['batch_starts'] is not None else list(range(0, len(ids), batch))

    def images_for(key):
        image = render.load_rgb(paths.image_path(key))
        if recipe['view'] == 'nine':
            return render.render_nine(image, spec['views'][key])
        return [render.render_strip(image)]

    def decode_batch(keys):
        groups = [images_for(k) for k in keys]
        texts = [processor.apply_chat_template(prompts.messages(g), tokenize=False, add_generation_prompt=True)
                 for g in groups]
        inputs = processor(text=texts, images=groups, padding=True, add_special_tokens=False, return_tensors='pt').to('cuda')
        grids = inputs['image_grid_thw'].tolist()
        flat = [im for g in groups for im in g]
        if grids != [[1, im.height // 16, im.width // 16] for im in flat] or \
                int(inputs['pixel_values'].shape[0]) != sum(t * h * w for t, h, w in grids):
            raise RuntimeError('the processor resized or reordered the rendered images')
        if inputs['input_ids'].shape[1] + max_new > decode['context']:
            raise RuntimeError('prompt and new tokens exceed the context')
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=max_new, do_sample=False, num_beams=beams,
                                       length_penalty=decode['length_penalty'], use_cache=True)
        tails = generated[:, inputs['input_ids'].shape[1]:]
        decoded = processor.batch_decode(tails, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        rows = []
        for key, raw, toks in zip(keys, decoded, tails.cpu().tolist()):
            count, hit, reason = completion_profile(toks, eos, pad, max_new)
            guard = decode['guard']
            rows.append(dict(ID=key, Target=cycle_guard(raw, guard['min_repeats'], guard['max_period']) if hit else raw,
                             RawTarget=raw, GeneratedTokens=count, HitMaxTokens=hit, EndReason=reason))
        return rows, tails.cpu().tolist()

    out_rows, tokens, t1, last = [], [], time.monotonic(), 0.0
    total_rows = sum(len(ids[s:s + batch]) for s in starts)
    for n, start in enumerate(starts, 1):
        rows, toks = decode_batch(ids[start:start + batch])
        out_rows.extend(rows)
        tokens.append(dict(start=start, tokens=toks))
        done = len(out_rows)
        elapsed = time.monotonic() - t1
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (total_rows - done) / rate if rate else None
        write_json(spec['progress'], dict(at=now(), phase=phase, rows_done=done, rows=total_rows, rate_rows_per_s=round(rate, 4),
                                          eta_s=round(eta, 1) if eta is not None else 'unknown'))
        if time.monotonic() - last > 30 or n == len(starts):
            last = time.monotonic()
            eta_text = f'{eta:.0f} s' if eta is not None else 'unknown'
            print(f"[{spec['label']}] {phase} {done}/{total_rows} rows ({100 * done / total_rows:.1f}%), "
                  f'elapsed {elapsed:.0f} s, {rate:.3f} rows/s, ETA {eta_text}', flush=True)
    decode_s = time.monotonic() - t1

    def package_version(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return 'n/r'

    result = dict(phase=phase, rows=out_rows, tokens=tokens, batch_starts=starts,
                  timing=dict(load_s=round(load_s, 1), decode_s=round(decode_s, 1), rows=len(out_rows),
                              per_row_s=round(decode_s / max(1, len(out_rows)), 3)),
                  peak_gpu_bytes=int(torch.cuda.max_memory_allocated()),
                  peak_gpu_reserved_bytes=int(torch.cuda.max_memory_reserved()),
                  gpu=dict(name=info['gpu_name'], uuid=info['gpu_uuid'],
                           visible=os.environ.get('CUDA_VISIBLE_DEVICES')),
                  warmup=info['warmup'], packages={p: package_version(p) for p in PACKAGES}, finished=now())
    write_json(spec['out'], result)


def main():
    p = step_parser('Qwen3-VL readers: beam-4 decoding with the guard, fallback and no-answer rules.')
    p.add_argument('--role', choices=sorted(ROLES), required=True)
    p.add_argument('--worker', choices=('beam', 'fallback'), default=None, help=argparse.SUPPRESS)
    p.add_argument('--job', default=None, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        run_worker(args.worker, Path(args.job))
    else:
        orchestrate(args)


if __name__ == '__main__':
    main()
