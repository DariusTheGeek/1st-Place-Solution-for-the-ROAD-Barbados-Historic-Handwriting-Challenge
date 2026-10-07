"""Step 16: ConvNeXt-large CTC reader, greedy decoding, five folds.

    python -m models.convnext.predict --release bundle-001 --folds 0-4 --rows test|oof|all [--limit N]

For each fold k and part it writes ``outputs/runs/<release>/predictions/convnext_large/<part>/f<k>.csv``
(``ID,text``; test rows in Test.csv order, held-out rows of fold k in Train.csv order) and the
sidecar ``f<k>.json``. Texts are the raw greedy CTC output (an empty string is an answer; this
reader never gives "no answer", so ``no_answer`` is always empty). ``--emissions`` also writes the
per-frame log-probabilities to ``outputs/runs/<release>/emissions/convnext_large/<part>/f<k>.npz``.

Batching is part of the numerical recipe: a part's rows are sorted by resized width and grouped
into batches (``widest * rows <= width_budget``, at most ``max_rows``); each batch is padded to
its widest row. With ``--limit N`` the same batch plan is computed for the whole part and only
the batches holding the first N rows run, so those rows get exactly the texts of a full run.

Before anything is computed, each fold's staged folder is checked against the release's manifest
fragment of ``convnext_large`` (``models/releases.py``; ``config.json`` first; every file, weights
included, before loading). A smoke release (bounded training) is read only with ``--limit``. An output is reused only when its sidecar matches the
release, fold, recipe, weights, config and code (``code_sha256`` over this step's code files)
and the requested rows. The step always reads whole parts: ``--ids`` is refused.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import sys
import time

os.environ.setdefault('HF_HUB_OFFLINE', '1')

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from common import data, paths, provenance  # noqa: E402
from common.cli import parts, step_parser  # noqa: E402
from common.io import read_csv, read_json, sha256, write_csv, write_json  # noqa: E402
from common.progress import StepLog, now  # noqa: E402
from models.convnext import staged  # noqa: E402
from preprocessing.cuts import ids_digest  # noqa: E402

ROLE = 'convnext_large'
STEP = '16_convnext'
RECIPE = paths.CONFIGS / 'recipes' / 'convnext_large.yaml'
PACKAGES = ('torch', 'torchvision', 'timm', 'numpy', 'pillow', 'safetensors')
# The code that computes the outputs; its hash is part of every output's identity.
CODE = tuple(paths.ROOT / 'models' / 'convnext' / name for name in ('predict.py', 'model.py', 'codec.py'))


def shown(path):
    """Path for messages: repository-relative when possible."""
    return os.path.relpath(path, paths.ROOT)


def record_output(log, path, digest):
    """StepLog.output for paths inside the repository; a metric entry otherwise."""
    try:
        log.output(path, digest)
    except ValueError:
        log.metric(**{f'output {path}': digest})


def load_recipe(path=RECIPE):
    """``(recipe, hash)``; the hash covers the inference settings only (``training`` excluded)."""
    recipe = yaml.safe_load(path.read_text(encoding='utf-8'))
    if (recipe.get('decode') != 'greedy' or recipe['batching'].get('order') != 'resized_width'
            or recipe.get('inference') != dict(dtype='float32', autocast=False)):
        raise SystemExit(f'error: {shown(path)}: only greedy decoding, resized-width batching, float32 '
                         'without autocast are implemented')
    inference = {k: v for k, v in recipe.items() if k != 'training'}
    digest = hashlib.sha256(json.dumps(inference, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()
    return recipe, digest


def code_sha256(files=None):
    """SHA-256 over the repository-relative name and the bytes of each code file."""
    if files is None:
        return provenance.reader_code('convnext')
    h = hashlib.sha256()
    for path in files:
        h.update(str(path.relative_to(paths.ROOT)).encode('utf-8') + b'\0' + path.read_bytes() + b'\0')
    return h.hexdigest()


def part_ids(part, fold):
    return list(data.test_ids()) if part == 'test' else data.fold_ids(fold)


def model_folder(release, recipe, fold):
    return paths.release_dir(release) / recipe['weights'].format(fold=fold)


def verified(csv_path, sidecar_path, ids, limit, expect):
    """True when an existing prediction file and its sidecar already serve this request."""
    try:
        side = read_json(sidecar_path)
        if sha256(csv_path) != side['csv_sha256']:
            return False
        if any(side.get(k) != v for k, v in expect.items()):
            return False
        if limit is None:
            return side.get('limit') is None and side.get('ids_sha256') == ids_digest(ids)
        present = {r['ID'] for r in read_csv(csv_path)}
        return all(i in present for i in ids)
    except (OSError, ValueError, KeyError):
        return False


def predict_part(reader, ids, recipe, limit, workers, log, phase, keep_emissions=False):
    """Texts (and, with ``keep_emissions``, log-probabilities) for the first ``limit`` rows of ``ids``
    (all rows if None)."""
    from models.convnext import model as lib
    from models.convnext.codec import greedy_decode

    geometry = reader.geometry
    th, cap = int(geometry['target_height']), int(geometry['width_cap'])
    sizes = [lib.image_size(paths.image_path(i)) for i in ids]
    widths = [lib.resized_width(w, h, th, cap) for w, h in sizes]
    batching = recipe['batching']
    plan = lib.width_batches(widths, int(batching['width_budget']), int(batching['max_rows']))
    wanted = set(range(len(ids) if limit is None else min(limit, len(ids))))
    plan = [b for b in plan if wanted.intersection(b)]
    log.begin(phase, sum(len(b) for b in plan))

    def prepare(batch):
        out = []
        for index in batch:
            array, width = lib.prepare_strip(lib.load_gray(paths.image_path(ids[index])), geometry)
            if width != widths[index]:
                raise RuntimeError(f'{ids[index]}: decoded image size differs from its header')
            out.append((array, width))
        return out

    texts, emissions = {}, {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(prepare, plan[0])] if plan else []
        for n, batch in enumerate(plan):
            prepared = futures[n].result()
            if n + 1 < len(plan):
                futures.append(pool.submit(prepare, plan[n + 1]))
            futures[n] = None
            for index, log_probs in zip(batch, lib.reader_log_probs(reader, prepared)):
                if index in wanted:
                    texts[index] = greedy_decode(log_probs, reader.codec)
                    if keep_emissions:
                        emissions[index] = log_probs.copy()
            if reader.device == 'cuda':
                import torch

                log.peak_gpu_memory = int(torch.cuda.max_memory_allocated())
            log.advance(len(batch))
    order = sorted(wanted)
    return [ids[i] for i in order], [texts[i] for i in order], [emissions.get(i) for i in order]


def write_emissions(path, row_ids, log_probs, codec):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp.npz')
    np.savez(tmp, values=np.concatenate(log_probs, axis=0).astype(np.float32),
             lengths=np.asarray([len(x) for x in log_probs], dtype=np.int64), ids=np.asarray(row_ids),
             symbols=np.asarray(codec.symbols))
    os.replace(tmp, path)


def main(argv=None):
    p = step_parser('ConvNeXt-large CTC reader, greedy decoding.')
    p.add_argument('--emissions', action='store_true', help='also write per-frame log-probabilities (.npz)')
    p.add_argument('--cpu', action='store_true', help='allow running without a GPU (slow; tiny tests only)')
    args = p.parse_args(argv)
    if args.ids is not None:
        raise SystemExit('error: step 16 always reads whole parts and does not take --ids; '
                         'use --limit N for a bounded run')
    if args.limit is not None and args.limit < 1:
        raise SystemExit('error: --limit must be at least 1')
    recipe, recipe_sha = load_recipe()
    code = code_sha256()
    jobs, manifest_files = [], {}
    for fold in args.folds:
        folder = model_folder(args.release, recipe, fold)
        config_path = folder / 'config.json'
        try:
            _, manifest_files[fold], config = staged.check_config(args.release, ROLE, recipe['weights'].format(fold=fold),
                                                                  allow_smoke=args.limit is not None)
        except staged.ManifestError as error:
            raise SystemExit(f'error: {error}')
        expect = dict(role=ROLE, fold=fold, release=args.release, recipe_sha256=recipe_sha,
                      weights_sha256=config['weights']['sha256'], config_sha256=sha256(config_path),
                      code_sha256=code, release_signature=provenance.release_signature(args.release, ROLE))
        for part in parts(args.rows):
            ids = part_ids(part, fold)
            want = ids if args.limit is None else ids[:args.limit]
            expect = dict(expect, images_sha256=data.images_sha256(want), frame_images_sha256=data.images_sha256(ids))
            csv_path = paths.predictions_file(args.release, ROLE, part, fold)
            side_path = csv_path.with_suffix('.json')
            if not args.force and verified(csv_path, side_path, want, args.limit, expect):
                print(f'{shown(csv_path)} already verified; skipping (use --force to redo)')
                continue
            jobs.append((fold, part, ids, csv_path, side_path, expect))
    if not jobs:
        return 0
    missing = sorted({i for _, _, ids, _, _, _ in jobs for i in ids if not paths.image_path(i).is_file()})
    if missing:
        raise SystemExit(f'error: {len(missing)} images missing under data/images/ (first: {missing[0]}); '
                         'run scripts/00_get_data.sh')
    for fold in sorted({job[0] for job in jobs}):
        try:
            staged.verify_files(args.release, recipe['weights'].format(fold=fold), manifest_files[fold])
        except staged.ManifestError as error:
            raise SystemExit(f'error: {error}')

    import torch

    from models.convnext.model import load_reader

    if torch.cuda.is_available():
        device = 'cuda'
    elif args.cpu:
        device = 'cpu'
    else:
        raise SystemExit('error: no GPU visible; pass --gpus N (or --cpu for a tiny CPU test)')
    torch.set_num_threads(min(4, max(1, args.workers)))
    extra = dict(role=ROLE, recipe=str(RECIPE.relative_to(paths.ROOT)), recipe_sha256=recipe_sha, code_sha256=code,
                 device=device, gpu=torch.cuda.get_device_name(0) if device == 'cuda' else 'n/r: CPU',
                 cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_tf32=torch.backends.cudnn.allow_tf32,
                 matmul_tf32=torch.backends.cuda.matmul.allow_tf32, limit=args.limit,
                 jobs=[f'{part}/f{fold}' for fold, part, *_ in jobs])
    with StepLog(args.release, STEP, packages=PACKAGES, extra=extra) as log:
        loaded = None
        for fold, part, ids, csv_path, side_path, expect in jobs:
            if loaded is None or loaded[0] != fold:
                loaded = None
                if device == 'cuda':
                    torch.cuda.empty_cache()
                log.begin(f'load f{fold}', 1)
                started = time.monotonic()
                reader = load_reader(model_folder(args.release, recipe, fold), device, name=f'f{fold}')
                if reader.weights_sha256 != expect['weights_sha256']:
                    raise RuntimeError('loaded weights differ from their config')
                loaded = (fold, reader)
                log.advance()
                log.metric(**{f'load_f{fold}_s': round(time.monotonic() - started, 1)})
            reader = loaded[1]
            started_at, started = now(), time.monotonic()
            row_ids, texts, log_probs = predict_part(reader, ids, recipe, args.limit, args.workers, log,
                                                     f'{part} f{fold}', keep_emissions=args.emissions)
            if device == 'cuda':
                log.peak_gpu_memory = int(torch.cuda.max_memory_allocated())
            if side_path.exists():
                side_path.unlink()
            write_csv(csv_path, ['ID', 'text'], [[i, t] for i, t in zip(row_ids, texts)])
            digest = sha256(csv_path)
            elapsed = round(time.monotonic() - started, 1)
            sidecar = dict(expect, part=part, rows=len(row_ids), ids_sha256=ids_digest(row_ids), csv_sha256=digest,
                           limit=args.limit, smoke=args.limit is not None, decode='greedy CTC (blank 0), no language model',
                           no_answer=[], empty_answers=sum(1 for t in texts if t == ''),
                           batching=dict(recipe['batching']), device=extra['gpu'],
                           peak_gpu_memory_bytes=log.peak_gpu_memory, started=started_at, finished=now(),
                           elapsed_s=elapsed)
            write_json(side_path, sidecar)
            record_output(log, csv_path, digest)
            if args.emissions:
                path = paths.run_dir(args.release) / 'emissions' / ROLE / part / f'f{fold}.npz'
                write_emissions(path, row_ids, log_probs, reader.codec)
                record_output(log, path, sha256(path))
            log.metric(**{f'{part}_f{fold}': dict(rows=len(row_ids), seconds=elapsed)})
            print(f'{shown(csv_path)}: {len(row_ids)} rows in {elapsed} s', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
