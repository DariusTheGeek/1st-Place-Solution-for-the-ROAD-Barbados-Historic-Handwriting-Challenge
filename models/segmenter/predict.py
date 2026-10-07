"""Step 02: model-predicted word cuts for test rows and held-out training rows.

    python -m models.segmenter.predict --release bundle-001 --rows test|oof|all [--limit N] [--force]

Writes ``outputs/runs/<release>/cuts/<part>.jsonl`` plus its stamp ``<part>.json`` (contract in
``preprocessing/cuts.py``). ``test`` covers every Test.csv row; ``oof`` covers the training rows
of the requested folds (all 4,098 rows with the default ``--folds 0-4``), in Train.csv order.
``--limit N`` keeps the first N test rows, or the first N rows of each requested fold (the rows
the readers take with the same flag), and marks the file as a smoke artifact.

The seven staged model folders are checked against the tracked manifest fragment
``artifacts/manifests/parts/segmenter.json`` (``config.json`` first; every file, weights included,
before loading). A part is skipped unless ``--force`` when its verified file already covers the
requested rows and its stamp names the same models, recipe and code (``code_sha256`` over the code
that computes cuts). The step always reads whole parts: ``--ids`` is refused.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import sys
import time

os.environ.setdefault('HF_HUB_OFFLINE', '1')

import yaml  # noqa: E402

from common import data, paths  # noqa: E402
from common.cli import parts, step_parser  # noqa: E402
from common.progress import StepLog  # noqa: E402
from models.convnext import staged  # noqa: E402
from preprocessing import cuts as contract  # noqa: E402

STEP = '02_cuts'
ROLE = 'segmenter'
RECIPE = paths.CONFIGS / 'recipes' / 'segmenter.yaml'
PACKAGES = ('torch', 'torchvision', 'timm', 'numpy', 'pillow', 'safetensors')
# The code that computes the cuts; its hash is stamped into every cut file.
CODE = tuple(paths.ROOT / name for name in ('models/segmenter/predict.py', 'models/segmenter/model.py',
                                            'models/convnext/model.py', 'models/convnext/codec.py',
                                            'preprocessing/cuts.py'))


def shown(path):
    """Path for messages: repository-relative when possible."""
    return os.path.relpath(path, paths.ROOT)


def record_output(log, path, digest):
    """StepLog.output for paths inside the repository; a metric entry otherwise."""
    try:
        log.output(path, digest)
    except ValueError:
        log.metric(**{f'output {path}': digest})


TRAINING_SECTIONS = ('training', 'align', 'crop_bank')


def load_recipe(path=RECIPE):
    """``(recipe, hash)``; the hash covers the inference settings only (training sections excluded)."""
    recipe = yaml.safe_load(path.read_text(encoding='utf-8'))
    if recipe.get('inference') != dict(rows_per_pass=1, dtype='float32', autocast=False):
        raise SystemExit(f'error: {shown(path)}: only rows_per_pass 1, float32, no autocast are implemented')
    if recipe['policy']['count'] not in contract.COUNT_RULES:
        raise SystemExit(f'error: {shown(path)}: unknown count rule {recipe["policy"]["count"]!r}')
    inference = {k: v for k, v in recipe.items() if k not in TRAINING_SECTIONS}
    digest = hashlib.sha256(json.dumps(inference, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()
    return recipe, digest


def code_sha256(files=CODE):
    """SHA-256 over the repository-relative name and the bytes of each code file."""
    h = hashlib.sha256()
    for path in files:
        h.update(str(path.relative_to(paths.ROOT)).encode('utf-8') + b'\0' + path.read_bytes() + b'\0')
    return h.hexdigest()


def part_ids(part, folds, limit):
    """Rows of one part: Test.csv order, or the training rows of ``folds`` in Train.csv order. With
    ``limit``: the first ``limit`` test rows, or the first ``limit`` rows of each fold (as the readers)."""
    if part == 'test':
        ids = list(data.test_ids())
        return ids if limit is None else ids[:limit]
    membership = data.folds()
    if limit is None:
        return [k for k, _ in data.train_rows() if membership[k] in folds]
    chosen = {i for fold in folds for i in data.fold_ids(fold)[:limit]}
    return [k for k, _ in data.train_rows() if k in chosen]


def model_names(recipe):
    return sorted(s['name'] for s in recipe['count_readers'] + recipe['gap_finders'])


def expected_hashes(release, recipe):
    """Cut-model hashes from the staged config files, each checked against the release manifest (cheap;
    the weight files are checked before loading)."""
    names = model_names(recipe)
    for name in names:
        try:
            staged.check_config(release, ROLE, f'segmenter/{name}')
        except staged.ManifestError as error:
            raise SystemExit(f'error: {error}')
    found = contract.release_cut_models(release)
    return {n: found[n] for n in names}


def verify_staged_files(release, recipe):
    """Every staged file of the seven cut models against the release manifest (bytes and SHA-256)."""
    for name in model_names(recipe):
        try:
            _, files = staged.folder_files(release, ROLE, f'segmenter/{name}')
            staged.verify_files(release, f'segmenter/{name}', files)
        except staged.ManifestError as error:
            raise SystemExit(f'error: {error}')


def current(out_dir, part, ids, *, limit, models, recipe_sha256, code_sha256):
    """True when an existing cut file verifies, covers ``ids`` and was made by the same models, recipe and code."""
    if not contract.covers(out_dir, part, ids, limit=limit, models=models, recipe_sha256=recipe_sha256):
        return False
    try:
        stamp, records = contract.read_verified(out_dir, part)
        return (stamp.get('code_sha256') == code_sha256
                and stamp.get('images_sha256') == data.images_sha256([r['ID'] for r in records]))
    except (OSError, ValueError):
        return False


def run_part(models, part, ids, workers, log):
    from models.segmenter.model import cut_row, prepare_row

    log.begin(part, len(ids))
    records = []
    window = max(2, 2 * workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        position = 0
        while position < len(ids) and len(pending) < window:
            pending.append(pool.submit(prepare_row, models, ids[position], paths.image_path(ids[position])))
            position += 1
        while pending:
            prepared = pending.popleft().result()
            if position < len(ids):
                pending.append(pool.submit(prepare_row, models, ids[position], paths.image_path(ids[position])))
                position += 1
            records.append(cut_row(models, prepared))
            if models.device == 'cuda':
                import torch

                log.peak_gpu_memory = int(torch.cuda.max_memory_allocated())
            log.advance()
    return records


def main(argv=None):
    p = step_parser('Model-predicted word cuts (two word-count readers + five gap finders).')
    p.add_argument('--cpu', action='store_true', help='allow running without a GPU (slow; tiny tests only)')
    args = p.parse_args(argv)
    if args.ids is not None:
        raise SystemExit('error: step 02 always cuts whole parts and does not take --ids; '
                         'use --limit N for a bounded run')
    if args.limit is not None and args.limit < 1:
        raise SystemExit('error: --limit must be at least 1')
    workers = max(1, args.workers)
    recipe, recipe_sha = load_recipe()
    code = code_sha256()
    requested = {part: part_ids(part, args.folds, args.limit) for part in parts(args.rows)}
    hashes = expected_hashes(args.release, recipe)
    out_dir = contract.cuts_dir(args.release)
    todo = {part: ids for part, ids in requested.items()
            if args.force or not current(out_dir, part, ids, limit=args.limit, models=hashes,
                                         recipe_sha256=recipe_sha, code_sha256=code)}
    for part in requested:
        if part not in todo:
            print(f'cuts/{part}.jsonl already verified for {len(requested[part])} rows; skipping (use --force to redo)')
    if not todo:
        return 0
    missing = [i for ids in todo.values() for i in ids if not paths.image_path(i).is_file()]
    if missing:
        raise SystemExit(f'error: {len(missing)} images missing under data/images/ (first: {missing[0]}); '
                         'run scripts/00_get_data.sh')
    verify_staged_files(args.release, recipe)

    import torch

    if torch.cuda.is_available():
        device = 'cuda'
    elif args.cpu:
        device = 'cpu'
    else:
        raise SystemExit('error: no GPU visible; pass --gpus N (or --cpu for a tiny CPU test)')
    torch.set_num_threads(min(4, workers))
    extra = dict(recipe=str(RECIPE.relative_to(paths.ROOT)), recipe_sha256=recipe_sha, code_sha256=code, device=device,
                 gpu=torch.cuda.get_device_name(0) if device == 'cuda' else 'n/r: CPU',
                 cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_tf32=torch.backends.cudnn.allow_tf32,
                 matmul_tf32=torch.backends.cuda.matmul.allow_tf32, limit=args.limit,
                 folds=list(args.folds), parts={k: len(v) for k, v in todo.items()})
    with StepLog(args.release, STEP, packages=PACKAGES, extra=extra) as log:
        from models.segmenter.model import load_cut_models

        log.begin('load', 1)
        started = time.monotonic()
        models = load_cut_models(paths.release_dir(args.release), recipe, device)
        if models.hashes != hashes:
            raise RuntimeError('loaded cut models differ from their staged config files')
        log.advance()
        log.metric(load_s=round(time.monotonic() - started, 1))
        for part, ids in todo.items():
            started = time.monotonic()
            records = run_part(models, part, ids, workers, log)
            if device == 'cuda':
                log.peak_gpu_memory = int(torch.cuda.max_memory_allocated())
            stamp = contract.write_cuts(out_dir, part, records, dict(
                release=args.release, limit=args.limit, folds=list(args.folds) if part == 'oof' else None,
                models=hashes, recipe_sha256=recipe_sha, code_sha256=code, images_sha256=data.images_sha256(ids)))
            elapsed = time.monotonic() - started
            record_output(log, out_dir / f'{part}.jsonl', stamp['jsonl_sha256'])
            record_output(log, out_dir / f'{part}.json', contract.sha256(out_dir / f'{part}.json'))
            summary = dict(rows=len(records), seconds=round(elapsed, 1),
                           rows_per_s=round(len(records) / elapsed, 3) if elapsed else None,
                           abstain=sum(r['abstain'] for r in records),
                           words=sum(r['word_count'] for r in records),
                           peak_gpu_memory_bytes=log.peak_gpu_memory)
            log.metric(**{part: summary})
            print(f'cuts/{part}.jsonl: {json.dumps(summary)}', flush=True)
            if args.limit is not None:
                print(f'cuts/{part}.jsonl is a --limit {args.limit} smoke artifact, not usable for a full run')
    return 0


if __name__ == '__main__':
    sys.exit(main())
