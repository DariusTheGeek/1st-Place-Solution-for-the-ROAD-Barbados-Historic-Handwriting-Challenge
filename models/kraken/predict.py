"""Step 17: Kraken medium reader -> up to 25 alternatives per row, with their fused scores.

    python -m models.kraken.predict --release bundle-001 [--folds 0-4] [--rows test|oof|all]
                                    [--limit N] [--workers 4] [--force]
    (normally through: bash scripts/17_kraken.sh --gpus 0 ...)

For fold k and part `test` (the Test.csv rows in Test.csv order, language model char6_all) or
`oof` (fold k's held-out Train.csv rows in Train.csv order, language model char6_f<k>):

  1. the fold's checkpoint computes CTC emissions on the GPU, one line image at a time;
  2. CPU workers run the language-model fused prefix beam search on them (models/kenlm/fusion.py);
  3. outputs/runs/<release>/predictions/kraken_medium/<part>/f<k>.jsonl gets one line per row,
     {"ID": ..., "nbest": [{"text": ..., "score": ...}, ...]}, best first, and f<k>.json the sidecar.

A row without any hypothesis is written with "nbest": [] and listed under "no_answer" in the
sidecar. Inputs (images, weights, language models) are checked first; outputs that already verify
against the current weights, language model, recipe, code and row list are skipped unless --force.
--limit output is a smoke artifact, never a submission. The step always reads whole parts: --ids is
refused.
"""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
import time

import numpy as np
import yaml

from common import data, paths, provenance
from common.provenance import canonical_hash
from common.cli import parts as part_names, step_parser
from common.io import read_json, sha256, write_json, write_jsonl
from common.progress import StepLog, now

ROLE = 'kraken_medium'
STEP = '17_kraken'
RECIPE = paths.CONFIGS / 'recipes' / f'{ROLE}.yaml'
LM_DIR = paths.ARTIFACTS / 'lm'
CODE = [paths.ROOT / 'models' / 'kraken' / name for name in ('predict.py', 'model.py', 'codec.py')] + \
       [paths.ROOT / 'models' / 'kenlm' / 'fusion.py']
PACKAGES = ['torch', 'kraken', 'numpy', 'pillow', 'safetensors', 'kenlm', 'PyYAML']


def rel(path):
    """Repository-relative text of a path (absolute when it lies outside the repository)."""
    try:
        return str(path.resolve().relative_to(paths.ROOT))
    except ValueError:
        return str(path.resolve())


def load_recipe():
    recipe = yaml.safe_load(RECIPE.read_text(encoding='utf-8'))
    if recipe.get('role') != ROLE:
        raise ValueError(f'{RECIPE} is not the {ROLE} recipe')
    return recipe, canonical_hash(recipe)


def code_hash():
    return provenance.reader_code('kraken')


def check_weights(release, recipe, folds, allow_smoke=False):
    """Every file of the requested folds, against the release's manifest fragment of the role (bytes and
    SHA-256; models/releases.py). A smoke release (bounded training) is read only with ``allow_smoke``."""
    from models import releases
    fragment = releases.fragment_file(release, ROLE)
    if not fragment.exists():
        raise FileNotFoundError(f'missing {rel(fragment)}')
    manifest = read_json(fragment)
    if manifest.get('release') != release:
        raise ValueError(f'{rel(fragment)} describes release '
                         f'{manifest.get("release")!r}, not {release!r}')
    releases.check_smoke(manifest, allow_smoke)
    out = {}
    for fold in folds:
        entry = manifest['folds'][f'f{fold}']
        folder = paths.release_dir(release) / recipe['weights']['dir'] / f'f{fold}'
        for f in entry['files']:
            path = folder / f['name']
            if not path.is_file() or path.is_symlink():
                raise FileNotFoundError(f'missing weight file {rel(path)}; '
                                        f'run scripts/01_get_weights.sh --release {release}')
            if path.stat().st_size != f['bytes'] or sha256(path) != f['sha256']:
                raise ValueError(f'{rel(path)} does not match the manifest')
        model = folder / recipe['weights']['model']
        out[fold] = dict(folder=folder, model=model, codec=folder / recipe['weights']['codec'],
                         config=folder / recipe['weights']['config'],
                         sha256=next(f['sha256'] for f in entry['files'] if f['name'] == model.name))
    return out


def check_config(weights, recipe):
    """The staged config.json must agree with the recipe on architecture and preprocessing.

    Returns its class count: a property of the checkpoint, not of the recipe (checked against the
    loaded checkpoint and codec.json by the caller)."""
    cfg = read_json(weights['config'])
    model = {k: v for k, v in cfg['model'].items() if k != 'classes'}
    for section, staged in (('model', model), ('preprocess', cfg['preprocess'])):
        if staged != recipe[section]:
            raise ValueError(f'{rel(weights["config"])}: section {section!r} '
                             f'differs from {rel(RECIPE)}')
    return cfg['model']['classes']


def check_language_models(recipe, names):
    """The shipped language models (artifacts/lm/<name>.arpa) must match configs/kenlm.yaml."""
    config = yaml.safe_load((paths.CONFIGS / 'kenlm.yaml').read_text(encoding='utf-8'))
    if config.get('space_token') != recipe['decode']['space_token']:
        raise ValueError('language-model space token differs from the recipe')
    out = {}
    for name in sorted(names):
        path = LM_DIR / f'{name}.arpa'
        expected = config['models'][name]['sha256']
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f'{rel(path)} is missing or does not match configs/kenlm.yaml')
        out[name] = dict(name=name, file=str(rel(path)), sha256=expected, path=path)
    return out


def lm_name(recipe, part, fold):
    return recipe['decode']['language_models'][part].format(fold=fold)


def part_ids(part, fold, limit):
    ids = data.test_ids() if part == 'test' else data.fold_ids(fold)
    return ids[:limit] if limit else ids


def verified(out, sidecar, identity, ids):
    if not out.is_file() or not sidecar.is_file():
        return False
    try:
        side = read_json(sidecar)
        if any(side.get(k) != v for k, v in identity.items()) or sha256(out) != side.get('sha256'):
            return False
        with open(out, encoding='utf-8') as f:
            got = [json.loads(line)['ID'] for line in f if line.strip()]
        return got == ids
    except (OSError, ValueError, KeyError):
        return False


def run_part(reader, log, ids, lm, recipe, workers):
    """Emissions on the GPU feed a pool of CPU decoders; results come back in row order."""
    import torch
    from models.kenlm import fusion
    d = recipe['decode']
    settings = dict(beam=d['beam'], prune=d['prune'], frame_topk=d['frame_topk'], nbest=d['nbest'])
    results = {}
    pending = deque()

    def collect():
        rid, alternatives = pending.popleft().result()
        results[rid] = alternatives
        log.advance()

    ctx = multiprocessing.get_context('spawn')
    # relative to the working directory, so kenlm's own loading messages carry no machine path
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=fusion.init_worker,
                             initargs=(os.path.relpath(lm['path']), d['lm_alpha'], d['length_bonus'],
                                       reader.index_to_char, settings, d['space_token'])) as pool:
        for rid in ids:
            emissions = reader.emissions(paths.image_path(rid))
            if emissions.ndim != 2 or emissions.shape[1] != reader.reader.num_classes or \
                    not np.isfinite(emissions).all():
                raise FloatingPointError(f'{rid}: invalid emissions {emissions.shape}')
            pending.append(pool.submit(fusion.worker_nbest, (rid, emissions)))
            while len(pending) > 4 * workers:
                collect()
        while pending:
            collect()
    log.peak_gpu_memory = torch.cuda.max_memory_allocated()
    return results


def main(argv=None):
    parser = step_parser('Kraken medium reader: language-model fused top-25 alternatives per row')
    args = parser.parse_args(argv)
    if args.ids is not None:
        parser.error('step 17 always reads whole parts and does not take --ids; use --limit N for a bounded run')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be at least 1')
    if args.workers < 1:
        parser.error('--workers must be at least 1')
    recipe, recipe_hash = load_recipe()
    plan = [(fold, part) for fold in args.folds for part in part_names(args.rows)]

    data.verify_csvs()
    weights = check_weights(args.release, recipe, args.folds, allow_smoke=args.limit is not None)
    lms = check_language_models(recipe, {lm_name(recipe, p, f) for f, p in plan})
    rows = {(f, p): part_ids(p, f, args.limit) for f, p in plan}
    missing = sorted({i for ids in rows.values() for i in ids if not paths.image_path(i).is_file()})
    if missing:
        raise FileNotFoundError(f'{len(missing)} images missing (first: {missing[:5]}); run scripts/00_get_data.sh')
    code = code_hash()

    with StepLog(args.release, STEP, packages=PACKAGES,
                 extra=dict(role=ROLE, recipe=str(rel(RECIPE)), recipe_sha256=recipe_hash,
                            code_sha256=code)) as log:
        todo = []
        for fold, part in plan:
            out = paths.predictions_file(args.release, ROLE, part, fold, '.jsonl')
            sidecar = out.with_suffix('.json')
            ids = rows[(fold, part)]
            lm = lms[lm_name(recipe, part, fold)]
            identity = dict(role=ROLE, release=args.release, part=part, fold=fold, recipe_sha256=recipe_hash,
                            code_sha256=code, weights_sha256=weights[fold]['sha256'],
                            language_model=dict(name=lm['name'], file=lm['file'], sha256=lm['sha256']),
                            rows=len(ids), limit=args.limit, images_sha256=data.images_sha256(ids),
                            release_signature=provenance.release_signature(args.release, ROLE),
                            ids_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest())
            if not args.force and verified(out, sidecar, identity, ids):
                print(f'f{fold}/{part}: {len(ids)} rows already verified ({rel(out)}); skipping',
                      flush=True)
                log.output(out, sha256(out))
                continue
            todo.append((fold, part, out, sidecar, ids, lm, identity))
        if not todo:
            print('nothing to do: every requested output already verifies', flush=True)
            log.metric(computed=0)
            return

        import torch
        from models.kraken.codec import read_codec_file
        from models.kraken.model import Reader, configure_torch
        configure_torch()
        if not torch.cuda.is_available():
            raise RuntimeError('the Kraken reader needs a CUDA GPU: pass --gpus to scripts/17_kraken.sh')
        device = torch.cuda.get_device_name(0)
        computed = 0
        for fold in sorted({t[0] for t in todo}):
            w = weights[fold]
            classes = check_config(w, recipe)
            reader = Reader(w['model'], recipe, 'cuda:0')
            if classes != reader.reader.num_classes:
                raise ValueError(f'{rel(w["config"])}: {classes} classes, the checkpoint has {reader.reader.num_classes}')
            c2l, codec_classes = read_codec_file(w['codec'])
            if c2l != reader.codec.c2l or codec_classes != classes:
                raise ValueError(f'{rel(w["codec"])} differs from the checkpoint codec')
            for _, part, out, sidecar, ids, lm, identity in [t for t in todo if t[0] == fold]:
                started, t0 = now(), time.monotonic()
                log.begin(f'f{fold}/{part}', len(ids))
                results = run_part(reader, log, ids, lm, recipe, args.workers)
                write_jsonl(out, [dict(ID=i, nbest=results[i]) for i in ids])
                digest = sha256(out)
                write_json(sidecar, dict(identity, sha256=digest, no_answer=[i for i in ids if not results[i]],
                                         smoke=args.limit is not None, nbest_max=recipe['decode']['nbest'],
                                         recipe=str(rel(RECIPE)),
                                         weights=str(rel(w['model'])),
                                         decode={k: recipe['decode'][k] for k in ('beam', 'frame_topk', 'prune',
                                                 'lm_alpha', 'length_bonus', 'nbest', 'space_token')},
                                         device=device, started=started, finished=now(),
                                         elapsed_s=round(time.monotonic() - t0, 1),
                                         peak_gpu_memory_bytes=log.peak_gpu_memory))
                log.output(out, digest)
                computed += 1
                print(f'f{fold}/{part}: wrote {len(ids)} rows to {rel(out)} '
                      f'in {time.monotonic() - t0:.1f}s', flush=True)
            del reader
            torch.cuda.empty_cache()
        log.metric(computed=computed)


if __name__ == '__main__':
    main()
