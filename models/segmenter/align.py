"""Word boundaries of labelled training rows by exact-reference CTC forced alignment, out of fold.

    python -m models.segmenter.align --release <name> [--folds 0-4] [--limit N] [--reader-dir TEMPLATE] [--force]

Every held-out row of fold k is aligned through the fold-k ConvNeXt-large reader, which never
trained on that row. The exact reference (Train.csv ``Target``, not normalised) is encoded with the
reader's codec and the best CTC path through the reader's frame posteriors (Viterbi over the
blank-interleaved lattice; ties prefer staying, then stepping, then skipping) gives every character
a frame span. Each whitespace run between two words yields one boundary: the centre of the frames
from the start of the run's first space to the end of its last space, mapped to full-image pixels
as ``frame * width / frames``. A row therefore gets exactly ``words - 1`` boundaries.

Abstaining, so derived training data never rests on a doubtful boundary:
  * a row abstains (no boundaries) when its reference has a character outside the codec or no
    legal CTC path exists;
  * a boundary is accepted only when its evidence, the mean posterior of the space class over the
    run's frames, reaches ``min_space_evidence`` (recipe ``align``);
  * ``usable`` = the row aligned and every boundary was accepted. Gap-finder labels and crops use
    usable rows only.

Output: ``outputs/runs/<release>/align/oof.jsonl`` (Train.csv order) and its stamp ``oof.json``,
in the cut-file row format of ``preprocessing/cuts.py`` (``ID, width, height, band_px, cuts`` +
raw fields). Read it with ``preprocessing.cuts.load_alignment``. The band is the same pixels-only
main-line band as the cut step. Reader inference runs ``rows_per_pass`` rows at a time in
width-sorted batches. The default readers are ``weights/releases/<release>/convnext_large/f{fold}``;
``--reader-dir`` takes another folder pattern containing ``{fold}`` (for example the endpoints of
newly trained readers, ``outputs/runs/<release>/train/convnext_large_f{fold}/endpoint``).

Out of fold, enforced: before anything is computed, the reader for fold k must be shown, from what
its package records, to have been held out on fold k (so it never trained on fold k's rows):

  * a staged release reader: the release's manifest fragment of ``convnext_large``
    (``artifacts/manifests/parts/convnext_large.json`` for the published release,
    ``artifacts/manifests/<release>/convnext_large.json`` for a release built by ``run_training.sh``)
    lists its folder under fold k and its ``config.json`` matches the fragment (every file is checked
    against the fragment before loading);
  * a trained endpoint: its ``training.json`` (written by ``scripts/train/convnext_large.sh``) names
    ``convnext_large_f<k>`` and binds its training rows to exactly the labelled rows outside fold k
    and its held-out rows to fold k's rows.

Any other reader, a pattern without ``{fold}`` and two folds with the same weights are refused.
The stamp lists, per fold, the reader's hashes and this evidence (``readers``).
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

os.environ.setdefault('HF_HUB_OFFLINE', '1')

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from common import data, paths  # noqa: E402
from common.cli import step_parser  # noqa: E402
from common.io import sha256  # noqa: E402
from common.progress import StepLog  # noqa: E402
from models.convnext import staged  # noqa: E402
from preprocessing import cuts as contract  # noqa: E402

RECIPE = paths.CONFIGS / 'recipes' / 'segmenter.yaml'
STEP = 'train_align'
READER_ROLE = 'convnext_large'
PACKAGES = ('torch', 'timm', 'numpy', 'pillow', 'safetensors')
NEG_INF = -np.inf


class AlignmentError(ValueError):
    """The reference cannot be aligned to the frame posteriors."""


class OutOfFoldError(ValueError):
    """A reader's package does not show which fold it was held out on."""


# ----------------------------------------------------------------------------------------------
# Viterbi forced alignment (numpy)
# ----------------------------------------------------------------------------------------------


def force_align(log_probs, target_ids, blank_id=0):
    """Best CTC path for ``target_ids`` through ``[T, V]`` log-posteriors.

    Returns ``(spans, path_log_probability)`` where ``spans[i] = (start_frame, end_frame)`` (half
    open) is the run of frames that emit target character ``i``.
    """
    log_probs = np.asarray(log_probs, dtype=np.float64)
    if log_probs.ndim != 2:
        raise AlignmentError('log_probs must be [frames, classes]')
    frames, classes = log_probs.shape
    target = [int(t) for t in target_ids]
    if not target:
        raise AlignmentError('empty target')
    if any(t == blank_id or t < 0 or t >= classes for t in target):
        raise AlignmentError('target class outside the vocabulary or equal to blank')
    repeats = sum(1 for i in range(1, len(target)) if target[i] == target[i - 1])
    if frames < len(target) + repeats:
        raise AlignmentError(f'{frames} frames cannot hold a {len(target)}-character target')
    states = np.full(2 * len(target) + 1, blank_id, dtype=np.int64)
    states[1::2] = target
    count = states.size
    emit = log_probs[:, states]
    skip_allowed = np.zeros(count, dtype=bool)
    skip_allowed[2:] = (states[2:] != blank_id) & (states[2:] != states[:-2])
    score = np.full(count, NEG_INF)
    score[0] = emit[0, 0]
    if count > 1:
        score[1] = emit[0, 1]
    back = np.zeros((frames, count), dtype=np.int8)
    for frame in range(1, frames):
        stay = score
        step = np.concatenate(([NEG_INF], score[:-1]))
        skip = np.where(skip_allowed, np.concatenate(([NEG_INF, NEG_INF], score[:-2])), NEG_INF)
        stacked = np.stack([stay, step, skip], axis=0)
        choice = stacked.argmax(axis=0)
        back[frame] = choice
        score = stacked[choice, np.arange(count)] + emit[frame]
    terminal = max([count - 1] + ([count - 2] if count >= 2 else []), key=lambda s: score[s])
    total = float(score[terminal])
    if not np.isfinite(total):
        raise AlignmentError('no legal alignment path')
    path = np.empty(frames, dtype=np.int64)
    state = terminal
    for frame in range(frames - 1, -1, -1):
        path[frame] = state
        if frame > 0:
            state -= int(back[frame, state])
    spans = []
    for frame, state in enumerate(path):
        if state % 2 == 0:
            continue
        index = (int(state) - 1) // 2
        if spans and spans[-1][0] == index:
            spans[-1] = (index, spans[-1][1], frame + 1)
        else:
            spans.append((index, frame, frame + 1))
    if len(spans) != len(target) or any(s[0] != i for i, s in enumerate(spans)):
        raise AlignmentError('the path does not visit every target character exactly once')
    return [(start, end) for _, start, end in spans], total


def whitespace_runs(text):
    """Half-open ``(start, end)`` index runs of whitespace in the exact text."""
    runs, start = [], None
    for index, char in enumerate(text):
        if char.isspace() and start is None:
            start = index
        elif not char.isspace() and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(text)))
    return runs


def span_probability(log_probs, class_id, start, end):
    if end <= start:
        return 0.0
    return float(np.exp(log_probs[start:end, int(class_id)]).mean())


def word_boundaries(text, spans, log_probs, class_ids, width):
    """One boundary per whitespace run between two words: ``(x_px, evidence)`` in reading order."""
    frames = int(log_probs.shape[0])
    out = []
    for start, end in whitespace_runs(text):
        if start == 0 or end == len(text):
            continue                       # leading / trailing whitespace is not a word boundary
        low, high = spans[start][0], spans[end - 1][1]
        x_frame = (low + high) / 2.0
        evidence = float(np.mean([span_probability(log_probs, class_ids[i], spans[i][0], spans[i][1])
                                  for i in range(start, end)]))
        out.append((x_frame * float(width) / float(frames), evidence))
    return out


def align_row(row_id, text, log_probs, codec, width, height, band, fold, *, min_evidence, decimals=1):
    """Cut-file record for one labelled row (``abstain`` when no alignment exists)."""
    words = len(text.split())
    base = dict(ID=row_id, width=int(width), height=int(height), band_px=[int(band[0]), int(band[1])])
    reason, spans, total = None, None, None
    char_to_id = {c: i + 1 for i, c in enumerate(codec.symbols)}
    if words == 0:
        reason = 'empty_reference'
    elif any(c not in char_to_id for c in text):
        reason = 'character_outside_codec'
    else:
        class_ids = [char_to_id[c] for c in text]
        try:
            spans, total = force_align(log_probs, class_ids)
        except AlignmentError:
            reason = 'no_alignment_path'
    if reason is not None:
        return dict(base, cuts=[], boundaries=[], word_count=words, fold=fold, abstain=True, abstain_reason=reason,
                    cut_evidence=[], cut_accepted=[], usable=False, score_per_frame=None,
                    frames=int(log_probs.shape[0]))
    found = word_boundaries(text, spans, log_probs, class_ids, width)
    if len(found) != words - 1:
        raise AlignmentError(f'{row_id}: {len(found)} boundaries for {words} words')
    xs = [x for x, _ in found]
    accepted = [e >= min_evidence for _, e in found]
    return dict(base, cuts=[round(x, decimals) for x in xs], boundaries=xs, word_count=words, fold=fold,
                abstain=False, abstain_reason=None, cut_evidence=[e for _, e in found], cut_accepted=accepted,
                usable=all(accepted), score_per_frame=total / max(1, spans[-1][1]),
                frames=int(log_probs.shape[0]))


# ----------------------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------------------


def load_recipe(path=RECIPE):
    section = yaml.safe_load(Path(path).read_text(encoding='utf-8'))['align']
    digest = hashlib.sha256(json.dumps(section, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()
    return section, digest


def reader_folder(template, release, fold):
    path = Path(template.format(release=release, fold=fold))
    return path if path.is_absolute() else paths.ROOT / path


# ----------------------------------------------------------------------------------------------
# out-of-fold readers
# ----------------------------------------------------------------------------------------------


def canonical_sha256(value):
    """The hash the reader trainer binds its rows with (``models.convnext.train.canonical_sha256``)."""
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def fold_bindings(fold):
    """What the training record of the ConvNeXt-large reader held out on ``fold`` binds: its name, its
    training rows (the labelled rows of every other fold, ID order) and its held-out IDs (fold ``fold``)."""
    membership = data.folds()
    labelled = sorted(data.train_rows())
    return dict(name=f'{READER_ROLE}_f{fold}',
                rows_sha256=canonical_sha256([[i, t] for i, t in labelled if membership[i] != fold]),
                validation_sha256=canonical_sha256([i for i, _ in labelled if membership[i] == fold]))


def held_out_fold(folder):
    """``(fold, evidence)``: the fold a reader folder was held out on, as its package records it (a staged
    release reader: the manifest fragment; a trained endpoint: its training.json). Raises OutOfFoldError."""
    folder = Path(folder)
    located = staged.release_folder(folder)
    if located is not None:
        release, relative = located
        try:
            entry, _, _ = staged.check_config(release, READER_ROLE, relative)
        except staged.ManifestError as error:
            raise OutOfFoldError(str(error)) from error
        source = staged.fragment_name(release, READER_ROLE)
        if not isinstance(entry.get('fold'), int):
            raise OutOfFoldError(f'{source} records no fold for {relative}')
        return entry['fold'], dict(source=source, release=release, folder=relative)
    record = folder / 'training.json'
    if not record.is_file():
        raise OutOfFoldError(f'{staged.shown(folder)} records no held-out fold: use the staged release readers '
                             f'(weights/releases/<release>/{READER_ROLE}/f{{fold}}) or endpoints written by '
                             'scripts/train/convnext_large.sh (they carry training.json)')
    info = json.loads(record.read_text(encoding='utf-8'))
    bindings = info.get('bindings') or {}
    match = re.fullmatch(rf'{READER_ROLE}_f(\d)', str(bindings.get('name', '')))
    if match is None or int(match.group(1)) not in data.FOLDS:
        raise OutOfFoldError(f'{staged.shown(record)}: not the training record of a {READER_ROLE} fold reader '
                             f'(name {bindings.get("name")!r})')
    fold = int(match.group(1))
    expected = fold_bindings(fold)
    if any(bindings.get(k) != expected[k] for k in ('rows_sha256', 'validation_sha256')):
        raise OutOfFoldError(f'{staged.shown(record)}: its training rows are not exactly the labelled rows outside '
                             f'fold {fold} (or its held-out rows are not fold {fold}\'s rows)')
    config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
    if info.get('weights_sha256') not in (None, config['weights']['sha256']):
        raise OutOfFoldError(f'{staged.shown(record)} describes other weights than {staged.shown(folder / "config.json")}')
    return fold, dict(source=staged.shown(record), step=info.get('step'), complete=info.get('complete'))


def check_readers(template, release, folds):
    """``(folders, models, readers)`` for the requested folds after the out-of-fold checks: ``models`` holds
    each reader's weight and config hashes, ``readers`` its held-out fold and the evidence. Raises SystemExit."""
    if '{fold}' not in template:
        raise SystemExit('error: --reader-dir must contain {fold}: each fold is aligned by its own held-out reader')
    folders, models, readers = {}, {}, {}
    for k in folds:
        try:
            folder = reader_folder(template, release, k)
        except (KeyError, IndexError, ValueError) as error:
            raise SystemExit(f'error: --reader-dir {template!r}: {error!r}')
        if not (folder / 'config.json').is_file():
            raise SystemExit(f'error: reader for fold {k} not found at {staged.shown(folder)}')
        try:
            held_out, evidence = held_out_fold(folder)
        except OutOfFoldError as error:
            raise SystemExit(f'error: fold {k}: {error}')
        if held_out != k:
            raise SystemExit(f'error: the reader at {staged.shown(folder)} was held out on fold {held_out}, so it '
                             f'trained on the rows of fold {k}; fold {k} needs its own held-out reader')
        config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
        folders[k] = folder
        models[f'f{k}'] = dict(weights_sha256=config['weights']['sha256'], config_sha256=sha256(folder / 'config.json'))
        readers[f'f{k}'] = dict(held_out_fold=held_out, **evidence)
    weights = [m['weights_sha256'] for m in models.values()]
    if len(set(weights)) != len(weights):
        raise SystemExit('error: two folds would be aligned with the same reader weights')
    return folders, models, readers


def verify_staged_readers(readers):
    """Every file of the staged release readers against the manifest fragment (before loading)."""
    for entry in readers.values():
        if entry.get('release') is None:
            continue                      # a trained endpoint: load_reader checks its weights against config.json
        try:
            _, files = staged.folder_files(entry['release'], READER_ROLE, entry['folder'])
            staged.verify_files(entry['release'], entry['folder'], files)
        except staged.ManifestError as error:
            raise SystemExit(f'error: {error}')


def run_fold(reader, ids, targets, fold, recipe, band_spec, log, workers):
    from models.convnext import model as lib

    geometry, records = reader.geometry, []

    def prepare(row_id):
        gray = lib.load_gray(paths.image_path(row_id))
        band = contract.select_band(gray, smoothing_window=band_spec['smoothing_window'],
                                    threshold_fraction=band_spec['threshold_fraction'],
                                    margin_fraction=band_spec['margin_fraction'])
        return gray.shape, band, lib.prepare_strip(gray, geometry)

    per_pass = int(recipe['rows_per_pass'])
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for start in range(0, len(ids), per_pass):
            chunk = ids[start:start + per_pass]
            prepared = list(pool.map(prepare, chunk))
            widths = [p[2][1] for p in prepared]
            log_probs = [None] * len(chunk)
            for batch in lib.width_batches(widths, int(recipe['width_budget']), int(recipe['max_rows'])):
                for index, lp in zip(batch, lib.reader_log_probs(reader, [prepared[i][2] for i in batch])):
                    log_probs[index] = lp
            for row_id, (shape, band, _), lp in zip(chunk, prepared, log_probs):
                records.append(align_row(row_id, targets[row_id], lp, reader.codec, shape[1], shape[0], band, fold,
                                         min_evidence=float(recipe['min_space_evidence'])))
                log.advance()
    return records


def main(argv=None):
    p = step_parser('Word boundaries of labelled rows by out-of-fold forced alignment.')
    p.add_argument('--reader-dir', default='weights/releases/{release}/convnext_large/f{fold}',
                   help='reader folder pattern with {fold} (and optionally {release}); each reader\'s package must '
                        'show that it was held out on its fold (release manifest or training.json)')
    p.add_argument('--cpu', action='store_true', help='allow running without a GPU (tiny tests only)')
    args = p.parse_args(argv)
    if args.ids is not None:
        raise SystemExit('error: --ids does not apply: the aligner reads every held-out row of the requested folds')
    if args.limit is not None and args.limit < 1:
        raise SystemExit('error: --limit must be at least 1')
    recipe, recipe_sha = load_recipe()
    band_spec = yaml.safe_load(RECIPE.read_text(encoding='utf-8'))['band']
    targets = dict(data.train_rows())
    per_fold = {k: data.fold_ids(k)[:args.limit] if args.limit else data.fold_ids(k) for k in args.folds}
    folders, models, readers = check_readers(args.reader_dir, args.release, args.folds)
    out_dir = contract.align_dir(args.release)
    wanted = [i for k in args.folds for i in per_fold[k]]
    if not args.force and contract.covers(out_dir, 'oof', wanted, limit=args.limit, models=models,
                                          recipe_sha256=recipe_sha):
        print(f'align/oof.jsonl already verified for {len(wanted)} rows; skipping (use --force to redo)')
        return 0
    missing = [i for i in wanted if not paths.image_path(i).is_file()]
    if missing:
        raise SystemExit(f'error: {len(missing)} images missing (first: {missing[0]}); run scripts/00_get_data.sh')
    verify_staged_readers(readers)

    import torch

    from models.convnext.model import load_reader

    device = 'cuda' if torch.cuda.is_available() else ('cpu' if args.cpu else None)
    if device is None:
        raise SystemExit('error: no GPU visible; pass --gpus N')
    workers = min(4, max(1, args.workers))
    torch.set_num_threads(workers)
    extra = dict(recipe_sha256=recipe_sha, reader_dir=args.reader_dir, folds=list(args.folds), limit=args.limit,
                 device=device, gpu=torch.cuda.get_device_name(0) if device == 'cuda' else 'n/r: CPU')
    with StepLog(args.release, STEP, packages=PACKAGES, extra=extra) as log:
        log.begin('align', len(wanted))
        records, started = [], time.monotonic()
        for k in args.folds:
            reader = load_reader(folders[k], device, name=f'f{k}')
            records += run_fold(reader, per_fold[k], targets, k, recipe, band_spec, log, workers)
            del reader
            if device == 'cuda':
                log.peak_gpu_memory = int(torch.cuda.max_memory_allocated())
                torch.cuda.empty_cache()
        order = {row_id: n for n, (row_id, _) in enumerate(data.train_rows())}
        records.sort(key=lambda r: order[r['ID']])
        stamp = contract.write_cuts(out_dir, 'oof', records, dict(
            kind='alignment', release=args.release, limit=args.limit, folds=list(args.folds), models=models,
            recipe_sha256=recipe_sha, reader_dir=args.reader_dir, readers=readers))
        summary = dict(rows=len(records), seconds=round(time.monotonic() - started, 1),
                       abstain=sum(r['abstain'] for r in records), usable=sum(r['usable'] for r in records),
                       boundaries=sum(len(r['cuts']) for r in records),
                       weak_boundaries=sum(not a for r in records for a in r['cut_accepted']),
                       abstain_reasons=sorted({r['abstain_reason'] for r in records if r['abstain']}),
                       peak_gpu_memory_bytes=log.peak_gpu_memory)
        log.metric(**summary)
        log.output(out_dir / 'oof.jsonl', stamp['jsonl_sha256'])
        print(f'align/oof.jsonl: {json.dumps(summary)}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
