"""Word n-gram crops for reader training, cut at aligned word boundaries: one generator for every fold.

    python -m preprocessing.crops --release <name> [--folds 0-4] [--align-from <name>] [--force]

For held-out fold V, crops come only from labelled rows of the other four folds (a held-out row
never makes a crop) whose alignment is usable (``models/segmenter/align.py``: aligned, every word
boundary accepted). A crop is a window of whole words: its left edge is the aligned boundary before
the first word (or the image edge), its right edge the boundary after the last word (or the image
edge); it keeps the full image height. Its label is the exact reference substring from the first character of the
first word to the last character of the last word (repeated spaces, case and punctuation kept).

Seven kinds, each a window policy over a row's words (window lengths 1-3 words around a target
word unless stated):
  generic     two uniformly placed windows of 1-4 words
  nearmiss    around words with a final-e spelling variant in the training text (``word`` / ``worde``)
  caretpunct  around words containing ``^`` or one of ``. , : ; ' -``
  case        around minority-case forms of words written both capitalised and lower-case
  numlatin    around words containing a digit, plus one 2-4 word window on rows without the
              common words "the of and to in said or for"
  tail        the last 1, 2, 3 and 4 words of rows with at least 8 words
  fivegram    5-word windows at stride 2 (plus the final 5 words)
Per kind: a ``random.Random(seed)`` generator draws the windows row by row (rows in ID order), the
candidate list is shuffled with the same generator, then crops are taken in that order with at
most ``per_parent_cap`` crops per row (4 for fivegram) until ``rows_per_kind``; windows narrower
than ``min_width_px`` or whose label would start or end with whitespace are skipped. The word lists
behind nearmiss and case come from the training rows of the fold only. Settings: ``crop_bank``
in ``configs/recipes/segmenter.yaml``.

Output: ``outputs/runs/<release>/crops/f<V>.jsonl`` + stamp ``f<V>.json``. Each row: ``crop_id``,
``kind``, ``parent_id``, ``parent_fold``, ``held_out_fold``, ``word_start``/``word_end``
(inclusive word indices), ``char_start``/``char_end`` (Python indices into the parent reference),
``text``, ``box`` ``[x0, 0, x1, height]`` (full-image pixels, right edge exclusive), parent size and
hashes, ``seed`` and ``duplicate_of`` (an earlier crop of another kind with the same parent, box
and text, else null). No image bytes are written: ``crop_image`` cuts a crop from its parent on
demand. Consumers call ``load_bank``, which re-checks the stamp, the fold safety and every label.
"""
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys

import yaml

from common import data, paths
from common.cli import step_parser
from common.io import read_json, sha256, write_json, write_jsonl

RECIPE = paths.CONFIGS / 'recipes' / 'segmenter.yaml'
KINDS = ('generic', 'nearmiss', 'caretpunct', 'case', 'numlatin', 'tail', 'fivegram')
STOPWORDS = {'the', 'of', 'and', 'to', 'in', 'said', 'or', 'for'}
PUNCT = ".,;:!?()[]&'\"-/~_"
PUNCT_CHARS = set(".,:;'-")


class CropError(ValueError):
    """A crop bank is missing, does not match its stamp, or breaks a fold-safety rule."""


def load_recipe(path=RECIPE):
    section = yaml.safe_load(Path(path).read_text(encoding='utf-8'))['crop_bank']
    return section, hashlib.sha256(json.dumps(section, sort_keys=True, separators=(',', ':'))
                                   .encode('utf-8')).hexdigest()


def text_sha256(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


# ----------------------------------------------------------------------------------------------
# word lists from the training text of one fold
# ----------------------------------------------------------------------------------------------


def word_lists(targets):
    """``{'final_e_variants': [...], 'minority_case_forms': [...]}`` from ``{ID: reference}``."""
    words = Counter(w for t in targets.values() for w in t.split())
    by_lower = {}
    for w in words:
        if w[:1].isalpha():
            by_lower.setdefault(w.lower(), set()).add(w)
    both_case = sorted(k for k, forms in by_lower.items()
                       if len({f[0].isupper() for f in forms if f[:1].isalpha()}) > 1)
    minority = set()
    for k in both_case:
        upper = sum(words[f] for f in by_lower[k] if f[0].isupper())
        lower = sum(words[f] for f in by_lower[k] if not f[0].isupper())
        for f in by_lower[k]:
            if words[f] and ((f[0].isupper() and upper < lower) or (not f[0].isupper() and lower < upper)):
                minority.add(f)
    variants = sorted(w for w in words if w.isalpha() and len(w) > 3 and w + 'e' in words)
    return dict(final_e_variants=variants, minority_case_forms=sorted(minority))


def candidate_windows(kind, target, n_words, lists, rng):
    """``[(first_word, last_word)]`` for one row; draws from ``rng`` in a fixed order."""
    tokens = target.split()
    spans = []

    def around(index):
        out = []
        for width in (1, 2, 3):
            lo = max(0, index - rng.randint(0, width - 1))
            out.append((lo, min(n_words - 1, lo + width - 1)))
        return out

    if kind == 'generic':
        for _ in range(2):
            width = rng.randint(1, 4)
            lo = rng.randint(0, max(0, n_words - width))
            spans.append((lo, min(n_words - 1, lo + width - 1)))
    elif kind == 'nearmiss':
        variants = set(lists['final_e_variants']) | {w + 'e' for w in lists['final_e_variants']}
        for index, token in enumerate(tokens):
            if token.strip(PUNCT) in variants:
                spans.extend(around(index))
    elif kind == 'caretpunct':
        for index, token in enumerate(tokens):
            if '^' in token or (set(token) & PUNCT_CHARS):
                spans.extend(around(index))
    elif kind == 'case':
        minority = set(lists['minority_case_forms'])
        for index, token in enumerate(tokens):
            if token.strip(PUNCT) in minority:
                spans.extend(around(index))
    elif kind == 'numlatin':
        lowered = {t.lower() for t in tokens}
        for index, token in enumerate(tokens):
            if re.search(r'\d', token):
                spans.extend(around(index))
        if not (lowered & STOPWORDS):
            width = rng.randint(2, 4)
            lo = rng.randint(0, max(0, n_words - width))
            spans.append((lo, min(n_words - 1, lo + width - 1)))
    elif kind == 'tail':
        if n_words >= 8:
            for width in (1, 2, 3, 4):
                spans.append((n_words - width, n_words - 1))
    elif kind == 'fivegram':
        if n_words >= 5:
            for lo in range(0, n_words - 4, 2):
                spans.append((lo, lo + 4))
            if (n_words - 5) % 2 != 0:
                spans.append((n_words - 5, n_words - 1))
    else:
        raise ValueError(f'unknown crop kind {kind!r}')
    return sorted({(lo, hi) for lo, hi in spans if 0 <= lo <= hi < n_words})


# ----------------------------------------------------------------------------------------------
# building and checking a bank
# ----------------------------------------------------------------------------------------------


def eligible_donors(fold, alignment, targets, membership):
    """Rows that may make crops for held-out fold ``fold`` (ID order)."""
    out = {}
    for row_id in sorted(targets):
        record = alignment.get(row_id)
        if membership[row_id] == fold or record is None or not record['usable']:
            continue
        if len(record['boundaries']) != len(targets[row_id].split()) - 1:
            raise CropError(f'{row_id}: aligned boundaries do not match its word count')
        out[row_id] = record
    return out


def build_bank(fold, alignment, targets, membership, recipe):
    """All crops for held-out fold ``fold``; returns ``(rows, stats)``."""
    training = {i: t for i, t in targets.items() if membership[i] != fold}
    lists = word_lists(training)
    donors = eligible_donors(fold, alignment, targets, membership)
    seed, total = int(recipe['seed']), int(recipe['rows_per_kind'])
    caps = {k: int(recipe['per_parent_cap_by_kind'].get(k, recipe['per_parent_cap'])) for k in recipe['kinds']}
    rows, first_seen, stats = [], {}, dict(donors=len(donors), per_kind={})
    for kind in recipe['kinds']:
        rng = random.Random(seed)
        candidates = []
        for row_id in sorted(donors):
            n_words = len(donors[row_id]['boundaries']) + 1
            for lo, hi in candidate_windows(kind, targets[row_id], n_words, lists, rng):
                candidates.append((row_id, lo, hi))
        rng.shuffle(candidates)
        taken, per_parent = 0, Counter()
        for row_id, lo, hi in candidates:
            if taken >= total:
                break
            if per_parent[row_id] >= caps[kind]:
                continue
            target, record = targets[row_id], donors[row_id]
            words = [(m.start(), m.end()) for m in re.finditer(r'\S+', target)]
            start, end = words[lo][0], words[hi][1]
            label = target[start:end]
            if not label or label != label.strip():
                continue
            width, height, bounds = int(record['width']), int(record['height']), record['boundaries']
            left = 0 if lo == 0 else int(round(bounds[lo - 1]))
            right = width if hi == len(words) - 1 else int(round(bounds[hi]))
            if right - left < int(recipe['min_width_px']):
                continue
            crop_id = f'{kind}-f{fold}__{row_id}__w{lo:02d}-{hi:02d}'
            key = (row_id, left, right, start, end)
            rows.append(dict(crop_id=crop_id, kind=kind, parent_id=row_id, parent_fold=membership[row_id],
                             held_out_fold=fold, word_start=lo, word_end=hi, char_start=start, char_end=end,
                             text=label, box=[left, 0, right, height], parent_width=width, parent_height=height,
                             parent_text_sha256=text_sha256(target), seed=seed, duplicate_of=first_seen.get(key)))
            first_seen.setdefault(key, crop_id)
            per_parent[row_id] += 1
            taken += 1
        stats['per_kind'][kind] = dict(rows=taken, candidates=len(candidates), parents=len(per_parent))
    stats.update(rows=len(rows), duplicates=sum(r['duplicate_of'] is not None for r in rows),
                 parents=len({r['parent_id'] for r in rows}), word_lists_sha256=hashlib.sha256(
                     json.dumps(lists, sort_keys=True).encode('utf-8')).hexdigest(),
                 final_e_variants=len(lists['final_e_variants']), minority_case_forms=len(lists['minority_case_forms']))
    check_rows(rows, fold, targets, membership)
    return rows, stats


def check_rows(rows, fold, targets, membership):
    """Fold safety, exact labels and boxes; raises CropError on the first violation."""
    seen = set()
    for r in rows:
        parent = r['parent_id']
        if r['crop_id'] in seen:
            raise CropError(f'duplicate crop id {r["crop_id"]}')
        seen.add(r['crop_id'])
        if membership.get(parent) is None or membership[parent] == fold or r['held_out_fold'] != fold:
            raise CropError(f'{r["crop_id"]}: parent is not in the training partition of fold {fold}')
        target = targets[parent]
        if target[r['char_start']:r['char_end']] != r['text'] or text_sha256(target) != r['parent_text_sha256']:
            raise CropError(f'{r["crop_id"]}: label is not the exact reference substring')
        x0, y0, x1, y1 = r['box']
        if not (0 <= x0 < x1 <= r['parent_width'] and y0 == 0 and y1 == r['parent_height']):
            raise CropError(f'{r["crop_id"]}: box outside the parent image')


def bank_dir(release):
    return paths.run_dir(release) / 'crops'


def load_bank(release, fold, *, directory=None):
    """Verified crop rows of held-out fold ``fold`` (stamp, fold safety, labels)."""
    directory = bank_dir(release) if directory is None else Path(directory)
    path, stamp_path = directory / f'f{fold}.jsonl', directory / f'f{fold}.json'
    if not stamp_path.is_file() or not path.is_file():
        raise CropError(f'{path} or its stamp is missing; run scripts/train/crops.sh')
    stamp = read_json(stamp_path)
    if stamp.get('held_out_fold') != fold or sha256(path) != stamp.get('jsonl_sha256'):
        raise CropError(f'{path} does not match its stamp')
    with open(path, encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if len(rows) != stamp['rows']:
        raise CropError(f'{path} row count differs from its stamp')
    if stamp.get('recipe_sha256') != load_recipe()[1]:
        raise CropError(f'{path} was built with other crop settings (recipe_sha256); run scripts/train/crops.sh')
    check_rows(rows, fold, dict(data.train_rows()), data.folds())
    return rows


def crop_image(record, image=None):
    """The crop as a PIL image, cut from its parent (opened from ``data/images`` when not given)."""
    from PIL import Image

    if image is None:
        with Image.open(paths.image_path(record['parent_id'])) as parent:
            parent.load()
            return parent.crop(tuple(record['box']))
    return image.crop(tuple(record['box']))


def main(argv=None):
    p = step_parser('Word n-gram crop banks for reader training, one per held-out fold.')
    p.add_argument('--align-from', default=None, metavar='RELEASE',
                   help="word boundaries from another release's run folder (a release name; outputs/runs/<name>/align/)")
    args = p.parse_args(argv)
    if args.ids is not None:
        raise SystemExit('error: --ids does not apply: a crop bank is built from every eligible training row')
    from preprocessing.cuts import align_source, load_alignment

    recipe, recipe_sha = load_recipe()
    folder = align_source(args.release, args.align_from)
    alignment = load_alignment(args.release, directory=folder)
    alignment_sha = sha256(folder / 'oof.jsonl')
    source = os.path.relpath(folder, paths.ROOT)
    aligned = sorted({r['fold'] for r in alignment.values()})
    if aligned != list(data.FOLDS):   # a partial alignment would silently shrink every bank
        raise SystemExit(f'error: the alignment in {source} covers folds {aligned} only; '
                         'run scripts/train/align.sh for all five folds first')
    targets, membership = dict(data.train_rows()), data.folds()
    out = bank_dir(args.release)
    for fold in args.folds:
        stamp_path = out / f'f{fold}.json'
        expect = dict(recipe_sha256=recipe_sha, alignment_sha256=alignment_sha)
        if not args.force and stamp_path.is_file():
            try:
                stamp = read_json(stamp_path)
                if all(stamp.get(k) == v for k, v in expect.items()) and load_bank(args.release, fold, directory=out):
                    print(f'crops/f{fold}.jsonl already verified ({stamp["rows"]} crops); skipping (use --force to redo)')
                    continue
            except (CropError, OSError, ValueError, KeyError):
                pass
        rows, stats = build_bank(fold, alignment, targets, membership, recipe)
        if stamp_path.exists():
            stamp_path.unlink()
        write_jsonl(out / f'f{fold}.jsonl', rows)
        write_json(stamp_path, dict(held_out_fold=fold, rows=len(rows), jsonl_sha256=sha256(out / f'f{fold}.jsonl'),
                                    alignment_from=source, created=datetime.now().astimezone().isoformat(
                                        timespec='seconds'), stats=stats, **expect))
        print(f'crops/f{fold}.jsonl: {len(rows)} crops from {stats["parents"]} rows '
              f'({stats["donors"]} eligible); per kind {json.dumps({k: v["rows"] for k, v in stats["per_kind"].items()})}',
              flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
