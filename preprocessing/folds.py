"""Rebuild the representative five-fold split from official training images and transcripts.

    .venvs/seg/bin/python -m preprocessing.folds --output /tmp/road-folds --verify-frozen

An explicit preparation command; training never invokes it. Writes only to a new directory.
No frozen groups, strata or membership are read during generation. --verify-frozen compares
the resulting membership.csv and groups.csv byte for byte after all decisions are made.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.metadata import version
import math
from pathlib import Path
import unicodedata

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold
import yaml

from common import data, paths
from common.io import csv_text, sha256, write_json, atomic_write_text

RECIPE = paths.CONFIGS / 'recipes/folds.yaml'


def normalize_target(text, recipe):
    spec = recipe['text_normalization']
    text = unicodedata.normalize(spec['unicode_form'], text)
    if spec['collapse_whitespace']:
        text = ' '.join(text.split())
    return text.casefold() if spec['casefold'] else text


def text_features(row_id, target, recipe):
    punctuation = sum(unicodedata.category(c).startswith('P') for c in target)
    digits = sum(c.isdigit() for c in target)
    return dict(ID=row_id, normalized_target=normalize_target(target, recipe),
                target_char_count=len(target), target_word_count=len(target.split()),
                target_digit_count=digits, target_punctuation_count=punctuation,
                target_has_digit=bool(digits), target_has_punctuation=bool(punctuation),
                target_starts_upper=bool(target[:1].isupper()))


def rough_skew(xs, ys):
    if xs.size < 20:
        return 0.0
    stride = max(1, xs.size // 50_000)
    points = np.column_stack((xs[::stride], ys[::stride])).astype(np.float64)
    points -= points.mean(axis=0, keepdims=True)
    values, vectors = np.linalg.eigh(np.cov(points, rowvar=False, ddof=0))
    principal = vectors[:, int(np.argmax(values))]
    angle = math.degrees(math.atan2(float(principal[1]), float(principal[0])))
    return ((angle + 90.0) % 180.0) - 90.0


def image_features(path, spec, expected_sha):
    digest = sha256(path)
    if digest != expected_sha:
        raise ValueError(f'image differs from official checksum: {path}')
    with Image.open(path) as source:
        source.load()
        width, height = source.size
        rgb = ImageOps.exif_transpose(source).convert('RGB')
        phash = int(str(imagehash.phash(rgb, hash_size=spec['perceptual_hash_size'])), 16)
        dhash = int(str(imagehash.dhash(rgb, hash_size=spec['perceptual_hash_size'])), 16)
        analysis = rgb.copy()
        analysis.thumbnail((spec['max_long_side'], spec['max_long_side']), Image.Resampling.LANCZOS)
        gray = cv2.cvtColor(np.asarray(analysis, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = binary > 0
    ys, xs = np.nonzero(ink)
    thickness = max(1, int(round(min(gray.shape) * 0.05)))
    border = np.concatenate((gray[:thickness, :].ravel(), gray[-thickness:, :].ravel(),
                             gray[:, :thickness].ravel(), gray[:, -thickness:].ravel()))
    return dict(image_sha256=digest, phash=phash, dhash=dhash, width_px=width, height_px=height,
                aspect_ratio=float(width / height), gray_std=float(gray.std()),
                ink_fraction=float(ink.mean()), edge_density=float((cv2.Canny(gray, 80, 160) > 0).mean()),
                laplacian_variance=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                skew_angle_degrees=rough_skew(xs, ys), border_gray_std=float(border.std()))


def profile_training(recipe, workers):
    rows = sorted(data.train_rows())
    manifest = paths.ROOT / paths.data_config()['images']['manifest']
    expected = {name: digest for digest, name in
                (line.split('  ', 1) for line in manifest.read_text().splitlines())}
    cv2.setNumThreads(1)

    def profile(row):
        row_id, target = row
        result = text_features(row_id, target, recipe)
        result.update(image_features(paths.image_path(row_id), recipe['image_analysis'], expected[f'{row_id}.jpg']))
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        frame = pd.DataFrame(list(pool.map(profile, rows)))
    if frame['ID'].duplicated().any() or frame.isna().any().any():
        raise ValueError('duplicate IDs or missing training features')
    return frame


def primary_groups(frame, threshold):
    """Connected components of normalized-text equality, exact images and perceptual matches."""
    if frame['ID'].tolist() != sorted(frame['ID'].tolist()):
        raise ValueError('grouping requires ID-sorted rows')
    parent = list(range(len(frame)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a

    for column in ('normalized_target', 'image_sha256'):
        for positions in frame.groupby(column, sort=True).indices.values():
            for i in positions[1:]:
                union(int(positions[0]), int(i))
    phash = frame['phash'].to_numpy(dtype=np.uint64)
    dhash = frame['dhash'].to_numpy(dtype=np.uint64)
    for left in range(len(frame) - 1):
        pdist = np.bitwise_count(phash[left] ^ phash[left + 1:])
        ddist = np.bitwise_count(dhash[left] ^ dhash[left + 1:])
        for offset in np.flatnonzero((pdist <= threshold) & (ddist <= threshold)):
            union(left, left + 1 + int(offset))
    components = defaultdict(list)
    for i in range(len(frame)):
        components[find(i)].append(i)
    groups = [''] * len(frame)
    for members in components.values():
        ids = sorted(str(frame.at[i, 'ID']) for i in members)
        key = 'prim_' + hashlib.sha256('\0'.join(ids).encode()).hexdigest()[:20]
        for i in members:
            groups[i] = key
    return pd.Series(groups, index=frame.index, dtype='string')


def build_strata(frame, spec):
    bins = pd.qcut(frame['target_char_count'], q=spec['target_character_quantile_bins'],
                   labels=False, duplicates='drop').astype(int)
    digit = frame['target_has_digit'].astype(bool).astype(int)
    punctuation = frame['target_has_punctuation'].astype(bool).astype(int)
    labels = 'c' + bins.astype(str) + '_d' + digit.astype(str) + '_p' + punctuation.astype(str)
    rare = labels.map(labels.value_counts()) < spec['minimum_rows_per_composite_stratum']
    labels.loc[rare] = 'c' + bins.loc[rare].astype(str) + '_d' + digit.loc[rare].astype(str)
    rare = labels.map(labels.value_counts()) < spec['minimum_rows_per_composite_stratum']
    labels.loc[rare] = 'c' + bins.loc[rare].astype(str)
    return labels.astype('string')


def balance_metrics(frame, assignment, strata, recipe):
    spec = recipe['balance']
    weights = spec['weights']
    expected = len(frame) / recipe['n_splits']
    full_strata = strata.value_counts(normalize=True)
    records = []
    for fold in range(recipe['n_splits']):
        mask = assignment == fold
        smds, prevalence = [], []
        for column in spec['numeric_features']:
            full = pd.to_numeric(frame[column], errors='raise').astype(float)
            std = float(full.std(ddof=0))
            smds.append(abs((float(full.loc[mask].mean()) - float(full.mean())) / std) if std > 0 else 0.0)
        for column in spec['categorical_features']:
            full = frame[column].astype(bool).astype(float)
            prevalence.append(abs(float(full.loc[mask].mean() - full.mean())))
        fold_strata = strata.loc[mask].value_counts(normalize=True).reindex(full_strata.index, fill_value=0.0)
        metrics = dict(maximum_absolute_smd=max(smds, default=0.0),
                       mean_absolute_smd=float(np.mean(smds)) if smds else 0.0,
                       row_count_relative_deviation=abs(int(mask.sum()) / expected - 1.0),
                       maximum_prevalence_difference=max(prevalence, default=0.0),
                       stratum_total_variation=float(0.5 * (fold_strata - full_strata).abs().sum()))
        score = sum(weights[k] * metrics[k] for k in weights)
        records.append(dict(fold=fold, rows=int(mask.sum()), fold_balance_score=score, **metrics))
    scores = [r['fold_balance_score'] for r in records]
    return dict(objective=float(max(scores) + spec['mean_fold_weight'] * np.mean(scores)), folds=records)


def choose_assignment(frame, groups, strata, recipe):
    candidates = []
    for seed in recipe['candidate_seeds']:
        splitter = StratifiedGroupKFold(n_splits=recipe['n_splits'], shuffle=True, random_state=int(seed))
        assignment = np.full(len(frame), -1, dtype=np.int8)
        for fold, (_, valid) in enumerate(splitter.split(np.zeros((len(frame), 1), dtype=np.uint8),
                                                        strata, groups=groups)):
            assignment[valid] = fold
        if (assignment < 0).any():
            raise ValueError(f'seed {seed} left rows unassigned')
        metrics = balance_metrics(frame, assignment, strata, recipe)
        candidates.append((int(seed), assignment, metrics))
    seed, assignment, metrics = min(candidates, key=lambda c: (c[2]['objective'], c[0]))
    first = min(metrics['folds'], key=lambda r: (r['fold_balance_score'], r['fold']))['fold']
    remaining = [f for f in range(recipe['n_splits']) if f != first]
    remap = {first: 0, **{f: i + 1 for i, f in enumerate(remaining)}}
    assignment = np.array([remap[int(f)] for f in assignment], dtype=np.int8)
    return assignment, dict(selected_seed=seed, fold_remapping=remap,
                            candidates=[dict(seed=s, objective=m['objective']) for s, _, m in candidates],
                            balance=balance_metrics(frame, assignment, strata, recipe))


def generate(recipe, workers):
    print('Profiling official training images and transcripts...', flush=True)
    frame = profile_training(recipe, workers)
    groups = primary_groups(frame, recipe['image_analysis']['perceptual_hamming_threshold'])
    strata = build_strata(frame, recipe['stratification'])
    print(f'Choosing among {len(recipe["candidate_seeds"])} seeds for {groups.nunique()} groups...', flush=True)
    assignment, summary = choose_assignment(frame, groups, strata, recipe)
    table = dict(zip(frame['ID'], map(int, assignment)))
    grouped = pd.DataFrame(dict(group=groups, fold=assignment)).groupby('group')['fold'].nunique()
    if (grouped != 1).any() or set(table.values()) != set(range(recipe['n_splits'])):
        raise ValueError('group crossing or empty fold')
    membership = csv_text(('ID', 'fold'), [(i, table[i]) for i, _ in data.train_rows()])
    group_csv = csv_text(('ID', 'group', 'fold', 'stratum'),
                        [(row_id, str(groups[i]), int(assignment[i]), str(strata[i]))
                         for i, row_id in enumerate(frame['ID'])])
    summary.update(rows=len(frame), groups=int(groups.nunique()),
                   training_images_sha256=hashlib.sha256(''.join(
                       f'{i} {h}\n' for i, h in zip(frame['ID'], frame['image_sha256'])).encode()).hexdigest())
    return membership, group_csv, summary


def verify_frozen(membership, groups):
    for name, text in [('membership.csv', membership), ('groups.csv', groups)]:
        if text.encode() != (paths.ARTIFACTS / 'folds' / name).read_bytes():
            raise ValueError(f'generated {name} differs from the frozen file; existing folds were not changed')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path, help='new directory for generated files')
    parser.add_argument('--recipe', type=Path, default=RECIPE)
    parser.add_argument('--workers', type=int, help='CPU image workers; defaults to the recipe')
    parser.add_argument('--verify-frozen', action='store_true', help='require byte-identical groups and membership')
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('output directory already exists; choose a new directory')
    recipe = yaml.safe_load(args.recipe.read_text())
    workers = args.workers if args.workers is not None else recipe['workers']
    if workers < 1 or recipe['n_splits'] < 2 or not recipe['candidate_seeds']:
        parser.error('positive workers, at least two folds and candidate seeds are required')
    if len(set(recipe['candidate_seeds'])) != len(recipe['candidate_seeds']):
        parser.error('candidate seeds must be unique')
    membership, groups, summary = generate(recipe, workers)
    if args.verify_frozen:
        verify_frozen(membership, groups)
    summary.update(verified_frozen=args.verify_frozen, recipe_sha256=sha256(args.recipe),
                   code_sha256=sha256(Path(__file__)), train_csv_sha256=sha256(paths.csv_path('train')),
                   environment_lock_sha256=sha256(paths.ROOT / 'install/locks/seg.lock'),
                   packages={name: version(name) for name in
                             ('numpy', 'pandas', 'scikit-learn', 'scipy', 'ImageHash', 'pillow', 'opencv-python-headless')},
                   membership_sha256=hashlib.sha256(membership.encode()).hexdigest(),
                   groups_sha256=hashlib.sha256(groups.encode()).hexdigest())
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_write_text(args.output / 'membership.csv', membership)
    atomic_write_text(args.output / 'groups.csv', groups)
    write_json(args.output / 'generation.json', summary)
    print(f'{summary["rows"]} rows, {summary["groups"]} groups, seed {summary["selected_seed"]}; '
          f'frozen match: {args.verify_frozen}; output: {args.output}')


if __name__ == '__main__':
    main()
