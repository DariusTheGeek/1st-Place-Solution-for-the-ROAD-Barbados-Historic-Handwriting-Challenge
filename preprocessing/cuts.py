"""Word cuts: the model-free cut policy and the cut-file contract.

Cut files
---------
``outputs/runs/<release>/cuts/<part>.jsonl`` (part ``test`` or ``oof``) holds one JSON object per
row, in Test.csv order (test) or Train.csv order (oof)::

    {"ID": ..., "width": W, "height": H, "band_px": [y0, y1], "cuts": [x1, x2, ...], ...}

``cuts`` are the interior word boundaries in full-image pixels, rounded to 0.1, left to right;
``band_px`` is the main text-line band (rows ``y0 <= y < y1``). The remaining fields are raw
model outputs: full-precision ``boundaries``, the predicted ``word_count`` with its posterior and
entropy, ``abstain``, ``confidence``, ``band_confidence``, ``peak_margin`` and ``count_model``.

Every cut file has a stamp ``cuts/<part>.json`` (rows, SHA-256 of the JSONL, the cut-model file
hashes, the recipe hash, row-limit and creation time). Consumers call :func:`load_cuts`, which
refuses a file whose stamp is missing or does not match.

Policy
------
Numpy only: the pixels-only band selector (smoothed row ink profile), exact word-count
posteriors from CTC frame posteriors (blank / space / other classes, two-state recursion),
product-of-experts fusion of count readers, and count-constrained peak picking on the averaged
gap profile of the gap finders.
"""
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from common import paths
from common.io import read_json, sha256, write_json, write_jsonl

PARTS = ('test', 'oof')
MAX_WORDS = 40
SMOOTHING_WINDOW = 9
THRESHOLD_FRACTION = 0.25
MARGIN_FRACTION = 0.10
COUNT_RULES = ('poe_map', 'poe_asym')


class CutsError(ValueError):
    """A cut file is missing, incomplete or does not match its stamp."""


# ----------------------------------------------------------------------------------------------
# band selection (pixels only)
# ----------------------------------------------------------------------------------------------


def ink_profile(gray):
    """Per-row ink mass: row sums of ``clip((255 - gray) - p25(255 - gray), 0)``."""
    inverted = 255.0 - np.asarray(gray, dtype=np.float64)
    background = np.percentile(inverted, 25)
    return np.clip(inverted - background, 0.0, None).sum(axis=1)


def smooth(profile, window=SMOOTHING_WINDOW):
    kernel = np.ones(int(window), dtype=np.float64) / float(window)
    return np.convolve(np.asarray(profile, dtype=np.float64), kernel, mode='same')


def select_band(gray, *, ink=None, smoothing_window=SMOOTHING_WINDOW, threshold_fraction=THRESHOLD_FRACTION,
                margin_fraction=MARGIN_FRACTION):
    """Main-line band ``(y0, y1)``: the run of rows around the strongest smoothed ink row whose
    profile stays at or above ``threshold_fraction`` of the peak, widened by ``margin_fraction``
    of its height on both sides. A blank image gives the full height."""
    height = int(np.asarray(gray).shape[0])
    profile = smooth(ink_profile(gray) if ink is None else ink, smoothing_window)
    peak = int(profile.argmax())
    if profile[peak] <= 0.0:
        return 0, height
    threshold = threshold_fraction * profile[peak]
    y0 = peak
    while y0 > 0 and profile[y0 - 1] >= threshold:
        y0 -= 1
    y1 = peak + 1
    while y1 < height and profile[y1] >= threshold:
        y1 += 1
    margin = int(round(margin_fraction * (y1 - y0)))
    y0 = max(0, y0 - margin)
    y1 = min(height, y1 + margin)
    return y0, max(y1, y0 + 1)


def band_confidence(gray, band, *, ink=None):
    """Fraction of the ink mass inside the band (0..1)."""
    profile = ink_profile(gray) if ink is None else ink
    total = float(profile.sum())
    if total <= 0.0:
        return 0.0
    return float(profile[band[0]:band[1]].sum() / total)


def scale_band(band, source_height, target_height):
    """Band rows after resizing the image from ``source_height`` to ``target_height`` rows."""
    factor = float(target_height) / float(source_height)
    y0 = int(band[0] * factor)
    y1 = max(y0 + 1, int(band[1] * factor))
    y0, y1 = max(0, y0), min(target_height, max(y1, 1))
    if y1 <= y0:
        raise ValueError('band must be non-empty')
    return y0, y1


# ----------------------------------------------------------------------------------------------
# word-count posteriors from CTC frame posteriors
# ----------------------------------------------------------------------------------------------


def frame_class_masses(log_probs, space_id, blank_id=0):
    """``[T, 3]`` masses (blank, space, other) from ``[T, V]`` log-softmax frame posteriors."""
    probs = np.exp(np.asarray(log_probs, dtype=np.float64))
    blank = probs[:, blank_id]
    space = probs[:, space_id]
    other = np.clip(1.0 - blank - space, 0.0, 1.0)
    return np.stack([blank, space, other], axis=1)


def count_posterior(masses, max_words=MAX_WORDS):
    """``P(word count = 0..max_words)`` (renormalised) and the dropped tail mass.

    A word is a maximal run of non-space characters after CTC collapse (``str.split()``), so
    counting word starts with an outside-word / inside-word recursion is exact: blank keeps the
    state, space leaves a word, any other character starts a word from the outside state.
    """
    masses = np.asarray(masses, dtype=np.float64)
    outside = np.zeros(max_words + 1, dtype=np.float64)
    inside = np.zeros(max_words + 1, dtype=np.float64)
    outside[0] = 1.0
    for blank, space, other in masses:
        next_outside = outside * (blank + space) + inside * space
        next_inside = inside * (blank + other)
        next_inside[1:] += outside[:-1] * other
        outside, inside = next_outside, next_inside
    posterior = outside + inside
    total = float(posterior.sum())
    tail = max(0.0, 1.0 - total)
    if total <= 0.0:
        raise ValueError('count posterior collapsed to zero mass')
    return posterior / total, tail


def product_of_experts(posteriors, temperatures=None):
    stack = np.stack([np.asarray(p, dtype=np.float64) for p in posteriors], axis=0)
    weights = np.ones(stack.shape[0]) if temperatures is None else np.asarray(temperatures, dtype=np.float64)
    if weights.shape != (stack.shape[0],) or np.any(weights < 0):
        raise ValueError('one non-negative temperature per member is required')
    log_product = (np.log(np.clip(stack, 1e-12, 1.0)) * weights[:, None]).sum(axis=0)
    log_product -= log_product.max()
    product = np.exp(log_product)
    return product / product.sum()


def asymmetric_count(posterior, *, over_cost=1.0, under_cost=1.0):
    """``argmin_k sum_j p(j) * cost(k, j)``; ``over_cost > under_cost`` favours fewer words."""
    posterior = np.asarray(posterior, dtype=np.float64)
    counts = np.arange(posterior.size)
    difference = counts[None, :] - counts[:, None]
    cost = np.where(difference < 0, over_cost * (-difference), under_cost * difference)
    return int((posterior @ cost.T).argmin())


def posterior_entropy(posterior):
    probabilities = np.clip(np.asarray(posterior, dtype=np.float64), 1e-12, 1.0)
    return float(-(probabilities * np.log(probabilities)).sum())


def estimate_count(log_probs_list, space_ids, greedy_texts, *, rule='poe_map', over_cost=1.5, max_words=MAX_WORDS):
    """Fused word-count decision over one or more count readers.

    Returns ``(count, fused_posterior, entropy, per_reader_greedy_counts)``.
    """
    if rule not in COUNT_RULES:
        raise ValueError(f'unknown count rule {rule!r}')
    member_counts = tuple(len(text.split()) for text in greedy_texts)
    posteriors = [count_posterior(frame_class_masses(lp, space_id), max_words)[0]
                  for lp, space_id in zip(log_probs_list, space_ids)]
    fused = product_of_experts(posteriors)
    count = int(fused.argmax()) if rule == 'poe_map' else asymmetric_count(fused, over_cost=over_cost)
    return count, fused, posterior_entropy(fused), member_counts


# ----------------------------------------------------------------------------------------------
# gap profile -> boundaries
# ----------------------------------------------------------------------------------------------


def fuse_profiles(profiles, weights=None):
    """Weighted mean of gap profiles (float32), truncated to their common length."""
    if not profiles:
        raise ValueError('no profiles to fuse')
    length = min(int(p.shape[0]) for p in profiles)
    stack = np.stack([np.asarray(p[:length], dtype=np.float32) for p in profiles], axis=0)
    if weights is None:
        return stack.mean(axis=0)
    weight = np.asarray(weights, dtype=np.float32)
    if weight.shape != (stack.shape[0],) or weight.sum() <= 0:
        raise ValueError('one non-negative weight per profile is required')
    return (stack * weight[:, None]).sum(axis=0) / weight.sum()


def local_maxima(profile):
    if len(profile) < 3:
        return ()
    return tuple(i for i in range(1, len(profile) - 1)
                 if profile[i] >= profile[i - 1] and profile[i] >= profile[i + 1]
                 and (profile[i] > profile[i - 1] or profile[i] > profile[i + 1]))


def suppress(profile, candidates, minimum_gap):
    """Greedy non-maximum suppression: strongest first, ties keep the lower index."""
    ordered = sorted(candidates, key=lambda i: -float(profile[i]))
    kept = []
    for i in ordered:
        if all(abs(i - j) >= minimum_gap for j in kept):
            kept.append(i)
    return tuple(sorted(kept))


def count_constrained_peaks(profile, boundary_count, *, minimum_gap):
    """The ``boundary_count`` strongest suppressed local maxima (fewer when the profile has fewer)."""
    if boundary_count < 0 or minimum_gap < 1:
        raise ValueError('boundary_count must be non-negative and minimum_gap positive')
    if boundary_count == 0:
        return ()
    chosen = suppress(profile, local_maxima(profile), minimum_gap)
    if len(chosen) <= boundary_count:
        return chosen
    best = sorted(chosen, key=lambda i: -float(profile[i]))[:boundary_count]
    return tuple(sorted(best))


def place_boundaries(profile, count, *, source_width, min_distance):
    """Interior boundaries in source pixels for ``count`` words (``count - 1`` peaks)."""
    profile = np.asarray(profile, dtype=np.float64)
    requested = max(0, int(count) - 1)
    indices = count_constrained_peaks(profile.tolist(), requested, minimum_gap=min_distance)
    columns = int(profile.shape[0])
    return [float(i) * float(source_width) / float(columns) for i in indices]


def row_record(row_id, width, height, band, band_conf, profile, boundaries, count, posterior, entropy,
               member_counts, count_model, *, abstain_entropy, decimals=1):
    """One cut-file row (the contract fields first, then raw outputs)."""
    profile = np.asarray(profile)
    peak_margin = float(np.sort(profile)[-1] - np.median(profile)) if profile.size else 0.0
    agreement = len(set(member_counts)) == 1
    confidence = (0.5 * (1.0 - min(1.0, (entropy or 0.0) / np.log(MAX_WORDS + 1)))
                  + 0.3 * (1.0 if agreement else 0.0) + 0.2 * min(1.0, peak_margin))
    abstain = bool(entropy > abstain_entropy) or len(boundaries) < max(0, count - 1)
    return {
        'ID': row_id,
        'width': int(width),
        'height': int(height),
        'band_px': [int(band[0]), int(band[1])],
        'cuts': [round(b, decimals) for b in boundaries],
        'boundaries': [float(b) for b in boundaries],
        'word_count': int(count),
        'word_count_posterior': np.asarray(posterior, dtype=np.float64).astype(np.float32).tolist(),
        'word_count_entropy': float(entropy),
        'abstain': abstain,
        'confidence': float(confidence),
        'band_confidence': float(band_conf),
        'peak_margin': peak_margin,
        'count_model': count_model,
    }


# ----------------------------------------------------------------------------------------------
# cut-file contract
# ----------------------------------------------------------------------------------------------


def cuts_dir(release):
    return paths.run_dir(release) / 'cuts'


def align_dir(release):
    """Word boundaries of labelled rows from the forced aligner (``models/segmenter/align.py``)."""
    return paths.run_dir(release) / 'align'


def align_source(release, align_from=None):
    """Folder of the alignment a training command reads: this run's own (``align_from`` empty) or the run
    folder of another release (a name). Folder paths are not accepted: alignments come from
    scripts/train/align.sh only."""
    if not align_from:
        return align_dir(release)
    if '/' in align_from or align_from in ('.', '..'):
        raise CutsError(f'--align-from takes a release name, not a path: {align_from!r}')
    return paths.RUNS / align_from / 'align'


def align_recipe_sha256():
    """Hash of the aligner settings (``align`` in configs/recipes/segmenter.yaml), as the aligner stamps it."""
    section = yaml.safe_load((paths.CONFIGS / 'recipes' / 'segmenter.yaml').read_text(encoding='utf-8'))['align']
    return hashlib.sha256(json.dumps(section, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def ids_digest(ids):
    return hashlib.sha256(''.join(f'{i}\n' for i in ids).encode('utf-8')).hexdigest()


def write_cuts(directory, part, records, stamp_fields):
    """Write ``<part>.jsonl`` then its stamp ``<part>.json`` (the stamp is removed first)."""
    if part not in PARTS:
        raise ValueError(part)
    ids = [r['ID'] for r in records]
    if len(ids) != len(set(ids)):
        raise CutsError('duplicate IDs in cut records')
    directory = Path(directory)
    stamp_path = directory / f'{part}.json'
    if stamp_path.exists():
        stamp_path.unlink()
    path = directory / f'{part}.jsonl'
    write_jsonl(path, records)
    stamp = dict(part=part, rows=len(records), ids_sha256=ids_digest(ids), jsonl_sha256=sha256(path),
                 created=datetime.now().astimezone().isoformat(timespec='seconds'), complete=True, **stamp_fields)
    write_json(stamp_path, stamp)
    return stamp


def read_verified(directory, part, step='scripts/02_cuts.sh'):
    """``(stamp, records)`` after checking the stamp against the JSONL bytes and its rows."""
    directory = Path(directory)
    path, stamp_path = directory / f'{part}.jsonl', directory / f'{part}.json'
    if not stamp_path.is_file():
        raise CutsError(f'{stamp_path} is missing: the file is unverified (run {step})')
    if not path.is_file():
        raise CutsError(f'{path} is missing')
    stamp = read_json(stamp_path)
    if stamp.get('part') != part or not stamp.get('complete'):
        raise CutsError(f'{stamp_path} is not a complete stamp for part {part!r}')
    if sha256(path) != stamp.get('jsonl_sha256'):
        raise CutsError(f'{path} does not match its stamp (SHA-256)')
    with open(path, encoding='utf-8') as f:
        records = [json.loads(line) for line in f if line.strip()]
    ids = [r['ID'] for r in records]
    if len(records) != stamp.get('rows') or ids_digest(ids) != stamp.get('ids_sha256') or len(set(ids)) != len(ids):
        raise CutsError(f'{path} rows do not match its stamp')
    return stamp, records


def release_cut_models(release):
    """``{name: {weights_sha256, config_sha256}}`` of the cut models staged for a release."""
    root = paths.release_dir(release) / 'segmenter'
    out = {}
    for config in sorted(root.glob('*/config.json')):
        out[config.parent.name] = dict(weights_sha256=read_json(config)['weights']['sha256'],
                                       config_sha256=sha256(config))
    return out


def load_cuts(release, part, ids=None, *, allow_smoke=False, check_models=True, directory=None,
              step='scripts/02_cuts.sh'):
    """Verified cut rows ``{ID: record}`` for ``ids`` (or every row in the file).

    Refuses: a missing or mismatching stamp; a smoke (``--limit``) file unless ``allow_smoke``;
    requested IDs that the file does not cover; and, with ``check_models``, cuts made by other
    model files than the release's staged cut models.
    """
    directory = cuts_dir(release) if directory is None else Path(directory)
    stamp, records = read_verified(directory, part, step)
    if stamp.get('limit') is not None and not allow_smoke:
        raise CutsError(f'{directory / part}.jsonl is a --limit {stamp["limit"]} smoke file; '
                        f'rerun {step} without --limit')
    if check_models:
        staged = release_cut_models(release)
        if not staged:
            raise CutsError(f'no cut models staged for release {release!r}')
        if stamp.get('models') != staged:
            raise CutsError(f'{directory / part}.jsonl was made with other cut-model files than release {release!r}')
    by_id = {r['ID']: r for r in records}
    if ids is None:
        return by_id
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise CutsError(f'{len(missing)} requested rows are not in {directory / part}.jsonl (first: {missing[0]})')
    return {i: by_id[i] for i in ids}


def load_alignment(release, ids=None, *, allow_smoke=False, directory=None):
    """Verified aligner rows ``{ID: record}`` (training rows only; same row format as cut files).

    Each record carries ``fold``, ``abstain``, ``cut_accepted``, ``cut_evidence`` and ``usable``
    (aligned and every boundary accepted); derived training data should use usable rows only.
    """
    directory = align_dir(release) if directory is None else Path(directory)
    stamp, _ = read_verified(directory, 'oof', 'scripts/train/align.sh')
    if stamp.get('kind') != 'alignment':
        raise CutsError(f'{directory / "oof.json"} is not an alignment stamp')
    if stamp.get('recipe_sha256') != align_recipe_sha256() or not stamp.get('models'):
        raise CutsError(f'{directory / "oof.json"} was not written by scripts/train/align.sh with the current '
                        'alignment settings and fold readers')
    folds, models, readers = stamp.get('folds') or [], stamp['models'], stamp.get('readers')
    if sorted(models) != sorted(f'f{k}' for k in folds) or \
            len({m.get('weights_sha256') for m in models.values()}) != len(models):
        raise CutsError(f'{directory / "oof.json"}: the alignment must name one distinct reader for each fold it aligned')
    if readers is not None and any((readers.get(f'f{k}') or {}).get('held_out_fold') != k for k in folds):
        raise CutsError(f'{directory / "oof.json"}: a fold was aligned by a reader that is not held out on that fold')
    rows = load_cuts(release, 'oof', ids, allow_smoke=allow_smoke, check_models=False, directory=directory,
                     step='scripts/train/align.sh')
    from common import data
    membership = data.folds()
    wrong = [i for i, r in rows.items() if r.get('fold') != membership.get(i) or r.get('fold') not in folds]
    if wrong:
        raise CutsError(f'{directory / "oof.jsonl"}: {len(wrong)} rows carry another fold than their own '
                        f'(first: {wrong[0]})')
    return rows


def covers(directory, part, ids, *, limit, models, recipe_sha256):
    """True when an existing cut file verifies and already serves this request."""
    try:
        stamp, records = read_verified(directory, part)
    except (CutsError, OSError, ValueError, KeyError):
        return False
    if stamp.get('models') != models or stamp.get('recipe_sha256') != recipe_sha256:
        return False
    if limit is None and stamp.get('limit') is not None:
        return False
    present = {r['ID'] for r in records}
    return all(i in present for i in ids)
