"""Nine-view window geometry: six full-height windows per row, placed on the word cuts.

A nine-view input is one overview of the whole line, six overlapping windows and two filtered
copies of the whole line. This module fixes only the windows' horizontal extents; every reader
family renders its own pixels from them (Qwen3-VL: ``models/qwen3vl/render.py``).

Interface for other families (numpy only, no image library):

    edges, dropped = edges_from_cuts(width, cuts)    # [0, round(c1), ..., width]
    windows = balanced_windows(width, edges)         # six [left, right] pairs, left to right
    windows = snapped_windows(width, edges)          # alternative: fixed grid snapped outward

Window rule (``balanced6``)
---------------------------
* Edges are ``0``, every cut rounded with Python's ``round`` (halves to even) and the image
  width; they must increase strictly. Cut values that would break that (rounding onto the
  previous edge or onto an image edge) are dropped and counted; the cut models never produce
  them in practice.
* Candidate windows are all intervals between two edges, so every window starts and ends on a
  word boundary or an image edge and keeps the full image height.
* The target width is ``W / (1 + 5 * 0.65)`` and the target centre of window ``k`` is
  ``k * 0.65 * target + target / 2``: six windows of equal size, each overlapping its
  neighbour by 35 %. Window ``k`` costs ``((w - target) / target)^2 + 0.25 * (centre offset)^2 /
  target^2``; each adjacent pair adds ``4 * (overlap - 0.35)^2`` (overlap as a share of the
  smaller window) and ``10`` if both windows are the same interval.
* The first window starts at 0 and the last ends at ``W``. Consecutive windows must touch or
  overlap and move left to right. For each window only the 100 cheapest intervals (plus the
  whole line) are considered; a dynamic programme picks the cheapest full chain.
* With no cuts every window is the whole line.

``snapped_windows`` is the simpler rule: six fixed windows of the same size and spacing, each
widened outward to the enclosing edges.

Step 03 (``scripts/03_views.sh``) reads ``cuts/<part>.jsonl`` (verified against its stamp) and
writes ``views/<part>.jsonl``, one line per row in the cut file's order::

    {"ID": ..., "width": W, "height": H, "edges": [0, ..., W], "windows": [[l, r] x 6],
     "dropped_cuts": 0}

plus a stamp ``views/<part>.json`` (rows, SHA-256 of the JSONL and of the cut file, method,
code hash, row limit). A views file whose stamp verifies is not rebuilt unless ``--force``.
Step 02's cut file must verify against its stamp and come from the release's staged cut models; readers
accept a views file only when it was built from the run's current cut file.
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from common import paths
from common.cli import parts, step_parser
from common.io import read_json, sha256, write_json, write_jsonl
from preprocessing.cuts import ids_digest

METHOD = 'balanced6'
COUNT = 6
OVERLAP = 0.35
STEP_NAME = '03_views'


class ViewsError(ValueError):
    """A views file is missing, incomplete or does not match its stamp."""


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------


def edges_from_cuts(width, cuts):
    """``([0, round(c1), ..., width], dropped)``: strictly increasing word-boundary edges."""
    if not isinstance(width, int) or width <= 0:
        raise ValueError(f'invalid image width: {width!r}')
    edges, dropped = [0], 0
    for value in cuts:
        x = round(value)
        if edges[-1] < x < width:
            edges.append(x)
        else:
            dropped += 1
    edges.append(width)
    return edges, dropped


def geometric_windows(width, count=COUNT):
    """Six equal windows, 35 % overlap, spanning [0, width] (pixel coordinates, rounded)."""
    size = width / (1 + (count - 1) * .65)
    step = size * .65
    return [(0 if i == 0 else round(i * step), width if i == count - 1 else round(i * step + size))
            for i in range(count)]


def snapped_windows(width, edges, count=COUNT):
    """The geometric windows, each widened outward to the enclosing edges."""
    windows = [(max(e for e in edges if e <= left), min(e for e in edges if e >= right))
               for left, right in geometric_windows(width, count)]
    check_coverage(windows, width)
    return [list(w) for w in windows]


def check_coverage(windows, width):
    if not windows or windows[0][0] != 0 or windows[-1][1] != width:
        raise ValueError('windows do not span the whole line')
    if not all(0 <= left < right <= width for left, right in windows):
        raise ValueError('window outside the image or empty')
    if not all(a[1] >= b[0] for a, b in zip(windows, windows[1:])):
        raise ValueError('gap between consecutive windows')


def balanced_windows(width, edges, count=COUNT):
    """Six windows on word boundaries (``balanced6``); see the module notes for the rule.

    The arithmetic below is kept exactly as written (operation order included): ties between
    equal-cost chains are broken by floating-point values and by list order.
    """
    edges = [int(e) for e in edges]
    if count not in (6, 8) or edges[0] != 0 or edges[-1] != width:
        raise ValueError('invalid balanced geometry')
    if not all(a < b for a, b in zip(edges, edges[1:])):
        raise ValueError('edges must increase strictly')
    target = width / (1 + (count - 1) * .65)
    step = target * .65
    candidates = [(left, right) for i, left in enumerate(edges[:-1]) for right in edges[i + 1:]]
    states = {}
    for k in range(count):
        def unary(box):
            left, right = box
            return ((right - left - target) / target) ** 2 + .25 * ((left + right) / 2 - (k * step + target / 2)) ** 2 / target ** 2
        choices = [b for b in candidates if (k != 0 or b[0] == 0) and (k != count - 1 or b[1] == width)]
        choices = sorted(choices, key=lambda b: (unary(b), b))[:100]
        if (0, width) not in choices:
            choices.append((0, width))
        nxt = {}
        if k == 0:
            nxt = {b: (unary(b), (b,)) for b in choices}
        else:
            ordered = sorted(states, key=lambda a: states[a][1])
            a = np.array(ordered)
            base = np.array([states[x][0] for x in ordered])
            for b in choices:
                valid = (a[:, 0] <= b[0]) & (b[0] <= a[:, 1]) & (a[:, 1] <= b[1])
                overlap = (a[:, 1] - b[0]) / np.minimum(a[:, 1] - a[:, 0], b[1] - b[0])
                costs = base + unary(b) + 4 * (overlap - .35) ** 2 + 10 * np.all(a == b, axis=1)
                costs = np.where(valid, costs, np.inf)
                j = int(np.argmin(costs))
                if np.isfinite(costs[j]):
                    nxt[b] = (float(costs[j]), states[ordered[j]][1] + (b,))
        if not nxt:
            raise ValueError('no balanced window chain')
        states = nxt
    result = min(states.values())[1]
    check_coverage(result, width)
    if len(result) != count:
        raise ValueError('incorrect window count')
    return [[int(left), int(right)] for left, right in result]


def row_views(record):
    """One views line from one cut record."""
    width, height = int(record['width']), int(record['height'])
    if height <= 0:
        raise ValueError(f"{record['ID']}: invalid image height")
    edges, dropped = edges_from_cuts(width, record['cuts'])
    return dict(ID=record['ID'], width=width, height=height, edges=edges,
                windows=balanced_windows(width, edges), dropped_cuts=dropped)


# ----------------------------------------------------------------------------------------------
# files
# ----------------------------------------------------------------------------------------------


def views_dir(release):
    return paths.run_dir(release) / 'views'


def code_sha256():
    return sha256(Path(__file__))


def read_verified(directory, part):
    """``(stamp, records)`` after checking the stamp against the JSONL bytes and its rows."""
    directory = Path(directory)
    path, stamp_path = directory / f'{part}.jsonl', directory / f'{part}.json'
    if not stamp_path.is_file():
        raise ViewsError(f'{stamp_path} is missing: the views file is unverified (run scripts/03_views.sh)')
    if not path.is_file():
        raise ViewsError(f'{path} is missing')
    stamp = read_json(stamp_path)
    if stamp.get('part') != part or not stamp.get('complete') or stamp.get('method') != METHOD:
        raise ViewsError(f'{stamp_path} is not a complete {METHOD} stamp for part {part!r}')
    if sha256(path) != stamp.get('jsonl_sha256'):
        raise ViewsError(f'{path} does not match its stamp (SHA-256)')
    records = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    ids = [r['ID'] for r in records]
    if len(records) != stamp.get('rows') or ids_digest(ids) != stamp.get('ids_sha256') or len(set(ids)) != len(ids):
        raise ViewsError(f'{path} rows do not match its stamp')
    return stamp, records


def load_views(release, part, ids=None, *, allow_smoke=False):
    """Verified views rows ``{ID: record}``, built from the run's current step-02 cut file."""
    stamp, records = read_verified(views_dir(release), part)
    if stamp.get('limit') is not None and not allow_smoke:
        raise ViewsError(f'views/{part}.jsonl is a --limit {stamp["limit"]} smoke file; rerun without --limit')
    source, cut_records = read_cut_records(release, part)
    if stamp.get('cuts') != source:
        raise ViewsError(f'views/{part}.jsonl was not built from the current cuts/{part}.jsonl; '
                         'run scripts/03_views.sh')
    by_id = {r['ID']: r for r in records}
    if ids is not None:
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise ViewsError(f'{len(missing)} requested rows have no views (first: {missing[0]})')
        by_id = {i: by_id[i] for i in ids}
    cut_by_id = {r['ID']: r for r in cut_records}
    differ = [i for i, r in by_id.items() if i not in cut_by_id or row_views(cut_by_id[i]) != r]
    if differ:   # the windows are always recomputed from the cut file: an edited views file is refused
        raise ViewsError(f'views/{part}.jsonl differs from the windows of cuts/{part}.jsonl on {len(differ)} rows '
                         f'(first: {differ[0]}); run scripts/03_views.sh --force')
    return stamp, by_id


def read_cut_records(release, part):
    """``(source description, cut records)`` from step 02's verified cut file of this run.

    The file must match its stamp and must have been written by the release's staged cut models."""
    from preprocessing import cuts as cut_files
    stamp, records = cut_files.read_verified(cut_files.cuts_dir(release), part)
    staged = cut_files.release_cut_models(release)
    if not staged or stamp.get('models') != staged:
        raise ViewsError(f'cuts/{part}.jsonl was not made by the cut models staged for release {release!r}; '
                         'run scripts/02_cuts.sh')
    return dict(jsonl_sha256=stamp['jsonl_sha256'], limit=stamp.get('limit'),
                stamp_sha256=sha256(cut_files.cuts_dir(release) / f'{part}.json')), records


def is_current(directory, part, source, limit):
    """True when the existing views file verifies and was built from the same cuts and code."""
    try:
        stamp, _ = read_verified(directory, part)
    except (ViewsError, OSError, ValueError, KeyError):
        return False
    return (stamp.get('cuts') == source and stamp.get('code_sha256') == code_sha256()
            and stamp.get('limit') == limit)


def build(release, part, *, limit=None, force=False, log=None):
    """Write ``views/<part>.jsonl`` and its stamp; returns ``(stamp, built)``."""
    source, cut_records = read_cut_records(release, part)
    effective_limit = limit if limit is not None else source.get('limit')
    directory = views_dir(release)
    if not force and is_current(directory, part, source, effective_limit):
        stamp, _ = read_verified(directory, part)
        return stamp, False
    if limit is not None:
        cut_records = first_rows(cut_records, part, limit)
    if log is not None:
        log.begin(f'views_{part}', len(cut_records))
    out = []
    for record in cut_records:
        out.append(row_views(record))
        if log is not None:
            log.advance()
    ids = [r['ID'] for r in out]
    if len(set(ids)) != len(ids):
        raise ViewsError(f'duplicate IDs in the {part} cut file')
    directory.mkdir(parents=True, exist_ok=True)
    path, stamp_path = directory / f'{part}.jsonl', directory / f'{part}.json'
    if stamp_path.exists():
        stamp_path.unlink()
    write_jsonl(path, out)
    stamp = dict(part=part, rows=len(out), ids_sha256=ids_digest(ids), jsonl_sha256=sha256(path), method=METHOD,
                 window_count=COUNT, overlap=OVERLAP, cuts=source, limit=effective_limit, code_sha256=code_sha256(),
                 dropped_cuts=sum(r['dropped_cuts'] for r in out),
                 created=datetime.now().astimezone().isoformat(timespec='seconds'), complete=True)
    write_json(stamp_path, stamp)
    return stamp, True


def first_rows(records, part, limit):
    """The rows a ``--limit`` run reads, as the reader steps do: the first ``limit`` test rows, or the first
    ``limit`` held-out rows of each fold (records keep their file order)."""
    if part != 'oof':
        return records[:limit]
    from common import data
    membership, taken, out = data.folds(), {}, []
    for record in records:
        fold = membership[record['ID']]
        if taken.get(fold, 0) < limit:
            out.append(record)
            taken[fold] = taken.get(fold, 0) + 1
    return out


def record_output(log, path, digest):
    """Record an output in run.json; paths outside the repository (ROAD_RUN_DIR) go to metrics."""
    try:
        log.output(path, digest)
    except ValueError:
        log.metric(**{f'output {Path(path).name}': digest})


def main():
    p = step_parser('Step 03: nine-view window geometry from the word cuts.')
    args = p.parse_args()
    if args.ids:
        p.error('--ids is not supported by step 03: views are built for every row of the cut file')
    selected = parts(args.rows)
    from common.progress import StepLog
    with StepLog(args.release, STEP_NAME, packages=('numpy',)) as log:
        for part in selected:
            stamp, built = build(args.release, part, limit=args.limit, force=args.force, log=log)
            path = views_dir(args.release) / f'{part}.jsonl'
            record_output(log, path, stamp['jsonl_sha256'])
            log.metric(**{f'{part}_rows': stamp['rows'], f'{part}_dropped_cuts': stamp['dropped_cuts'],
                          f'{part}_built': built})
            state = 'written' if built else 'already verified; skipped (use --force to rebuild)'
            print(f"views/{part}.jsonl: {stamp['rows']} rows, {stamp['dropped_cuts']} dropped cuts, {state}", flush=True)


if __name__ == '__main__':
    main()
