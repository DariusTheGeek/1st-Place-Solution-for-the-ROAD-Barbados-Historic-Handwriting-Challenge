"""Command-line flags shared by every step module (mirrors scripts/common.sh)."""
import argparse
import json
from pathlib import Path

from common.data import parse_folds


def step_parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--release', required=True, help='weight release; also names outputs/runs/<release>/')
    p.add_argument('--folds', default='0-4', type=parse_folds, help='e.g. 0-4 or 0,2')
    p.add_argument('--rows', default='test', choices=('test', 'oof', 'all'),
                   help='test rows, held-out training rows of each fold, or both')
    p.add_argument('--limit', type=int, default=None, help='first N rows per part only (smoke runs)')
    p.add_argument('--workers', type=int, default=8, help='CPU worker processes')
    p.add_argument('--force', action='store_true', help='redo work whose outputs already verify')
    p.add_argument('--ids', default=None, metavar='FILE',
                   help='vision-language reader steps only: read only these row IDs (JSON list or one ID per '
                        'line); the output is a partial file, never a submission input (other steps refuse it)')
    return p


def read_ids(path):
    """Row IDs from a JSON list or a one-ID-per-line text file (order kept, duplicates refused)."""
    if path is None:
        return None
    text = Path(path).read_text(encoding='utf-8')
    ids = json.loads(text) if text.lstrip().startswith('[') else [x.strip() for x in text.splitlines() if x.strip()]
    if len(ids) != len(set(ids)) or not all(isinstance(x, str) and x for x in ids):
        raise ValueError(f'{path}: IDs must be unique, non-empty strings')
    return ids


def parts(rows):
    return {'test': ('test',), 'oof': ('oof',), 'all': ('test', 'oof')}[rows]
