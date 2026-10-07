"""Competition files and the fixed five-fold split, with hash checks."""
from functools import lru_cache
import hashlib

from common import paths
from common.io import read_csv, sha256

FOLDS = (0, 1, 2, 3, 4)


def _expected_hashes():
    out = {}
    for line in paths.configured_path('checksums').read_text().splitlines():
        digest, name = line.split('  ', 1)
        out[name] = digest
    return out


def verify_csvs():
    expected = _expected_hashes()
    for part in ('train', 'test', 'sample'):
        path = paths.csv_path(part)
        if sha256(path) != expected[path.name]:
            raise ValueError(f'{path} does not match the configured checksums')


@lru_cache(maxsize=1)
def train_rows():
    """[(ID, Target)] in Train.csv order."""
    verify_csvs()
    cfg = paths.data_config()
    rows = [(r[cfg['id_column']], r[cfg['target_column']]) for r in read_csv(paths.csv_path('train'))]
    if len(rows) != cfg['rows']['train']:
        raise ValueError(f"expected {cfg['rows']['train']} training rows, found {len(rows)}")
    return rows


@lru_cache(maxsize=1)
def test_ids():
    """Test IDs in Test.csv order (the submission order)."""
    verify_csvs()
    cfg = paths.data_config()
    ids = [r[cfg['id_column']] for r in read_csv(paths.csv_path('test'))]
    if len(ids) != cfg['rows']['test']:
        raise ValueError(f"expected {cfg['rows']['test']} test rows, found {len(ids)}")
    return ids


@lru_cache(maxsize=1)
def folds():
    """{ID: fold} from artifacts/folds/membership.csv, hash-checked."""
    spec = paths.data_config()['folds']
    path = paths.ROOT / spec['file']
    expected = spec['sha256']
    if sha256(path) != expected:
        raise ValueError('artifacts/folds/membership.csv does not match membership.sha256')
    out = {r['ID']: int(r['fold']) for r in read_csv(path)}
    if set(out) != {k for k, _ in train_rows()} or set(out.values()) != set(FOLDS):
        raise ValueError('fold membership does not cover Train.csv exactly')
    if [sum(v == f for v in out.values()) for f in FOLDS] != spec['sizes']:
        raise ValueError('fold sizes differ from configs/data.yaml')
    return out


_IMAGE_HASHES = {}


def image_sha256(row_id):
    """Content identity, cached only while file metadata remains unchanged."""
    path = paths.image_path(row_id)
    stat = path.stat()
    key = (str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if key not in _IMAGE_HASHES:
        _IMAGE_HASHES[key] = sha256(path)
    return _IMAGE_HASHES[key]


def images_sha256(ids):
    return hashlib.sha256(''.join(f'{i} {image_sha256(i)}\n' for i in ids).encode()).hexdigest()


def fold_ids(fold):
    """Held-out IDs of one fold, in Train.csv order."""
    f = folds()
    return [k for k, _ in train_rows() if f[k] == fold]


def training_ids(fold):
    """Training-partition IDs for one fold (every other fold), in Train.csv order."""
    f = folds()
    return [k for k, _ in train_rows() if f[k] != fold]


def parse_folds(text):
    """'0-4' / '0,2' / '3' -> sorted tuple of folds."""
    out = set()
    for part in str(text).split(','):
        part = part.strip()
        if '-' in part:
            a, b = part.split('-')
            out.update(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    if not out or not out <= set(FOLDS):
        raise ValueError(f'invalid folds: {text!r}')
    return tuple(sorted(out))
