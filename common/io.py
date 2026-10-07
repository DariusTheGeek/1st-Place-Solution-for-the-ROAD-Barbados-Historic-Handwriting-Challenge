"""File helpers shared by every step: hashing, atomic writes, CSV and JSON lines."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique per process: several processes of one step may share a log folder.
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    with open(tmp, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_text(path, text):
    atomic_write_bytes(path, text.encode('utf-8'))


def write_json(path, obj):
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False) + '\n')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_csv(path, unique_ids=True):
    """Rows as dicts. Accepts files with or without a byte-order mark."""
    with open(path, newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if unique_ids and rows and 'ID' in rows[0]:
        ids = [r['ID'] for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f'duplicate IDs in {path}')
    return rows


def csv_text(header, rows, crlf=False):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\r\n' if crlf else '\n')
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def write_csv(path, header, rows, crlf=False):
    atomic_write_text(path, csv_text(header, rows, crlf))


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, items):
    atomic_write_text(path, ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in items))
