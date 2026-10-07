"""Verify and reconstruct the fixed fold table from its frozen grouping decisions.

python -m scripts.verify_folds [--output /tmp/membership.csv]
This does not select a new split; every training run uses the shipped split verbatim.
"""
import argparse
import hashlib
from common import data, paths
from common.io import csv_text, read_csv, read_json, sha256, atomic_write_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output')
    args = parser.parse_args()
    folder = paths.ARTIFACTS / 'folds'
    meta = read_json(folder / 'provenance.json')
    if sha256(folder / 'groups.csv') != meta['groups_sha256']:
        raise ValueError('grouping decisions differ from their provenance record')
    rows = read_csv(folder / 'groups.csv')
    table = {r['ID']: int(r['fold']) for r in rows}
    groups = {}
    for r in rows:
        groups.setdefault(r['group'], set()).add(r['fold'])
    if len(groups) != meta['groups'] or any(len(v) != 1 for v in groups.values()):
        raise ValueError('a group is split across folds or the group count differs')
    if table != data.folds():
        raise ValueError('grouping decisions differ from the training fold table')
    text = csv_text(('ID', 'fold'), [(i, table[i]) for i, _ in data.train_rows()])
    if hashlib.sha256(text.encode()).hexdigest() != meta['membership_sha256']:
        raise ValueError('reconstructed membership differs from the frozen table')
    if args.output:
        atomic_write_text(args.output, text)
    print(f'folds verified: {len(table)} rows, {len(groups)} groups')


if __name__ == '__main__':
    main()
