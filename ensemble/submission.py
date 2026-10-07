"""Submission file: header ID,Target; every test ID exactly once, in Test.csv order.

Step 20 writes it to outputs/runs/<release>/submission.csv and, for a complete inference run (not a
bounded --limit run, not the reference replay), also to FINAL, the path the Zindi submission guide names.
"""
from common import paths
from common.io import csv_text, atomic_write_text

FINAL = paths.ROOT / 'outputs' / 'submission' / 'final_submission.csv'


def validate(test_ids, rows):
    """Hard errors for a list of (ID, Target) rows; an empty list means the file is valid."""
    ids = [r[0] for r in rows]
    targets = [r[1] for r in rows]
    errors = []
    if len(ids) != len(set(ids)):
        errors.append('duplicate IDs')
    if ids != list(test_ids):
        errors.append('IDs differ from Test.csv or are out of order')
    if any(t == '' for t in targets):
        errors.append('empty predictions')
    if any('\n' in t or '\r' in t for t in targets):
        errors.append('embedded line breaks')
    return errors


def write(path, test_ids, predictions):
    rows = [(k, predictions[k]) for k in test_ids]
    errors = validate(test_ids, rows)
    if errors:
        raise ValueError('invalid submission: ' + '; '.join(errors))
    atomic_write_text(path, csv_text(('ID', 'Target'), rows, crlf=True))
    return rows
