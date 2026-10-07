"""Durable completion checks that need no model weights or GPU."""
import json

from common.io import sha256
from models.kraken import train as kraken


def test_kraken_endpoint_alone_cannot_skip_missing_run_records(tmp_path):
    assert not kraken.finished_outputs(tmp_path, 5, 10, 'binding', 2)
    summary = dict(status='stopped', step=5, updates=10, binding_sha256='binding')
    (tmp_path / 'summary.json').write_text(json.dumps(summary))
    assert kraken.finished_outputs(tmp_path, 5, 10, 'binding')
    assert not kraken.finished_outputs(tmp_path, 5, 10, 'binding', 2)
    folder = tmp_path / 'evaluation'
    folder.mkdir()
    predictions = folder / 'step-000005.jsonl'
    predictions.write_text('{"ID":"first","text":"line"}\n')
    record = dict(step=5, rows=2, predictions=predictions.name, predictions_sha256=sha256(predictions))
    (folder / 'step-000005.json').write_text(json.dumps(record))
    assert kraken.finished_outputs(tmp_path, 5, 10, 'binding', 2)
    assert not kraken.finished_outputs(tmp_path, 5, 10, 'other-binding', 2)
    assert not kraken.finished_outputs(tmp_path, 5, 10, 'binding', 3)
    predictions.write_text('corrupt')
    assert not kraken.finished_outputs(tmp_path, 5, 10, 'binding', 2)
    (tmp_path / 'summary.json').unlink()
    assert not kraken.finished_outputs(tmp_path, 5, 10, 'binding')
