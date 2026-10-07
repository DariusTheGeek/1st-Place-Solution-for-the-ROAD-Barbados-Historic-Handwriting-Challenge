"""A cleanup interruption must not erase a completed LightOn run's durable status."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip('torch')
from models.lighton import train as lighton


def test_cleanup_stop_keeps_completed_endpoint_reusable(tmp_path, monkeypatch):
    run = lighton.Run.__new__(lighton.Run)
    run.run_dir, run.binding_sha = tmp_path, 'binding'
    run.step = run.end_step = 1
    run.args = SimpleNamespace(force=False, eval_rows=None)
    endpoint = tmp_path / 'endpoints/step-00000001'
    endpoint.mkdir(parents=True)
    (endpoint / 'package.json').write_text('{}')
    checkpoint = tmp_path / 'checkpoint-00000001'
    checkpoint.mkdir()
    (checkpoint / 'ready.json').write_text('{}')
    run.summary(status='exported', step=1, endpoint=str(endpoint), evaluation_rows_requested=None)
    monkeypatch.setattr(lighton.lighton_model, 'verify_package', lambda *args: None)
    original_rmdir = Path.rmdir

    def stop_after_cleanup(path):
        original_rmdir(path)
        if path == checkpoint:
            raise SystemExit(143)

    monkeypatch.setattr(Path, 'rmdir', stop_after_cleanup)
    with pytest.raises(SystemExit):
        run.finish('completed', None)
    assert not checkpoint.exists()
    assert json.loads((tmp_path / 'summary.json').read_text())['status'] == 'completed'
    assert run.completed()
