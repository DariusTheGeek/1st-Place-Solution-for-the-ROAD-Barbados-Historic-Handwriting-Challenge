"""A weight download that cannot go on stops with one line that says why, never with a traceback."""
import hashlib
import json

import huggingface_hub
from huggingface_hub import errors
import pytest
import requests

import download_weights as dw

ACCOUNT = ('error: org/road cannot be downloaded without an account (HTTP {}: private, gated or missing). '
           'The weights must be public; see README section 7. Files already checked are kept.')
NETWORK = ('error: downloading org/road:role/f0/model.safetensors failed ({}); rerun step 01 to continue '
           '(files already checked are kept)')


def response(status):
    r = requests.Response()
    r.status_code = status
    return r


def hub_raises(monkeypatch, error):
    def download(**kwargs):
        raise error
    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', download)


@pytest.mark.parametrize('error,message', [
    (errors.RepositoryNotFoundError('Repository Not Found', response=response(401)), ACCOUNT.format(401)),
    (errors.GatedRepoError('Access to this repository is restricted', response=response(403)), ACCOUNT.format(403)),
    (errors.RepositoryNotFoundError('Repository Not Found'), ACCOUNT.format('?')),
    (errors.RevisionNotFoundError('Revision Not Found', response=response(404)),
     'error: org/road has no revision 0123abcd; the pinned revision must stay in its history'),
    # also the Hub's answer for a full commit hash it does not have
    (errors.EntryNotFoundError('Entry not found', response=response(404)),
     'error: org/road has no role/f0/model.safetensors at revision 0123abcd; '
     'the pinned revision must stay in its history'),
    (errors.LocalEntryNotFoundError('no connection and nothing cached'), NETWORK.format('LocalEntryNotFoundError')),
    (errors.HfHubHTTPError('500 Server Error', response=response(500)), NETWORK.format('HfHubHTTPError')),
    (requests.exceptions.ReadTimeout('read timed out'), NETWORK.format('ReadTimeout')),
    (ConnectionError('Network error'), NETWORK.format('ConnectionError')),   # how hf_xet reports a lost link
])
def test_download_failure_is_one_line(tmp_path, monkeypatch, error, message):
    hub_raises(monkeypatch, error)
    with pytest.raises(SystemExit) as stop:
        dw.hub_fetch('org/road', '0123abcd', 'role/f0/model.safetensors', tmp_path)
    assert stop.value.code == message
    assert stop.value.__cause__ is None and stop.value.__suppress_context__   # raised "from None": no traceback


def test_other_errors_keep_their_traceback(tmp_path, monkeypatch):
    hub_raises(monkeypatch, ValueError('Repo id must use alphanumeric chars'))   # a wrong manifest, not the network
    with pytest.raises(ValueError):
        dw.hub_fetch('org/road', '0123abcd', 'role/f0/model.safetensors', tmp_path)


def test_inaccessible_repository_keeps_checked_files_and_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(dw, 'ROOT', tmp_path)
    monkeypatch.setattr(dw, 'WEIGHTS', tmp_path / 'weights')
    payloads = {'role/f0/model.safetensors': b'checked', 'role/f1/model.safetensors': b'missing'}
    manifest = dict(release='unit-001', repository=dict(id='org/road', revision='0' * 40),
                    files=[dict(path=name, bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
                           for name, payload in payloads.items()])
    (tmp_path / 'artifacts' / 'manifests').mkdir(parents=True)
    (tmp_path / 'artifacts' / 'manifests' / 'unit-001.json').write_text(json.dumps(manifest))
    checked = tmp_path / 'weights' / 'releases' / 'unit-001' / 'role' / 'f0' / 'model.safetensors'
    checked.parent.mkdir(parents=True)
    checked.write_bytes(b'checked')
    current = tmp_path / 'weights' / 'releases' / 'CURRENT'
    current.write_text('older-release\n')
    hub_raises(monkeypatch, errors.RepositoryNotFoundError('Repository Not Found', response=response(401)))
    with pytest.raises(SystemExit, match='cannot be downloaded without an account'):
        dw.resolve('unit-001', log=lambda *_: None)
    assert checked.read_bytes() == b'checked' and current.read_text() == 'older-release\n'
    assert not list((tmp_path / 'weights').glob('tmp*'))   # the download's temporary folder is removed
