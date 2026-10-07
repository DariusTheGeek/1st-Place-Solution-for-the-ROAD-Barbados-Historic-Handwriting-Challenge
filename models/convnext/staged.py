"""Staged weight folders checked against the tracked release manifest (no torch needed).

The release's manifest fragment of a role (``artifacts/manifests/parts/<role>.json`` for the published
release, ``artifacts/manifests/<release>/<role>.json`` for a release built by ``run_training.sh``; see
``models/releases.py``) lists every staged file of the role with its byte count and SHA-256;
``download_weights.py`` fetches or verifies exactly these files. The ConvNeXt-large reader (step 16),
the cut models (step 02) and the aligner check each folder they read against that list before
loading anything, and refuse a fragment that describes another release, a folder the fragment does
not list, a missing file or symlink, and any size or hash difference. The reader refuses a smoke
release (bounded training) outside a ``--limit`` run.

Two levels, so that a run whose outputs already verify stays cheap:

* :func:`check_config` (before deciding what to compute): ``config.json`` matches the manifest and
  names exactly the weight file and hash the manifest lists;
* :func:`verify_files` (before loading): every listed file of the folder, weights included.
"""
import json
import os
from pathlib import Path

from common import paths
from common.io import sha256
from models import releases


class ManifestError(ValueError):
    """A staged folder does not match the release manifest."""


def shown(path):
    """Repository-relative text of a path (absolute when it lies outside the repository)."""
    return os.path.relpath(path, paths.ROOT)


def fragment_name(release, role):
    """Repository-relative path of the manifest fragment that lists the role's files for ``release``."""
    return shown(releases.fragment_file(release, role))


def fragment(role, release=None):
    """The role's manifest fragment for ``release`` (its own one when it has one, else the published one)."""
    path = releases.fragment_file(release, role)
    if not path.is_file():
        raise ManifestError(f'{shown(path)} is missing')
    return json.loads(path.read_text(encoding='utf-8'))


def folder_files(release, role, folder, *, allow_smoke=True):
    """``(entry, files)`` for one staged folder (``folder`` relative to ``weights/releases/<release>/``,
    for example ``convnext_large/f0``): the fragment's entry that lists it (with its ``fold`` or ``name``)
    and ``{file name: (bytes, sha256)}``. The ConvNeXt-large reader passes ``allow_smoke=False`` outside a
    ``--limit`` run, so that it never reads a smoke release (bounded training) for a submission; the cut
    models and the aligner accept one (their outputs feed only the model steps, which refuse it)."""
    doc = fragment(role, release)
    name = fragment_name(release, role)
    if doc.get('role') != role or doc.get('release') != release:
        raise ManifestError(f'{name} describes release {doc.get("release")!r}, not {release!r}')
    if doc.get('smoke') and not allow_smoke:
        raise ManifestError(releases.smoke_message(doc))
    prefix = str(folder).rstrip('/') + '/'
    entries = [group.values() if isinstance(group, dict) else group for group in (doc.get('folds'), doc.get('models'))]
    for entry in [e for group in entries if group for e in group]:
        if not isinstance(entry, dict) or not all('path' in f for f in entry.get('files', [])):
            continue
        files = {f['path'][len(prefix):]: (int(f['bytes']), f['sha256'])
                 for f in entry['files'] if f['path'].startswith(prefix)}
        if files:
            if len(files) != len(entry['files']) or any('/' in file for file in files):
                raise ManifestError(f'{name}: the entry for {folder} lists files outside that folder')
            return entry, files
    raise ManifestError(f'{name} lists no files for weights/releases/{release}/{folder}')


def check_file(path, size, digest, *, release, hash_file=True):
    if path.is_symlink() or not path.is_file():
        raise ManifestError(f'{shown(path)} is missing or not a regular file '
                            f'(run: bash scripts/01_get_weights.sh --release {release})')
    if path.stat().st_size != size or (hash_file and sha256(path) != digest):
        raise ManifestError(f'{shown(path)} does not match the release manifest (bytes or SHA-256)')


def check_config(release, role, folder, *, allow_smoke=True):
    """``(entry, files, config)`` after checking the folder's ``config.json`` against the manifest
    (bytes and SHA-256) and that it names the manifest's weight file, size and hash."""
    entry, files = folder_files(release, role, folder, allow_smoke=allow_smoke)
    root = paths.release_dir(release) / folder
    if 'config.json' not in files:
        raise ManifestError(f'{fragment_name(release, role)} does not list {folder}/config.json')
    check_file(root / 'config.json', *files['config.json'], release=release)
    config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
    spec = config.get('weights') or {}
    if files.get(spec.get('file')) != (int(spec.get('bytes', -1)), spec.get('sha256')):
        raise ManifestError(f'{shown(root / "config.json")} names weights that the release manifest does not list')
    return entry, files, config


def verify_files(release, folder, files):
    """Every file the manifest lists for the folder: a regular file with the listed size and SHA-256."""
    root = paths.release_dir(release) / folder
    for name, (size, digest) in sorted(files.items()):
        check_file(root / name, size, digest, release=release)


def release_folder(path):
    """``(release, folder)`` when ``path`` lies under ``weights/releases/<release>/``, else ``None``."""
    try:
        relative = Path(path).resolve().relative_to(paths.RELEASES.resolve())
    except ValueError:
        return None
    if len(relative.parts) < 2:
        return None
    return relative.parts[0], '/'.join(relative.parts[1:])
