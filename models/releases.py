"""Where a weight release lists the staged files of each model.

A release has a manifest, ``artifacts/manifests/<release>.json``, and one fragment per model (role) that lists
the files of every fold with their sizes and SHA-256. The published release keeps its fragments in
``artifacts/manifests/parts/``; a release built by ``run_training.sh`` keeps its own in
``artifacts/manifests/<release>/``, so building a release never changes the published fragments. Every step
that loads release weights finds a role's fragment with :func:`fragment_file`.

A release built from bounded training (``run_training.sh --max-steps N`` or ``--eval-limit N``) is marked
``"smoke": true``. Its model steps read it only in a bounded run (``--limit N``), whose outputs are smoke files
that never feed a submission (:func:`check_smoke`).
"""
import json
import os
from pathlib import Path

from common import paths

PUBLISHED_FRAGMENTS = 'parts'


class SmokeReleaseError(ValueError):
    """A model step was asked to read a smoke release outside a bounded (--limit) run."""


def fragment_file(release, role):
    """``artifacts/manifests/<release>/<role>.json`` when the release has its own fragments, else the published
    fragment ``artifacts/manifests/parts/<role>.json`` (whose ``release`` field the caller checks)."""
    manifests = paths.ARTIFACTS / 'manifests'
    if release and release != PUBLISHED_FRAGMENTS and '/' not in str(release):
        own = manifests / str(release) / f'{role}.json'
        if own.is_file():
            return own
    return manifests / PUBLISHED_FRAGMENTS / f'{role}.json'


def shown(path):
    """Repository-relative text of a path (absolute when it lies outside the repository)."""
    return os.path.relpath(Path(path), paths.ROOT)


def read_fragment(release, role):
    """``(path, fragment)`` of one role of a release; the fragment is ``None`` when the file is missing."""
    path = fragment_file(release, role)
    if not path.is_file():
        return path, None
    return path, json.loads(path.read_text(encoding='utf-8'))


def smoke_message(fragment):
    return (f"release {fragment.get('release')!r} was built from bounded training (a smoke release): its "
            f"{fragment.get('role')} weights are read only in a bounded run (--limit N), never for a submission")


def check_smoke(fragment, allow_smoke):
    """Refuse the fragment of a smoke release unless the calling step runs bounded (``--limit``)."""
    if fragment and fragment.get('smoke') and not allow_smoke:
        raise SmokeReleaseError(smoke_message(fragment))
    return fragment
