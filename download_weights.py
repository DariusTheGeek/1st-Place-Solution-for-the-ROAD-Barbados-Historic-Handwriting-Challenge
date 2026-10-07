"""Resolve one weight release: download what is missing, verify every file, then select it.

    python download_weights.py --release bundle-001            # download missing files, verify all
    python download_weights.py --release bundle-001 --verify   # verify only; downloads and writes nothing
    python download_weights.py --release bundle-001 --training --bases-only   # only the public bases
    python download_weights.py --release bundle-001 --roles convnext_large   # only these models' files

The release manifest (artifacts/manifests/<release>.json) lists every file with its byte count
and SHA-256: our reader packages and cut models (one Hugging Face repository at a pinned revision)
and the public upstream bases the adapter packages load on (their own repositories at pinned
revisions). A file counts only when its bytes and hash match, and every role fragment the manifest
names must match the SHA-256 the manifest lists. weights/releases/CURRENT is rewritten only after every file
of the release verifies, so a failed or partial download keeps the previously selected release.
The published DariusTheGeek/road-weights repository is public and ungated; no account or token
is needed for its pinned downloads, including the Kraken training base.

--bases-only resolves just the public bases (with --training also the training-only starting
points): what run_training.sh needs before it trains. --roles resolves just the files of the named
roles (a bounded run of run_training.sh aligns its training lines with the published ConvNeXt
models). Neither selects a release.

A release built by run_training.sh ("repository": {"kind": "local"}) is never downloaded and needs
no token: its files are verified where the release builder staged them, and a missing or changed
file is an error that names run_training.sh. A release built from bounded training ("smoke": true)
is verified only with --verify or inside a bounded run (--limit N, which points ROAD_RUN_DIR at
outputs/runs/<release>-limit<N>), and it is never selected.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / 'weights'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(release):
    path = ROOT / 'artifacts' / 'manifests' / f'{release}.json'
    if not path.exists():
        raise SystemExit(f'error: no manifest for release {release!r} at {path.relative_to(ROOT)} '
                         f'(a new release is built by: bash run_training.sh --release {release})')
    manifest = json.loads(path.read_text())
    if manifest.get('release') != release:
        raise SystemExit(f'error: {path.name} describes release {manifest.get("release")!r}, not {release!r}')
    return manifest


def is_local(manifest):
    """True for a release built on this machine by run_training.sh: nothing of it is ever downloaded."""
    return (manifest.get('repository') or {}).get('kind') == 'local'


def bounded_run(release):
    """True inside a bounded (--limit N) pipeline run: scripts/common.sh and run_inference.sh then point
    ROAD_RUN_DIR at outputs/runs/<release>-limit<N>."""
    folder = os.environ.get('ROAD_RUN_DIR')
    return bool(folder) and re.fullmatch(re.escape(release) + r'-limit[1-9][0-9]*', Path(folder).name) is not None


def entries(manifest, training=False, bases_only=False, roles=None):
    """(local path, repo id, revision, file name in repo, bytes, sha256) for every file of the release.

    Public bases the readers load on are always included; training-only starting points only with
    `training=True`; the release's own files unless `bases_only`. With `roles`, only the files of those
    roles and no base. A base may live in the release repository (`repo_prefix`) or in its own one.
    """
    out = []
    repo = manifest.get('repository') or {}
    if not bases_only:
        for f in manifest['files']:
            if roles is not None and f.get('role') not in roles:
                continue
            out.append((WEIGHTS / 'releases' / manifest['release'] / f['path'], repo.get('id'), repo.get('revision'),
                        f.get('repo_path', f['path']), f['bytes'], f['sha256']))
    bases = [] if roles is not None else \
        manifest.get('upstream', []) + (manifest.get('training_bases', []) if training else [])
    for base in bases:
        for f in base['files']:
            out.append((WEIGHTS / 'upstream' / base['name'] / f['path'], base['repo'], base['revision'],
                        base.get('repo_prefix', '') + f['path'], f['bytes'], f['sha256']))
    return out


def verify_file(path, size, digest):
    if path.is_symlink():
        return 'is a symlink (real files only)'
    if not path.is_file():
        return 'missing'
    if path.stat().st_size != size:
        return f'size {path.stat().st_size} != {size}'
    if sha256(path) != digest:
        return 'SHA-256 mismatch'
    return None


def hub_fetch(repo, revision, filename, dest_dir):
    """Download one file from a Hugging Face repository at an exact revision; returns its path.
    A failed download stops the run with one line instead of a traceback."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import (EntryNotFoundError, HfHubHTTPError, LocalEntryNotFoundError,
                                        RepositoryNotFoundError, RevisionNotFoundError)
    try:
        return Path(hf_hub_download(repo_id=repo, filename=filename, revision=revision, local_dir=dest_dir))
    except RepositoryNotFoundError as e:   # also GatedRepoError; anonymous users get this for private repositories
        raise SystemExit(f'error: {repo} cannot be downloaded without an account (HTTP '
                         f'{getattr(e.response, "status_code", "?")}: private, gated or missing). The weights must be '
                         f'public; see README section 7. Files already checked are kept.') from None
    except RevisionNotFoundError:
        raise SystemExit(f'error: {repo} has no revision {revision}; '
                         'the pinned revision must stay in its history') from None
    except (HfHubHTTPError, OSError) as e:
        if isinstance(e, EntryNotFoundError) and not isinstance(e, LocalEntryNotFoundError):
            # A file missing at the revision; the Hub answers the same for a full commit hash it does not have.
            raise SystemExit(f'error: {repo} has no {filename} at revision {revision}; '
                             'the pinned revision must stay in its history') from None
        # Network failures (LocalEntryNotFoundError: the Hub could not be reached), including hf_xet's ConnectionError
        raise SystemExit(f'error: downloading {repo}:{filename} failed ({type(e).__name__}); rerun step 01 to '
                         f'continue (files already checked are kept)') from None


def unexpected_files(manifest, training=False, bases_only=False, roles=None):
    """Files inside the release's folder, or inside the folder of a base it uses, that the manifest does not
    list (a mixed or stale cache: a loader could pick up a stray weight file), and folders that are symlinks.
    With `roles`, only the folders of those roles."""
    release = WEIGHTS / 'releases' / manifest['release']
    if roles is not None:
        return sorted(str(p.relative_to(WEIGHTS)) for role in roles for p in (release / role).rglob('*')
                      if (p.is_file() or p.is_symlink()) and str(p.relative_to(release)) not in
                      {f['path'] for f in manifest['files']})
    folders = {} if bases_only else {release: {f['path'] for f in manifest['files']}}
    for base in manifest.get('upstream', []) + (manifest.get('training_bases', []) if training else []):
        folders[WEIGHTS / 'upstream' / base['name']] = {f['path'] for f in base['files']}
    out = []
    for folder, listed in folders.items():
        if folder.is_symlink():
            out.append(f'{folder.relative_to(WEIGHTS)} (a symlink; real folders only)')
        elif folder.exists():
            out += [str(p.relative_to(WEIGHTS)) for p in folder.rglob('*')
                    if (p.is_file() or p.is_symlink()) and str(p.relative_to(folder)) not in listed]
    return sorted(out)


def fragment_problems(manifest):
    """Role fragments named by the manifest that are missing or differ from the SHA-256 it lists."""
    out = []
    for role, info in sorted((manifest.get('roles') or {}).items()):
        if not info.get('fragment') or not info.get('fragment_sha256'):
            continue
        path = ROOT / info['fragment']
        if path.is_symlink() or not path.is_file():
            out.append(f'{info["fragment"]}: missing')
        elif sha256(path) != info['fragment_sha256']:
            out.append(f'{info["fragment"]}: SHA-256 differs from the manifest')
    return out


def say(*parts):
    print(*parts, flush=True)   # progress reaches a redirected log at once


def resolve(release, verify_only=False, fetch=hub_fetch, log=say, training=False, bases_only=False, roles=None):
    manifest = load_manifest(release)
    local = is_local(manifest)
    rebuild = f'bash run_training.sh --release {release}'
    if roles is not None:
        unknown = sorted(set(roles) - {f.get('role') for f in manifest['files']})
        if unknown or bases_only:
            raise SystemExit(f'error: --roles {",".join(roles)}: ' + (f'release {release} has no role {unknown}'
                                                                      if unknown else 'not with --bases-only'))
    if not bases_only:
        if local and manifest.get('partial'):
            raise SystemExit(f'error: release {release} is not finished (only {", ".join(sorted(manifest["roles"]))} '
                             f'are staged); continue it with: {rebuild}')
        if manifest.get('smoke') and not verify_only and not bounded_run(release):
            raise SystemExit(f'error: release {release} was built from bounded training (a smoke release); it is read '
                             f'only in a bounded run: bash run_inference.sh --release {release} --limit N')
        problems = fragment_problems(manifest)
        if problems:
            raise SystemExit(f'error: release {release}: ' + '; '.join(problems)
                             + (f'; rebuild it with: {rebuild}' if local else ''))
    if not verify_only:
        WEIGHTS.mkdir(parents=True, exist_ok=True)  # a fresh checkout has no weights folder yet
    if not verify_only:                          # --verify writes nothing
        lock = open(WEIGHTS / '.download.lock', 'a')
        fcntl.flock(lock, fcntl.LOCK_EX)         # one download at a time; released at exit
        for stale in WEIGHTS.glob('tmp*'):      # left behind by an interrupted download
            if stale.is_dir() and not stale.is_symlink():
                shutil.rmtree(stale, ignore_errors=True)
    stray = unexpected_files(manifest, training, bases_only, roles)
    if stray:
        raise SystemExit(f'error: {len(stray)} entries under weights/ are not in the manifest of {release} '
                         f'(mixed or stale files, or symlinked folders), e.g. {stray[:3]}; remove them and rerun')
    todo = entries(manifest, training, bases_only, roles)
    problems = []
    for i, (path, repo, revision, name, size, digest) in enumerate(todo, 1):
        issue = verify_file(path, size, digest)
        if issue is None:
            log(f'[{i}/{len(todo)}] ok {path.relative_to(WEIGHTS)}')
            continue
        if verify_only or local:                 # a local release is verified only, never downloaded
            problems.append(f'{path.relative_to(WEIGHTS)}: {issue}')
            continue
        log(f'[{i}/{len(todo)}] fetching {repo}@{revision[:12]}:{name} ({size} bytes; local file {issue})')
        with tempfile.TemporaryDirectory(dir=WEIGHTS) as tmp:
            got = fetch(repo, revision, name, tmp)
            issue = verify_file(got, size, digest)
            if issue is not None:
                problems.append(f'{path.relative_to(WEIGHTS)}: downloaded file {issue}')
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(got), path)
    if problems:
        hint = ''
        if local:
            hint = (f'; release {release} was built on this machine by run_training.sh and is never downloaded: '
                    f'rebuild it with: {rebuild} (the public bases: {rebuild} --only bases)')
        raise SystemExit('error: release not selected; ' + '; '.join(problems[:10])
                         + (f' (+{len(problems) - 10} more)' if len(problems) > 10 else '') + hint)
    part = ' (public bases only)' if bases_only else (f' (roles {", ".join(roles)} only)' if roles is not None else '')
    if verify_only:
        log(f'release {release}: {len(todo)} files verified{part}')
        return len(todo)
    if bases_only or roles is not None:
        log(f'release {release}: {len(todo)} files verified{part}; no release selected')
        return len(todo)
    if manifest.get('smoke'):
        log(f'release {release}: {len(todo)} files verified; a smoke release (bounded training) is never selected')
        return len(todo)
    current = WEIGHTS / 'releases' / 'CURRENT'
    current.parent.mkdir(parents=True, exist_ok=True)
    tmp = current.with_name('CURRENT.tmp')
    tmp.write_text(release + '\n')
    os.replace(tmp, current)
    log(f'release {release}: {len(todo)} files verified; selected')
    return len(todo)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--release', required=True)
    p.add_argument('--verify', action='store_true', help='verify the local files only; download nothing')
    p.add_argument('--training', action='store_true', help='also fetch the training-only starting points')
    p.add_argument('--bases-only', action='store_true',
                   help="only the public bases (training needs these), not the release's own files")
    p.add_argument('--roles', default=None, help='only the files of these comma-separated roles (no base)')
    a = p.parse_args()
    roles = [r.strip() for r in a.roles.split(',') if r.strip()] if a.roles else None
    resolve(a.release, verify_only=a.verify, training=a.training, bases_only=a.bases_only, roles=roles)


if __name__ == '__main__':
    sys.exit(main())
