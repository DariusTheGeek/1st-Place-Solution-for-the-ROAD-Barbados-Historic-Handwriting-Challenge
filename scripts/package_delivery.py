"""Build a review ZIP from an explicit allowlist of current files, including uncommitted files.

python -m scripts.package_delivery --output /tmp/road-review.zip
python -m scripts.package_delivery --output /tmp/road-with-weights.zip --include-weights

The source ZIP needs accessible pinned downloads; --include-weights also ships every inference weight.
Training-only public starting points are still acquired by the training workflow.
The tools that build deliveries (this script and the public copy) stay in the repository, not in the ZIP.
Entries unpack as 0755 (scripts and executables) or 0644 (everything else).
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile

import yaml

from common import data, paths
from common.io import sha256
from download_weights import entries, fragment_problems

ROOT_FILES = ('README.md', 'SOLUTION.md', 'README.pdf', 'SOLUTION_SUMMARY.pdf', 'NOTICE.md', 'install.sh',
              'run_inference.sh', 'run_training.sh', 'download_weights.py', 'pytest.ini', '.gitignore')
SOURCE_DIRS = ('common', 'configs', 'models', 'preprocessing', 'ensemble', 'scripts', 'install', 'tests',
               'assets', 'LICENSES', 'artifacts/folds', 'artifacts/lm', 'outputs/reference')
SUFFIXES = {'.py', '.md', '.sh', '.yaml', '.yml', '.json', '.jsonl', '.csv', '.txt', '.env', '.lock',
            '.png', '.svg', '.arpa', '.sha256', '.jinja'}
# Delivery tools and the tests that cover only them: kept in the repository, left out of the ZIP.
TOOLS = ('scripts/package_delivery.py', 'scripts/export_public.py', 'scripts/setup_public.py',
         'tests/test_package_delivery.py', 'tests/test_public_export.py')


def collect(include_weights=False):
    release = yaml.safe_load((paths.CONFIGS / 'pipeline.yaml').read_text())['release']
    manifest_path = paths.ARTIFACTS / 'manifests' / f'{release}.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('smoke') or manifest.get('partial'):
        raise ValueError('delivery needs a complete, unbounded weight release')
    errors = fragment_problems(manifest)
    if errors:
        raise ValueError(errors)
    readers = yaml.safe_load((paths.CONFIGS / 'ensemble.yaml').read_text())['roles']
    for role in readers:
        info = manifest['roles'].get(role)
        if not info:
            raise ValueError(f'delivery needs reader {role}')
        fragment = json.loads((paths.ROOT / info['fragment']).read_text())
        folds = fragment.get('folds', [])
        folds = ([int(fold.removeprefix('f')) for fold in folds] if isinstance(folds, dict)
                 else [fold['fold'] for fold in folds])
        listed = {file.get('fold') for file in manifest['files'] if file.get('role') == role}
        if sorted(folds) != list(data.FOLDS) or listed != set(data.FOLDS):
            raise ValueError(f'delivery needs folds 0–4 for reader {role}')
    data.verify_csvs()
    from ensemble.run import verify_reference_manifest
    verify_reference_manifest()
    from ensemble.submission import FINAL, validate
    from common.io import read_csv
    rows = read_csv(FINAL)
    if not rows or list(rows[0]) != ['ID', 'Target']:
        raise ValueError('final submission header must be ID,Target')
    errors = validate(data.test_ids(), [(row['ID'], row['Target']) for row in rows])
    if errors:
        raise ValueError(errors)
    files = {paths.ROOT / name for name in ROOT_FILES}
    files.add(FINAL)
    for name in SOURCE_DIRS:
        directory = paths.ROOT / name
        if not directory.is_dir():
            raise ValueError(f'missing required directory: {name}')
        for file in directory.rglob('*'):
            if file.is_file() and not any(p.startswith('.') or p == '__pycache__' for p in file.relative_to(directory).parts):
                if file.suffix in SUFFIXES or file.name == 'MANIFEST.sha256':
                    files.add(file)
    files.update([paths.csv_path(p) for p in ('train', 'test', 'sample')])
    files.update((paths.configured_path('checksums'), manifest_path,
                  paths.ROOT / paths.data_config()['images']['manifest']))
    for info in manifest['roles'].values():
        files.add(paths.ROOT / info['fragment'])
    if include_weights:
        for file, _, _, _, size, digest in entries(manifest):
            if not file.is_file() or file.stat().st_size != size or sha256(file) != digest:
                raise ValueError(f'missing or corrupt weight: {file}')
            files.add(file)
    for file in files:
        if file.is_symlink() or not file.is_file() or not file.resolve().is_relative_to(paths.ROOT.resolve()):
            raise ValueError(f'not a regular repository file: {file}')
    return release, sorted(files)


def without_tools(files):
    """The files without TOOLS. A remaining file that still names one would fail in the unpacked copy."""
    kept = [file for file in files if file.relative_to(paths.ROOT).as_posix() not in TOOLS]
    names = [Path(tool).stem for tool in TOOLS]
    for file in kept:
        if file.suffix in {'.py', '.sh', '.md'} and any(name in file.read_text() for name in names):
            raise ValueError(f'{file.relative_to(paths.ROOT)} names a delivery tool that the ZIP leaves out')
    return kept


def entry(archive, name, mode, date_time=(1980, 1, 1, 0, 0, 0)):
    """The entry archive.open(name, 'w') creates, with Unix permissions `mode` instead of Python's 0600
    (unpacked scripts would not run, and other users could not read the files)."""
    info = zipfile.ZipInfo(name, date_time)
    info.compress_type, info._compresslevel = archive.compression, archive.compresslevel
    info.external_attr = (0o100000 | mode) << 16   # a regular file
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--include-weights', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f'output already exists: {output}')
    release, files = collect(args.include_weights)
    files = without_tools(files)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + '.part')
    inventory = {}
    try:
        with zipfile.ZipFile(partial, 'w', zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
            for file in files:
                name = file.relative_to(paths.ROOT).as_posix()
                mode = 0o755 if file.suffix == '.sh' or file.stat().st_mode & 0o111 else 0o644
                # Stream through the same bytes that are hashed, including large weight files.
                h = hashlib.sha256()
                with file.open('rb') as src, archive.open(entry(archive, name, mode), 'w', force_zip64=True) as dst:
                    for chunk in iter(lambda: src.read(8 << 20), b''):
                        h.update(chunk)
                        dst.write(chunk)
                inventory[name] = h.hexdigest()
            built = time.localtime()[:6]   # what writestr(name, ...) stamps
            archive.writestr(entry(archive, 'DELIVERY.sha256', 0o644, built),
                             ''.join(f'{digest}  {name}\n' for name, digest in inventory.items()))
            archive.writestr(entry(archive, 'DELIVERY.json', 0o644, built),
                             json.dumps(dict(release=release, includes_inference_weights=args.include_weights,
                                             files=len(files), inventory='DELIVERY.sha256'), indent=2) + '\n')
        partial.replace(output)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    print(f'{output}: {len(files)} files, {output.stat().st_size:,} bytes, sha256={sha256(output)}')


if __name__ == '__main__':
    main()
