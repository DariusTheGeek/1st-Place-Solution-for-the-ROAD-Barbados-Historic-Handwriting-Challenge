"""Acquire and verify the configured competition images without training."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

from common import data, paths
from common.io import sha256


def image_manifest(spec):
    entries = {}
    for line in (paths.ROOT / spec['manifest']).read_text().splitlines():
        digest, name = line.split('  ', 1)
        if Path(name).name != name or name in entries:
            raise ValueError('invalid or duplicate image manifest entry')
        entries[name] = digest
    expected = {f'{i}.jpg' for i, _ in data.train_rows()} | {f'{i}.jpg' for i in data.test_ids()}
    if set(entries) != expected or len(entries) != spec['files']:
        raise ValueError('image manifest does not cover the configured data exactly')
    return entries


def verified_images(folder, entries):
    return (folder.is_dir() and {p.name for p in folder.glob('*.jpg')} == set(entries)
            and all((folder / n).is_file() and sha256(folder / n) == h for n, h in entries.items()))


def acquire(force=False):
    data.verify_csvs()
    spec = paths.data_config()['images']
    folder, archive = paths.IMAGES, paths.ROOT / spec['archive']
    entries = image_manifest(spec)
    if not force and verified_images(folder, entries):
        print(f'images verified by content: {len(entries)} files; nothing to do')
        return
    valid_archive = (archive.is_file() and archive.stat().st_size == spec['bytes']
                     and sha256(archive) == spec['sha256'])
    if not valid_archive:
        archive.parent.mkdir(parents=True, exist_ok=True)
        partial = archive.with_suffix(archive.suffix + '.part')
        subprocess.run(['curl', '-fL', '--retry', '5', '--retry-delay', '5', '-o', str(partial), spec['url']], check=True)
        if partial.stat().st_size != spec['bytes'] or sha256(partial) != spec['sha256']:
            raise ValueError('downloaded image archive does not match configs/data.yaml')
        partial.replace(archive)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.images-', dir=folder.parent) as temporary:
        target = Path(temporary)
        with zipfile.ZipFile(archive) as source:
            seen = set()
            for entry in source.infolist():
                if entry.is_dir() or not entry.filename.endswith('.jpg'):
                    continue
                name = Path(entry.filename).name
                if name not in entries or name in seen:
                    raise ValueError(f'unexpected or duplicate image: {name}')
                seen.add(name)
                with source.open(entry) as src, (target / name).open('wb') as dst:
                    shutil.copyfileobj(src, dst)
        if not verified_images(target, entries):
            raise ValueError('extracted images do not match their manifest')
        folder.mkdir(parents=True, exist_ok=True)
        for name in entries:
            (target / name).replace(folder / name)
        for extra in folder.glob('*.jpg'):
            if extra.name not in entries:
                extra.unlink()
    print(f'images verified by content: {len(entries)} files in {folder}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force', action='store_true')
    acquire(parser.parse_args().force)
