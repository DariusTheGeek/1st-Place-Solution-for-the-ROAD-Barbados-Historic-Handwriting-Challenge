"""The delivery ZIP builder (scripts/package_delivery.py, a repository tool the ZIP leaves out): its allowlist and
checks, the files it leaves out, and the Unix permissions its entries unpack with."""
import shutil
import stat
import subprocess
import sys
import zipfile

import pytest

from common import paths
from common.io import read_json, sha256, write_json
import download_weights
from scripts import package_delivery


def test_delivery_allowlist_includes_current_sources_and_excludes_runs():
    release, files = package_delivery.collect()
    names = {p.relative_to(paths.ROOT).as_posix() for p in files}
    assert {'run_training.sh', 'models/releases.py', 'common/provenance.py', 'artifacts/images.sha256'} <= names
    assert not any(n.startswith(('.git/', '.venvs/', 'outputs/runs/', 'weights/', 'data/images/')) for n in names)
    assert all('entry-smoke' not in n for n in names)


@pytest.mark.parametrize('role', ['qwen3vl_strip', 'qwen3vl_nine', 'qwen35_strip', 'qwen35_nine',
                                 'lighton_strip', 'lighton_nine', 'convnext_large', 'kraken_medium'])
@pytest.mark.parametrize('missing_from', ['fragment', 'manifest'])
def test_delivery_rejects_missing_reader_folds(tmp_path, monkeypatch, role, missing_from):
    for folder in ('configs', 'artifacts/manifests'):
        shutil.copytree(paths.ROOT / folder, tmp_path / folder)
    monkeypatch.setattr(paths, 'ROOT', tmp_path)
    monkeypatch.setattr(paths, 'CONFIGS', tmp_path / 'configs')
    monkeypatch.setattr(paths, 'ARTIFACTS', tmp_path / 'artifacts')
    # Keep fragment hashes valid: missing folds must fail even with partial=false.
    manifest_path = paths.ARTIFACTS / 'manifests/bundle-001.json'
    manifest = read_json(manifest_path)
    manifest['partial'] = False
    manifest['smoke'] = False
    if missing_from == 'fragment':
        fragment_path = paths.ROOT / manifest['roles'][role]['fragment']
        fragment = read_json(fragment_path)
        folds = fragment['folds']
        fragment['folds'] = ({key: value for key, value in folds.items() if key in ('0', 'f0')}
                             if isinstance(folds, dict) else [fold for fold in folds if fold['fold'] == 0])
        write_json(fragment_path, fragment)
        manifest['roles'][role]['fragment_sha256'] = sha256(fragment_path)
    else:
        manifest['files'] = [file for file in manifest['files']
                             if file.get('role') != role or file.get('fold') == 0]
    write_json(manifest_path, manifest)
    monkeypatch.setattr(download_weights, 'ROOT', tmp_path)
    with pytest.raises(ValueError, match=f'delivery needs folds 0–4 for reader {role}'):
        package_delivery.collect()


def test_zip_leaves_out_the_delivery_tools():
    _, files = package_delivery.collect()
    shipped = {file.relative_to(paths.ROOT).as_posix() for file in package_delivery.without_tools(files)}
    for tool in package_delivery.TOOLS:
        assert (paths.ROOT / tool).is_file() and tool not in shipped   # kept in the repository only
    assert {'download_weights.py', 'install/install.sh', 'tests/test_delivery_gates.py'} <= shipped


def test_zip_refuses_a_file_that_names_a_left_out_tool(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, 'ROOT', tmp_path)
    (tmp_path / 'tests').mkdir()
    user = tmp_path / 'tests' / 'test_user.py'
    user.write_text('from scripts.setup_public import main\n')
    with pytest.raises(ValueError, match='tests/test_user.py names a delivery tool'):
        package_delivery.without_tools([user])


def test_zip_entries_unpack_runnable_and_readable(tmp_path, monkeypatch):
    # on disk -> in the ZIP: scripts and executables 0755, everything else 0644
    modes = {'README.md': (0o600, 0o644), 'common/io.py': (0o664, 0o644), 'install.sh': (0o664, 0o755),
             'scripts/01_get_weights.sh': (0o600, 0o755), 'tools/run': (0o700, 0o755)}
    root = tmp_path / 'repo'
    for name, (mode, _) in modes.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(f'{name}\n')
        (root / name).chmod(mode)
    monkeypatch.setattr(paths, 'ROOT', root)
    monkeypatch.setattr(package_delivery, 'collect', lambda include_weights: ('unit', sorted(root / n for n in modes)))
    output = tmp_path / 'road.zip'
    monkeypatch.setattr(sys, 'argv', ['package_delivery', '--output', str(output)])
    package_delivery.main()
    with zipfile.ZipFile(output) as archive:
        infos = archive.infolist()
    assert [info.filename for info in infos] == sorted(modes) + ['DELIVERY.sha256', 'DELIVERY.json']
    assert all(info.compress_type == zipfile.ZIP_DEFLATED for info in infos)
    assert all(info.date_time == (1980, 1, 1, 0, 0, 0) for info in infos[:len(modes)])
    if not all(shutil.which(tool) for tool in ('zipinfo', 'unzip', 'sha256sum')):
        pytest.skip('zipinfo, unzip or sha256sum not installed')
    listing = subprocess.run(['zipinfo', str(output)], capture_output=True, text=True, check=True).stdout
    shown = {line.split()[-1]: line.split()[0] for line in listing.splitlines()[2:-1]}
    assert shown == dict({name: stat.filemode(0o100000 | mode) for name, (_, mode) in modes.items()},
                         **{'DELIVERY.sha256': '-rw-r--r--', 'DELIVERY.json': '-rw-r--r--'})
    unpacked = tmp_path / 'unpacked'
    subprocess.run(['unzip', '-q', str(output), '-d', str(unpacked)], check=True)
    assert {name: (unpacked / name).stat().st_mode & 0o777 for name in modes} == \
        {name: mode for name, (_, mode) in modes.items()}
    subprocess.run(['sha256sum', '--quiet', '-c', 'DELIVERY.sha256'], cwd=unpacked, check=True)
