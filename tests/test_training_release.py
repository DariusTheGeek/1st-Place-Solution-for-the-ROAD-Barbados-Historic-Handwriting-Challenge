"""The release builder (scripts/train/make_release.py) and the weight step for releases built by run_training.sh.

Fixtures only: tiny trainer outputs in the real record layouts (tests/training_fakes.py); no model, no GPU.
"""
import hashlib
import json
import os
import struct

import pytest

from common import data, paths
from models import releases
from tests import training_fakes as fakes_lib

REL = 'unit-run'


@pytest.fixture
def repo(tmp_path, monkeypatch):
    from scripts.train import make_release
    fakes = fakes_lib.fake_repository(tmp_path, monkeypatch)
    monkeypatch.setattr(make_release, '_crop_bank', lambda release, fold: fakes.bank(fold))
    return fakes


def build(**kw):
    from scripts.train import make_release
    return make_release.build(REL, **kw)


def fragment(role, release=REL):
    return json.loads(releases.fragment_file(release, role).read_text())


# ---------------------------------------------------------------------------------------------------------------
# digests: the definitions of the published fragments
# ---------------------------------------------------------------------------------------------------------------


def test_tensor_digests_follow_the_published_definitions(tmp_path):
    from scripts.train import make_release as M
    path = tmp_path / 'w.safetensors'
    fakes_lib.write_safetensors(path, {'b.w': ('F32', [2, 2], bytes(range(16))), 'a.w': ('BF16', [4], bytes(8))})
    table = M.tensor_table(path)
    rows = {n: (d, s, hashlib.sha256(raw).hexdigest()) for n, (d, s, raw) in
            {'b.w': ('F32', [2, 2], bytes(range(16))), 'a.w': ('BF16', [4], bytes(8))}.items()}
    assert table == rows
    lines = ''.join(sorted(f'{n}\t{d}\t{s}\t{h}\n' for n, (d, s, h) in rows.items()))
    assert M.ctc_digest(table) == (2, hashlib.sha256(lines.encode()).hexdigest())
    assert M.kraken_digest(table) == hashlib.sha256(json.dumps(sorted([n, *r] for n, r in rows.items()),
                                                               separators=(',', ':')).encode()).hexdigest()
    combined = ''.join(f'{n}|{rows[n][0]}|{rows[n][1]}|{rows[n][2]}\n' for n in sorted(rows))
    assert M.qwen3vl_digest(table) == hashlib.sha256(combined.encode()).hexdigest()
    assert M.lighton_digest(table) == hashlib.sha256(json.dumps({n: list(r) for n, r in rows.items()}, sort_keys=True,
                                                                separators=(',', ':')).encode()).hexdigest()
    state = hashlib.sha256(b'dict{')
    for n in ('a.w', 'b.w'):
        key = (json.dumps(n) + '\n').encode()
        state.update(str(len(key)).encode() + b':' + key)
        dtype, shape = {'a.w': ('torch.bfloat16', (4,)), 'b.w': ('torch.float32', (2, 2))}[n]
        state.update(f'tensor:{dtype}:{shape}:'.encode())
        state.update(bytes(8) if n == 'a.w' else bytes(range(16)))
    state.update(b'}')
    assert M.qwen35_state_digest(path) == state.hexdigest()


@pytest.mark.skipif(not (paths.release_dir('bundle-001') / 'kraken_medium' / 'f0').is_dir(),
                    reason='bundle-001 is not staged')
def test_digests_reproduce_the_published_fragment():
    """On the staged published release: the builder's digest of a staged file equals the listed one."""
    from scripts.train import make_release as M
    kraken = json.loads((paths.ARTIFACTS / 'manifests' / 'parts' / 'kraken_medium.json').read_text())['folds']['f0']
    table = M.tensor_table(paths.release_dir('bundle-001') / 'kraken_medium' / 'f0' / 'model.safetensors')
    assert (len(table), M.kraken_digest(table)) == (kraken['tensors'], kraken['tensor_digest'])
    gap = json.loads((paths.ARTIFACTS / 'manifests' / 'parts' / 'segmenter.json').read_text())['models'][2]
    weights = next(f for f in gap['files'] if f['path'].endswith('.safetensors'))
    count, digest = M.ctc_digest(M.tensor_table(paths.release_dir('bundle-001') / weights['path']))
    assert (count, digest) == (weights['tensors'], weights['tensors_sha256'])


# ---------------------------------------------------------------------------------------------------------------
# a whole release
# ---------------------------------------------------------------------------------------------------------------


def test_release_holds_exactly_the_published_files_as_real_copies(repo):
    repo.marker(REL, folds=(0,))
    repo.whole_release(REL, folds=(0,))
    manifest = build()
    published = json.loads((paths.ARTIFACTS / 'manifests' / 'bundle-001.json').read_text())
    assert manifest['release'] == REL and manifest['repository']['kind'] == 'local'
    assert manifest['repository']['built_by'] == 'run_training.sh'
    assert not manifest['smoke'] and not manifest['partial'] and manifest['folds'] == [0]
    assert manifest['upstream'] == published['upstream'] and manifest['training_bases'] == published['training_bases']
    assert set(manifest['configs']) == {'ensemble.yaml', 'kenlm.yaml', 'pipeline.yaml', 'data.yaml'}
    assert manifest['configs']['pipeline.yaml'] == fakes_lib.sha(paths.CONFIGS / 'pipeline.yaml')
    for key in ('release', 'repository', 'files', 'upstream', 'training_bases', 'roles', 'configs', 'totals'):
        assert key in manifest
    assert list(manifest['roles']) == ['qwen3vl_strip', 'qwen3vl_nine', 'qwen35_strip', 'qwen35_nine', 'lighton_strip',
                                       'lighton_nine', 'convnext_large', 'kraken_medium', 'segmenter']
    # every file: listed with its role and fold (or model), a single real file with the listed bytes and SHA-256
    names = {}
    for f in manifest['files']:
        path = paths.release_dir(REL) / f['path']
        assert not path.is_symlink() and path.is_file() and os.stat(path).st_nlink == 1
        assert path.stat().st_size == f['bytes'] and fakes_lib.sha(path) == f['sha256']
        assert f['role'] in manifest['roles'] and ('fold' in f) != ('model' in f)
        names.setdefault(f['role'], set()).add(f['path'].rsplit('/', 1)[1])
    from scripts.train import make_release as M
    for role in manifest['roles']:
        template = json.loads((paths.ARTIFACTS / 'manifests' / 'parts' / f'{role}.json').read_text())
        assert names[role] == set(M.template_names(role, template)), role
    assert sum(1 for f in manifest['files'] if f['role'] == 'convnext_large') == 10       # always five folds
    assert {f['model'] for f in manifest['files'] if f['role'] == 'segmenter'} == set(M.stages.SEGMENTER_MODELS)
    assert {f['fold'] for f in manifest['files'] if f['role'] == 'kraken_medium'} == {0}
    assert not (paths.release_dir(REL) / 'kraken_medium' / 'f0' / 'probe.npz').exists()   # inference never loads it
    # fragments: the published layout, this release's files, the held-out evidence, listed hashes
    for role, info in manifest['roles'].items():
        path = paths.ROOT / info['fragment']
        assert path == releases.fragment_file(REL, role) and fakes_lib.sha(path) == info['fragment_sha256']
        doc = fragment(role)
        template = json.loads((paths.ARTIFACTS / 'manifests' / 'parts' / f'{role}.json').read_text())
        assert doc['release'] == REL and doc['role'] == role and 'smoke' not in doc
        assert set(doc) == set(template)
        assert doc.get('loader') == template.get('loader') and doc.get('base') == template.get('base')
    conv = fragment('convnext_large')['folds']
    assert [e['fold'] for e in conv] == [0, 1, 2, 3, 4]
    assert all(e['training']['held_out_fold'] == e['fold'] for e in conv)
    assert [m['training']['held_out_fold'] for m in fragment('segmenter')['models']] == [None, None, 0, 1, 2, 3, 4]
    assert [m['kind'] for m in fragment('segmenter')['models']] == ['ctc_reader'] * 2 + ['gap_finder'] * 5
    for role, key in (('qwen3vl_nine', '0'), ('lighton_strip', '0'), ('kraken_medium', 'f0')):
        entry = fragment(role)['folds'][key]
        assert entry['training']['held_out_fold'] == 0 and entry['training']['complete'] is True
    assert fragment('qwen35_strip')['folds'][0]['training']['held_out_fold'] == 0
    q = fragment('qwen3vl_strip')['folds']['0']
    assert (q['tensors'], q['lora_tensors'], q['full_module_tensors'], q['dtypes']) == (3, 2, 1, ['BF16', 'F32'])
    assert fragment('lighton_nine')['bytes'] == fragment('lighton_nine')['folds']['0']['bytes']
    recipe = fragment('qwen35_nine')['recipe']
    assert recipe['sha256'] == fakes_lib.sha(paths.ROOT / recipe['path'])


def test_readers_and_the_weight_step_accept_the_release(repo, monkeypatch):
    import download_weights as dw
    from models.convnext import staged
    repo.marker(REL, folds=(0,))
    repo.whole_release(REL, folds=(0,))
    build()
    # the step-02/16 and aligner check, the Kraken and Qwen3-VL reader lookups
    entry, files, _ = staged.check_config(REL, 'convnext_large', 'convnext_large/f3')
    assert entry['fold'] == 3 and set(files) == {'model_ema.safetensors', 'config.json'}
    staged.verify_files(REL, 'convnext_large/f3', files)
    entry, files, _ = staged.check_config(REL, 'segmenter', 'segmenter/gap_f2')
    assert entry['name'] == 'gap_f2'
    from models.kraken import predict as kraken
    recipe, _ = kraken.load_recipe()
    weights = kraken.check_weights(REL, recipe, (0,))
    assert weights[0]['model'] == paths.release_dir(REL) / 'kraken_medium' / 'f0' / 'model.safetensors'
    from models.qwen3vl import predict as qwen3vl
    part = qwen3vl.manifest_part('qwen3vl_nine', REL)
    assert part['release'] == REL and qwen3vl.manifest_part('qwen3vl_nine')['release'] == 'bundle-001'
    cache = {}
    assert qwen3vl.verify_files(paths.release_dir(REL) / 'qwen3vl_nine' / 'f0', part['folds']['0']['files'], cache)
    # step 01: verified where the builder staged it, never downloaded, then selected
    monkeypatch.setattr(dw, 'ROOT', repo.root)
    monkeypatch.setattr(dw, 'WEIGHTS', repo.root / 'weights')

    def no_download(*args):
        raise AssertionError('a local release is never downloaded')
    count = dw.resolve(REL, fetch=no_download, log=lambda *_: None)
    assert count == len(json.loads((paths.ARTIFACTS / 'manifests' / f'{REL}.json').read_text())['files']) + 1
    assert (repo.root / 'weights' / 'releases' / 'CURRENT').read_text().strip() == REL


def test_a_missing_or_changed_local_file_names_run_training(repo, monkeypatch):
    import download_weights as dw
    repo.marker(REL, folds=(0,))
    repo.whole_release(REL, folds=(0,))
    build()
    monkeypatch.setattr(dw, 'ROOT', repo.root)
    monkeypatch.setattr(dw, 'WEIGHTS', repo.root / 'weights')
    target = paths.release_dir(REL) / 'kraken_medium' / 'f0' / 'codec.json'
    target.write_text(target.read_text() + ' ')
    with pytest.raises(SystemExit, match='run_training.sh --release unit-run'):
        dw.resolve(REL, fetch=lambda *a: pytest.fail('downloaded'), log=lambda *_: None)
    target.unlink()
    with pytest.raises(SystemExit, match='missing.*run_training.sh'):
        dw.resolve(REL, verify_only=True, log=lambda *_: None)
    fragment_path = releases.fragment_file(REL, 'kraken_medium')
    fragment_path.write_text(fragment_path.read_text() + '\n')
    with pytest.raises(SystemExit, match='SHA-256 differs from the manifest'):
        dw.resolve(REL, verify_only=True, log=lambda *_: None)


def test_rebuild_keeps_verified_copies_and_removes_stale_files(repo):
    repo.marker(REL, folds=(0,))
    repo.whole_release(REL, folds=(0,))
    first = build()
    weights = paths.release_dir(REL) / 'convnext_large' / 'f0' / 'model_ema.safetensors'
    stamp = weights.stat().st_mtime_ns
    stray = paths.release_dir(REL) / 'kraken_medium' / 'f9' / 'model.safetensors'
    stray.parent.mkdir(parents=True)
    stray.write_bytes(b'stale')
    second = build()
    assert weights.stat().st_mtime_ns == stamp                     # verified copy kept, not copied again
    assert not stray.exists() and not stray.parent.exists()
    assert [f['sha256'] for f in second['files']] == [f['sha256'] for f in first['files']]


def test_bounded_training_builds_a_smoke_release_that_no_full_run_reads(repo, monkeypatch):
    import download_weights as dw
    repo.marker(REL, folds=(0,), max_steps=3, eval_limit=2)
    repo.whole_release(REL, folds=(0,), bounded=3, eval_limit=2)
    manifest = build()
    assert manifest['smoke'] is True and manifest['bounded'] == dict(max_steps=3, eval_limit=2)
    assert all(fragment(role).get('smoke') is True for role in manifest['roles'])
    assert fragment('kraken_medium')['folds']['f0']['training']['complete'] is False
    # the readers refuse it outside a bounded (--limit) run
    from models.kraken import predict as kraken
    from models.convnext import staged
    recipe, _ = kraken.load_recipe()
    with pytest.raises(releases.SmokeReleaseError, match='bounded'):
        kraken.check_weights(REL, recipe, (0,))
    assert kraken.check_weights(REL, recipe, (0,), allow_smoke=True)
    with pytest.raises(staged.ManifestError, match='smoke'):
        staged.check_config(REL, 'convnext_large', 'convnext_large/f0', allow_smoke=False)
    assert staged.check_config(REL, 'segmenter', 'segmenter/gap_f0')       # cut models: step 02 accepts them
    from models.qwen3vl import predict as qwen3vl
    with pytest.raises(SystemExit, match='bounded'):
        qwen3vl.weights_for(REL, 'qwen3vl_strip', (0,), {'base': fragment('qwen3vl_strip')['base']}, {})
    # step 01: refused outside a bounded run, verified inside one, never selected
    monkeypatch.setattr(dw, 'ROOT', repo.root)
    monkeypatch.setattr(dw, 'WEIGHTS', repo.root / 'weights')
    with pytest.raises(SystemExit, match='bounded run'):
        dw.resolve(REL, log=lambda *_: None)
    monkeypatch.setenv('ROAD_RUN_DIR', str(repo.root / 'runs' / f'{REL}-limit2'))
    dw.resolve(REL, fetch=lambda *a: pytest.fail('downloaded'), log=lambda *_: None)
    assert not (repo.root / 'weights' / 'releases' / 'CURRENT').exists()
    monkeypatch.setenv('ROAD_RUN_DIR', str(repo.root / 'runs' / 'other-limit2'))
    with pytest.raises(SystemExit, match='bounded run'):
        dw.resolve(REL, log=lambda *_: None)


def test_partial_release_serves_step_02_and_is_finished_later(repo, monkeypatch):
    import download_weights as dw
    from models.convnext import staged
    repo.marker(REL, folds=(0,))
    repo.whole_release(REL, folds=(0,))
    partial = build(roles=['segmenter', 'convnext_large'])
    assert partial['partial'] is True and list(partial['roles']) == ['convnext_large', 'segmenter']
    assert staged.check_config(REL, 'segmenter', 'segmenter/count_tall')
    from preprocessing import cuts
    assert set(cuts.release_cut_models(REL)) == set(fakes_lib_segmenter())
    monkeypatch.setattr(dw, 'ROOT', repo.root)
    monkeypatch.setattr(dw, 'WEIGHTS', repo.root / 'weights')
    with pytest.raises(SystemExit, match='not finished'):
        dw.resolve(REL, verify_only=True, log=lambda *_: None)
    full = build()
    assert full['partial'] is False and len(full['roles']) == 9


def fakes_lib_segmenter():
    from scripts.train import stages
    return stages.SEGMENTER_MODELS


# ---------------------------------------------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------------------------------------------


def test_unfinished_or_changed_endpoints_are_refused(repo):
    from scripts.train import make_release as M
    repo.marker(REL, folds=(0,))
    repo.whole_release(REL, folds=(0,))
    summary = paths.RUNS / REL / 'train' / 'qwen35_nine_f0' / 'summary.json'
    record = json.loads(summary.read_text())
    summary.write_text(json.dumps(dict(record, status='interrupted')))
    with pytest.raises(M.BuildError, match='qwen35_nine_f0 has not finished.*--from models'):
        build()
    summary.write_text(json.dumps(record))
    weights = paths.RUNS / REL / 'train' / 'kraken_medium_f0' / 'endpoints' / 'step-000050' / 'model.safetensors'
    raw = bytearray(weights.read_bytes())
    raw[-1] ^= 1
    weights.write_bytes(bytes(raw))                                   # same size, other bytes than its trainer listed
    with pytest.raises(M.BuildError, match='differs from the SHA-256 its trainer listed'):
        build()


@pytest.mark.parametrize('case', ['convnext', 'gap', 'qwen35', 'lighton', 'qwen3vl', 'kraken'])
def test_a_run_not_held_out_on_its_fold_is_refused(repo, case):
    from scripts.train import make_release as M
    repo.marker(REL, folds=(0,))
    repo.whole_release(REL, folds=(0,))
    train = paths.RUNS / REL / 'train'
    if case == 'convnext':                                            # fold 1's model offered as fold 0's
        repo.convnext(REL, 1)
        import shutil
        shutil.rmtree(train / 'convnext_large_f0')
        shutil.copytree(train / 'convnext_large_f1', train / 'convnext_large_f0')
        match = 'held out on|fold 1'
    elif case == 'gap':                                               # trained on another alignment
        path = train / 'gap_f3' / 'endpoint' / 'training.json'
        info = json.loads(path.read_text())
        info['bindings']['labels_sha256'] = '0' * 64
        path.write_text(json.dumps(info))
        match = 'gap_f3'
    elif case == 'qwen35':                                            # rows of every fold
        path = train / 'qwen35_strip_f0' / 'summary.json'
        info = json.loads(path.read_text())
        info['bindings']['rows_sha256'] = M.canonical_sha256([list(r) for r in data.train_rows()], newline=True)
        path.write_text(json.dumps(info))
        match = 'labelled rows outside fold 0'
    elif case == 'lighton':
        path = train / 'lighton_nine_f0' / 'binding.json'
        info = json.loads(path.read_text())
        info['fold'] = 1
        path.write_text(json.dumps(info))
        match = 'another run'
    elif case == 'qwen3vl':                                           # a held-out line among the training lines
        path = train / 'qwen3vl_strip_f0' / 'data_order.json'
        info = json.loads(path.read_text())
        info['examples'].insert(0, f'line:{data.fold_ids(0)[0]}')
        path.write_text(json.dumps(info))
        match = 'not the labelled rows outside fold 0'
    else:                                                             # another fold's crop bank
        repo.kraken(REL, 0, crops_file='outputs/runs/elsewhere/crops/f0.jsonl')
        match = 'crop bank'
    with pytest.raises(M.BuildError, match=match):
        build()


def test_only_releases_started_by_run_training_are_built(repo):
    from scripts.train import make_release as M, stages
    with pytest.raises(stages.StageError, match='not started by run_training.sh'):
        build()
    with pytest.raises(SystemExit, match='not started by run_training.sh'):
        M.main(['--release', 'bundle-001'])


def test_fragment_lookup_falls_back_to_the_published_fragment(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, 'ARTIFACTS', tmp_path)
    (tmp_path / 'manifests' / 'parts').mkdir(parents=True)
    (tmp_path / 'manifests' / 'parts' / 'r.json').write_text('{"release": "bundle-001", "role": "r"}')
    assert releases.fragment_file('bundle-001', 'r') == tmp_path / 'manifests' / 'parts' / 'r.json'
    assert releases.fragment_file('new', 'r') == tmp_path / 'manifests' / 'parts' / 'r.json'
    (tmp_path / 'manifests' / 'new').mkdir()
    (tmp_path / 'manifests' / 'new' / 'r.json').write_text('{"release": "new", "role": "r", "smoke": true}')
    assert releases.fragment_file('new', 'r') == tmp_path / 'manifests' / 'new' / 'r.json'
    assert releases.fragment_file(None, 'r') == tmp_path / 'manifests' / 'parts' / 'r.json'
    _, doc = releases.read_fragment('new', 'r')
    with pytest.raises(releases.SmokeReleaseError):
        releases.check_smoke(doc, allow_smoke=False)
    assert releases.check_smoke(doc, allow_smoke=True) is doc


def test_bases_only_resolves_the_public_bases_and_selects_nothing(tmp_path, monkeypatch):
    import download_weights as dw
    remote = tmp_path / 'remote'
    (remote / 'cfg').mkdir(parents=True)
    (remote / 'cfg' / 'base.bin').write_bytes(b'base')
    manifest = dict(release='pub-001', repository=dict(id='org/repo', revision='0' * 40),
                    files=[dict(path='role/f0/model.bin', bytes=1, sha256='0' * 64)],
                    upstream=[], training_bases=[dict(name='base@1', repo='org/base', revision='1' * 40,
                                                      files=[dict(path='cfg/base.bin', bytes=4,
                                                                  sha256=hashlib.sha256(b'base').hexdigest())])])
    (tmp_path / 'artifacts' / 'manifests').mkdir(parents=True)
    (tmp_path / 'artifacts' / 'manifests' / 'pub-001.json').write_text(json.dumps(manifest))
    monkeypatch.setattr(dw, 'ROOT', tmp_path)
    monkeypatch.setattr(dw, 'WEIGHTS', tmp_path / 'weights')
    served = []

    def fetch(repo, revision, name, dest):
        served.append(name)
        target = os.path.join(dest, name)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, 'wb') as f:
            f.write((remote / name).read_bytes())
        return __import__('pathlib').Path(target)
    assert dw.resolve('pub-001', fetch=fetch, log=lambda *_: None, training=True, bases_only=True) == 1
    assert served == ['cfg/base.bin'] and not (tmp_path / 'weights' / 'releases' / 'CURRENT').exists()
    assert (tmp_path / 'weights' / 'upstream' / 'base@1' / 'cfg' / 'base.bin').read_bytes() == b'base'


def test_roles_resolves_only_the_files_of_those_roles(tmp_path, monkeypatch):
    import download_weights as dw
    files = []
    for path, payload in (('a/f0/m.bin', b'aa'), ('b/f0/m.bin', b'bb')):
        target = tmp_path / 'weights' / 'releases' / 'pub-001' / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        files.append(dict(path=path, bytes=2, sha256=hashlib.sha256(payload).hexdigest(), role=path[0], fold=0))
    files[1]['sha256'] = '0' * 64                                   # role b does not verify: never looked at
    manifest = dict(release='pub-001', repository=dict(id='org/repo', revision='0' * 40), files=files,
                    upstream=[dict(name='base@1', repo='org/base', revision='1' * 40,
                                   files=[dict(path='x', bytes=1, sha256='0' * 64)])])
    (tmp_path / 'artifacts' / 'manifests').mkdir(parents=True)
    (tmp_path / 'artifacts' / 'manifests' / 'pub-001.json').write_text(json.dumps(manifest))
    monkeypatch.setattr(dw, 'ROOT', tmp_path)
    monkeypatch.setattr(dw, 'WEIGHTS', tmp_path / 'weights')
    assert dw.resolve('pub-001', fetch=lambda *a: pytest.fail('downloaded'), log=lambda *_: None, roles=['a']) == 1
    assert not (tmp_path / 'weights' / 'releases' / 'CURRENT').exists()
    with pytest.raises(SystemExit, match='no role'):
        dw.resolve('pub-001', verify_only=True, log=lambda *_: None, roles=['c'])
    with pytest.raises(SystemExit, match='release not selected'):
        dw.resolve('pub-001', verify_only=True, log=lambda *_: None, roles=['b'])


def test_safetensors_writer_matches_the_format(tmp_path):
    path = tmp_path / 'x.safetensors'
    fakes_lib.write_safetensors(path, {'w': ('F32', [1], b'\0\0\0\0')})
    size = struct.unpack('<Q', path.read_bytes()[:8])[0]
    assert json.loads(path.read_bytes()[8:8 + size]) == {'w': {'dtype': 'F32', 'shape': [1], 'data_offsets': [0, 4]}}
