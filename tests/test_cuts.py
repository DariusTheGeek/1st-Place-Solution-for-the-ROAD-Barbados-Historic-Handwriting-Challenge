"""CPU checks for the word-cut policy, the cut-file contract and the CTC reader helpers.

Expected values come from the definitions (brute-force enumeration, small examples worked out from
the definitions), not from the implementation. Torch-dependent checks are skipped in stacks without torch.
"""
from itertools import product
import json

import numpy as np
import pytest

from preprocessing import cuts as C
from models.convnext.codec import Codec, greedy_decode


# ---------------------------------------------------------------------------------------------
# word-count posterior
# ---------------------------------------------------------------------------------------------

BLANK, SPACE, OTHER = 0, 1, 2


def brute_force_counts(masses):
    """Sum path probabilities by the number of words after CTC collapse (enumeration)."""
    out = np.zeros(len(masses) + 2)
    for path in product(range(3), repeat=len(masses)):
        p = float(np.prod([masses[t][c] for t, c in enumerate(path)]))
        words, previous = 0, None
        for c in path:
            if c == OTHER and previous != OTHER:
                words += 1
            if c != BLANK:
                previous = c
        out[words] += p
    return out


def test_count_posterior_one_hot_path():
    b, s, o = [1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]
    posterior, tail = C.count_posterior(np.array([o, o, b, s, s, b, o, o]))
    assert int(posterior.argmax()) == 2 and abs(posterior[2] - 1.0) < 1e-12 and tail < 1e-12


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_count_posterior_matches_enumeration(seed):
    rng = np.random.default_rng(seed)
    masses = rng.dirichlet(np.ones(3), size=7)
    expected = brute_force_counts(masses)
    posterior, tail = C.count_posterior(masses, max_words=10)
    assert tail < 1e-12
    np.testing.assert_allclose(posterior[:len(expected)], expected[:11], rtol=1e-12, atol=1e-15)


def test_count_posterior_truncation_renormalises():
    masses = np.array([[0.0, 0.5, 0.5]] * 8)
    posterior, tail = C.count_posterior(masses, max_words=1)
    assert tail > 0 and abs(posterior.sum() - 1.0) < 1e-12


def test_frame_class_masses_and_estimate():
    codec = Codec(tuple(' ab'))
    frames = np.full((6, 4), 1e-9)
    for t, k in enumerate([2, 0, 1, 3, 3, 0]):          # a, blank, space, b, b, blank -> "a b"
        frames[t, k] = 1.0
    log_probs = np.log(frames / frames.sum(axis=1, keepdims=True))
    masses = C.frame_class_masses(log_probs, codec.space_id)
    assert masses.shape == (6, 3) and np.allclose(masses.sum(axis=1), 1.0)
    text = greedy_decode(log_probs, codec)
    assert text == 'a b'
    count, posterior, entropy, member_counts = C.estimate_count([log_probs], [codec.space_id], [text])
    assert count == 2 and member_counts == (2,) and entropy < 1e-3 and abs(posterior.sum() - 1) < 1e-12


def test_product_of_experts_and_asymmetric_rule():
    a = np.array([0.1, 0.6, 0.3])
    np.testing.assert_allclose(C.product_of_experts([a]), a / a.sum(), rtol=1e-12)
    fused = C.product_of_experts([a, np.array([0.1, 0.3, 0.6])])
    np.testing.assert_allclose(fused, np.array([0.01, 0.18, 0.18]) / 0.37, rtol=1e-12)
    p = np.array([0.0, 0.5, 0.5])
    assert C.asymmetric_count(p, over_cost=1.0) in (1, 2)
    assert C.asymmetric_count(p, over_cost=1.5) == 1       # over-counting costs more
    assert C.asymmetric_count(np.array([0.2, 0.0, 0.8]), over_cost=1.5) == 2


# ---------------------------------------------------------------------------------------------
# peaks and boundaries
# ---------------------------------------------------------------------------------------------


def test_local_maxima_rules():
    assert C.local_maxima([0, 1, 0]) == (1,)
    assert C.local_maxima([0, 1, 1, 0]) == (1, 2)          # plateau edges both qualify
    assert C.local_maxima([1, 1, 1]) == ()                 # flat: no strict side
    assert C.local_maxima([0, 1]) == ()


def test_count_constrained_peaks_from_the_definition():
    profile = [0.0, 0.9, 0.1, 0.8, 0.0, 0.0, 0.0, 0.0, 0.7, 0.0]
    # maxima 1 (0.9), 3 (0.8), 8 (0.7); minimum distance 3 suppresses 3 (|3-1| < 3)
    assert C.count_constrained_peaks(profile, 5, minimum_gap=3) == (1, 8)
    assert C.count_constrained_peaks(profile, 1, minimum_gap=1) == (1,)
    assert C.count_constrained_peaks(profile, 2, minimum_gap=1) == (1, 3)
    assert C.count_constrained_peaks(profile, 0, minimum_gap=1) == ()
    tie = [0.0, 0.5, 0.0, 0.5, 0.0]
    assert C.count_constrained_peaks(tie, 1, minimum_gap=1) == (1,)   # ties keep the lower index


def test_place_boundaries_maps_columns_to_pixels():
    profile = np.zeros(100, dtype=np.float32)
    profile[[20, 50, 80]] = [0.9, 0.2, 0.8]
    assert C.place_boundaries(profile, 3, source_width=1000.0, min_distance=6) == [200.0, 800.0]
    assert C.place_boundaries(profile, 1, source_width=1000.0, min_distance=6) == []
    assert C.place_boundaries(profile, 9, source_width=1000.0, min_distance=6) == [200.0, 500.0, 800.0]


def test_fuse_profiles_weighted_mean_truncates():
    a = np.array([1.0, 0.0, 1.0, 5.0], dtype=np.float32)
    b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    fused = C.fuse_profiles([a, b], [1.0, 1.0])
    assert fused.dtype == np.float32 and fused.tolist() == [0.5, 0.5, 0.5]
    assert C.fuse_profiles([a, b], [3.0, 1.0]).tolist() == [0.75, 0.25, 0.75]


# ---------------------------------------------------------------------------------------------
# band
# ---------------------------------------------------------------------------------------------


def test_select_band_on_a_drawn_line():
    gray = np.full((100, 300), 250, dtype=np.uint8)
    gray[40:60, 20:280] = 20                               # a dark text line on rows 40..59
    y0, y1 = C.select_band(gray)
    assert y0 <= 40 and y1 >= 60 and y0 >= 30 and y1 <= 70
    assert 0.99 < C.band_confidence(gray, (y0, y1)) <= 1.0


def test_select_band_blank_image_is_full_height():
    gray = np.full((50, 80), 255, dtype=np.uint8)
    assert C.select_band(gray) == (0, 50)
    assert C.band_confidence(gray, (0, 50)) == 0.0


def test_scale_band():
    assert C.scale_band((10, 50), 100, 192) == (19, 96)
    assert C.scale_band((0, 1), 400, 128) == (0, 1)


def test_row_record_contract_fields():
    profile = np.array([0.0, 0.9, 0.0, 0.5, 0.0], dtype=np.float32)
    posterior = np.zeros(41)
    posterior[3] = 1.0
    record = C.row_record('X', 1200, 80, (10, 60), 0.6, profile, [210.41666, 455.04999], 3, posterior,
                          0.0, (3,), 'count_short', abstain_entropy=2.0)
    assert list(record)[:5] == ['ID', 'width', 'height', 'band_px', 'cuts']
    assert record['cuts'] == [210.4, 455.0] and record['band_px'] == [10, 60]
    assert record['word_count'] == 3 and record['abstain'] is False
    assert len(record['word_count_posterior']) == 41
    short = C.row_record('Y', 100, 50, (0, 50), 0.0, profile, [10.0], 3, posterior, 0.0, (3,), 'count_short',
                         abstain_entropy=2.0)
    assert short['abstain'] is True                        # fewer cuts than the count asks for
    json.dumps(record)


# ---------------------------------------------------------------------------------------------
# cut-file contract
# ---------------------------------------------------------------------------------------------

MODELS = {'gap_f0': {'weights_sha256': 'a' * 64, 'config_sha256': 'b' * 64}}


def _records(ids):
    return [dict(ID=i, width=100, height=40, band_px=[0, 40], cuts=[50.0]) for i in ids]


def _write(tmp_path, ids, limit=None, models=MODELS, recipe='r'):
    return C.write_cuts(tmp_path, 'test', _records(ids), dict(release='rel', limit=limit, models=models,
                                                              recipe_sha256=recipe))


def test_contract_round_trip(tmp_path):
    stamp = _write(tmp_path, ['a', 'b', 'c'])
    assert stamp['rows'] == 3 and stamp['complete']
    rows = C.load_cuts('rel', 'test', ['c', 'a'], directory=tmp_path, check_models=False)
    assert list(rows) == ['c', 'a'] and rows['a']['cuts'] == [50.0]


def test_contract_refuses_missing_or_tampered_stamp(tmp_path):
    _write(tmp_path, ['a', 'b'])
    (tmp_path / 'test.jsonl').write_text((tmp_path / 'test.jsonl').read_text().replace('50.0', '51.0'))
    with pytest.raises(C.CutsError, match='SHA-256'):
        C.load_cuts('rel', 'test', directory=tmp_path, check_models=False)
    (tmp_path / 'test.json').unlink()
    with pytest.raises(C.CutsError, match='missing'):
        C.load_cuts('rel', 'test', directory=tmp_path, check_models=False)


def test_contract_refuses_smoke_uncovered_and_foreign_models(tmp_path, monkeypatch):
    _write(tmp_path, ['a', 'b'], limit=2)
    with pytest.raises(C.CutsError, match='smoke'):
        C.load_cuts('rel', 'test', directory=tmp_path, check_models=False)
    assert C.load_cuts('rel', 'test', ['a'], directory=tmp_path, check_models=False, allow_smoke=True)
    with pytest.raises(C.CutsError, match='not in'):
        C.load_cuts('rel', 'test', ['z'], directory=tmp_path, check_models=False, allow_smoke=True)
    monkeypatch.setattr(C, 'release_cut_models', lambda release: {'gap_f0': {'weights_sha256': 'c' * 64,
                                                                             'config_sha256': 'b' * 64}})
    with pytest.raises(C.CutsError, match='other cut-model files'):
        C.load_cuts('rel', 'test', directory=tmp_path, allow_smoke=True)
    monkeypatch.setattr(C, 'release_cut_models', lambda release: MODELS)
    assert C.load_cuts('rel', 'test', directory=tmp_path, allow_smoke=True)


def test_covers_rules(tmp_path):
    _write(tmp_path, ['a', 'b', 'c'])
    assert C.covers(tmp_path, 'test', ['a', 'b'], limit=2, models=MODELS, recipe_sha256='r')
    assert C.covers(tmp_path, 'test', ['a', 'b', 'c'], limit=None, models=MODELS, recipe_sha256='r')
    assert not C.covers(tmp_path, 'test', ['a', 'd'], limit=None, models=MODELS, recipe_sha256='r')
    assert not C.covers(tmp_path, 'test', ['a'], limit=None, models={}, recipe_sha256='r')
    assert not C.covers(tmp_path, 'test', ['a'], limit=None, models=MODELS, recipe_sha256='other')
    _write(tmp_path, ['a', 'b'], limit=2)
    assert not C.covers(tmp_path, 'test', ['a', 'b'], limit=None, models=MODELS, recipe_sha256='r')
    assert C.covers(tmp_path, 'test', ['a'], limit=1, models=MODELS, recipe_sha256='r')
    assert not C.covers(tmp_path, 'oof', ['a'], limit=1, models=MODELS, recipe_sha256='r')


# ---------------------------------------------------------------------------------------------
# codec and reader helpers
# ---------------------------------------------------------------------------------------------


def test_greedy_decode_merges_repeats_and_drops_blank():
    codec = Codec(tuple(' ab'))
    eye = np.eye(4)
    frames = eye[[2, 2, 0, 2, 1, 3, 3, 0]]                # a a _ a ' ' b b _ -> "aa b"
    assert greedy_decode(np.log(frames + 1e-9), codec) == 'aa b'
    assert greedy_decode(np.log(eye[[0, 0, 0]] + 1e-9), codec) == ''
    assert codec.space_id == 1 and codec.vocabulary_size == 4
    with pytest.raises(ValueError):
        Codec(('a', 'a'))


def test_image_helpers_and_batching():
    pytest.importorskip('torch')
    from models.convnext import model as M

    assert M.resized_width(1000, 100, 128, 4480) == 1280
    assert M.resized_width(10000, 100, 128, 4480) == 4480       # squeezed to the cap, never cropped
    assert M.frame_count(1281) == 321 and M.padded_width(225, 224) == 448
    widths = [500, 100, 300, 100, 2000]
    assert M.width_batches(widths, 1000, 32) == [[1, 3, 2], [0], [4]]
    assert M.width_batches(widths, 10 ** 6, 2) == [[1, 3], [2, 0], [4]]
    gray = np.tile(np.arange(0, 250, 10, dtype=np.uint8), (20, 4))
    array, width = M.prepare_strip(gray, dict(target_height=32, width_cap=4480), band_rows=(5, 9))
    assert array.shape == (2, 32, width) and width == round(gray.shape[1] * 32 / 20)
    assert array[0].min() >= -1.0 and array[0].max() <= 1.0
    assert array[1, 5:9].min() == 1.0 and array[1, :5].max() == 0.0 and array[1, 9:].max() == 0.0
    batch = M.pad_batch([array, array[:, :, :10]], 224, band_channel=True)
    assert batch.shape == (2, 2, 32, 224)
    assert (batch[1, 0, :, 10:] == -1.0).all() and (batch[1, 1, :, 10:] == 0.0).all()


def test_reader_and_gap_finder_shapes_on_a_small_backbone():
    torch = pytest.importorskip('torch')
    pytest.importorskip('timm')
    from models.convnext.model import CtcReader
    from models.segmenter.model import GapFinder

    reader = CtcReader('convnext_atto', 5, fused_dim=16, lstm_hidden=8, count_head=True).eval()
    finder = GapFinder('convnext_atto', fused_dim=16).eval()
    with torch.inference_mode():
        log_probs = reader(torch.zeros(2, 1, 32, 448))
        gaps = finder(torch.zeros(1, 2, 32, 448))
    assert log_probs.shape == (2, 112, 5) and gaps.shape == (1, 112)
    assert torch.allclose(log_probs.exp().sum(-1), torch.ones(2, 112), atol=1e-5)
    names = set(reader.state_dict())
    assert {'project_8.weight', 'project_32.weight', 'fuse_norm.weight', 'head.weight', 'count_head.3.bias'} <= names


def test_recipes_are_consistent():
    yaml = pytest.importorskip('yaml')
    from common import paths

    seg = yaml.safe_load((paths.CONFIGS / 'recipes' / 'segmenter.yaml').read_text())
    gates = [(r.get('min_source_height'), r.get('max_source_height')) for r in seg['count_readers']]
    for height in range(1, 2000):
        served = [g for g in gates if (g[0] is None or height >= g[0]) and (g[1] is None or height <= g[1])]
        assert len(served) == 1, height
    assert [g['name'] for g in seg['gap_finders']] == [f'gap_f{k}' for k in range(5)]
    assert seg['policy']['count'] in C.COUNT_RULES
    reader = yaml.safe_load((paths.CONFIGS / 'recipes' / 'convnext_large.yaml').read_text())
    assert reader['decode'] == 'greedy' and reader['weights'].format(fold=3) == 'convnext_large/f3'


def test_tensor_digest_definition(tmp_path):
    pytest.importorskip('torch')
    safetensors_numpy = pytest.importorskip('safetensors.numpy')
    import hashlib

    from models.convnext.model import tensor_digest

    tensors = {'b.weight': np.arange(6, dtype=np.float32).reshape(2, 3), 'a': np.ones(4, dtype=np.float32)}
    path = tmp_path / 'tiny.safetensors'
    safetensors_numpy.save_file(tensors, str(path))
    lines = sorted(f'{name}\tF32\t{list(t.shape)}\t{hashlib.sha256(t.tobytes()).hexdigest()}\n'
                   for name, t in tensors.items())
    assert tensor_digest(path) == (2, hashlib.sha256(''.join(lines).encode('utf-8')).hexdigest())


# ---------------------------------------------------------------------------------------------
# steps 02, 16 and 17: rows, output identity, staged files, flags
# ---------------------------------------------------------------------------------------------


def test_step02_limit_takes_the_first_rows_of_each_fold():
    pytest.importorskip('yaml')
    from common import data
    from models.segmenter import predict as P
    from preprocessing import views

    order = [i for i, _ in data.train_rows()]
    ids = P.part_ids('oof', (0, 1, 2, 3, 4), 3)
    expected = {i for k in range(5) for i in data.fold_ids(k)[:3]}       # what the readers take per fold
    assert len(ids) == 15 and set(ids) == expected
    assert ids == [i for i in order if i in expected]                  # Train.csv order
    assert P.part_ids('oof', (2,), 4) == data.fold_ids(2)[:4]
    assert P.part_ids('test', (0,), 5) == list(data.test_ids())[:5]
    assert P.part_ids('oof', (1, 3), None) == [i for i in order if data.folds()[i] in (1, 3)]
    full = [dict(ID=i) for i in P.part_ids('oof', (0, 1, 2, 3, 4), None)]
    assert [r['ID'] for r in views.first_rows(full, 'oof', 3)] == ids  # step 03 takes the same rows


def test_step02_reuses_cut_files_only_for_the_same_code(tmp_path, monkeypatch):
    pytest.importorskip('yaml')
    from models.segmenter import predict as P

    monkeypatch.setattr(P.data, 'images_sha256', lambda ids: 'images')
    C.write_cuts(tmp_path, 'test', _records(['a', 'b']), dict(release='rel', limit=None, models=MODELS,
                                                               images_sha256='images', recipe_sha256='r', code_sha256='c1'))
    assert P.current(tmp_path, 'test', ['a'], limit=None, models=MODELS, recipe_sha256='r', code_sha256='c1')
    assert not P.current(tmp_path, 'test', ['a'], limit=None, models=MODELS, recipe_sha256='r', code_sha256='c2')
    assert not P.current(tmp_path, 'test', ['a'], limit=None, models=MODELS, recipe_sha256='x', code_sha256='c1')
    _write(tmp_path, ['a', 'b'])                                       # a stamp without a code hash
    assert not P.current(tmp_path, 'test', ['a'], limit=None, models=MODELS, recipe_sha256='r', code_sha256='c1')


@pytest.mark.parametrize('module', ['models.segmenter.predict', 'models.convnext.predict'])
def test_code_hash_covers_every_code_file(module, tmp_path, monkeypatch):
    pytest.importorskip('yaml')
    import importlib

    from common import paths

    step = importlib.import_module(module)
    assert all(path.is_file() for path in step.CODE)
    assert step.code_sha256() == step.code_sha256()
    monkeypatch.setattr(paths, 'ROOT', tmp_path)
    files = [tmp_path / 'one.py', tmp_path / 'two.py']
    files[0].write_text('a = 1\n')
    files[1].write_text('b = 2\n')
    before = step.code_sha256(files)
    files[1].write_text('b = 3\n')
    assert step.code_sha256(files) != before


def test_convnext_outputs_bind_their_code(tmp_path):
    pytest.importorskip('yaml')
    from common.io import sha256
    from models.convnext import predict as P

    csv_path, side_path = tmp_path / 'f0.csv', tmp_path / 'f0.json'
    csv_path.write_text('ID,text\na,x\nb,y\n')
    expect = dict(role='convnext_large', fold=0, release='rel', recipe_sha256='r', weights_sha256='w',
                  config_sha256='c', code_sha256=P.code_sha256())
    side_path.write_text(json.dumps(dict(expect, csv_sha256=sha256(csv_path), limit=None,
                                         ids_sha256=P.ids_digest(['a', 'b']))))
    assert P.verified(csv_path, side_path, ['a', 'b'], None, expect)
    assert P.verified(csv_path, side_path, ['a'], 1, expect)
    assert not P.verified(csv_path, side_path, ['a', 'b'], None, dict(expect, code_sha256='0' * 64))
    assert not P.verified(csv_path, side_path, ['a'], 1, dict(expect, code_sha256='0' * 64))


def _staged_release(tmp_path, monkeypatch):
    """A one-fold release folder and its manifest fragment under tmp_path (fixtures only)."""
    from common import paths
    from common.io import sha256

    releases, artifacts = tmp_path / 'releases', tmp_path / 'artifacts'
    folder = releases / 'rel' / 'convnext_large' / 'f0'
    folder.mkdir(parents=True)
    (folder / 'model_ema.safetensors').write_bytes(b'weights')
    config = dict(weights=dict(file='model_ema.safetensors', bytes=7, sha256=sha256(folder / 'model_ema.safetensors')))
    (folder / 'config.json').write_text(json.dumps(config))
    files = [dict(path=f'convnext_large/f0/{name}', bytes=(folder / name).stat().st_size, sha256=sha256(folder / name))
             for name in ('model_ema.safetensors', 'config.json')]
    (artifacts / 'manifests' / 'parts').mkdir(parents=True)
    (artifacts / 'manifests' / 'parts' / 'convnext_large.json').write_text(json.dumps(
        dict(role='convnext_large', release='rel', folds=[dict(fold=0, files=files)])))
    monkeypatch.setattr(paths, 'RELEASES', releases)
    monkeypatch.setattr(paths, 'ARTIFACTS', artifacts)
    return folder, config


def test_staged_folders_are_checked_against_the_manifest(tmp_path, monkeypatch):
    from models.convnext import staged

    folder, config = _staged_release(tmp_path, monkeypatch)
    entry, files, loaded = staged.check_config('rel', 'convnext_large', 'convnext_large/f0')
    assert entry['fold'] == 0 and set(files) == {'model_ema.safetensors', 'config.json'} and loaded == config
    staged.verify_files('rel', 'convnext_large/f0', files)
    assert staged.release_folder(folder) == ('rel', 'convnext_large/f0') and staged.release_folder(tmp_path) is None
    with pytest.raises(staged.ManifestError, match='describes release'):
        staged.check_config('other', 'convnext_large', 'convnext_large/f0')
    with pytest.raises(staged.ManifestError, match='lists no files'):
        staged.check_config('rel', 'convnext_large', 'convnext_large/f1')
    (folder / 'model_ema.safetensors').write_bytes(b'weightz')            # same size, other bytes
    with pytest.raises(staged.ManifestError, match='does not match'):
        staged.verify_files('rel', 'convnext_large/f0', files)
    (folder / 'model_ema.safetensors').unlink()
    (folder / 'model_ema.safetensors').symlink_to(folder / 'config.json')
    with pytest.raises(staged.ManifestError, match='not a regular file'):
        staged.verify_files('rel', 'convnext_large/f0', files)
    (folder / 'config.json').write_text(json.dumps(dict(config, note='changed')))
    with pytest.raises(staged.ManifestError, match='does not match'):
        staged.check_config('rel', 'convnext_large', 'convnext_large/f0')


def test_staged_release_configs_match_the_manifest():
    """The release's own staged folders pass the cheap manifest check (weight files are hashed by the steps)."""
    from common import paths
    from models.convnext import staged

    if not (paths.release_dir('bundle-001') / 'segmenter').is_dir():
        pytest.skip('bundle-001 is not staged')
    for k in range(5):
        entry, files, _ = staged.check_config('bundle-001', 'convnext_large', f'convnext_large/f{k}')
        assert entry['fold'] == k and set(files) == {'model_ema.safetensors', 'config.json'}
    for name in ('count_short', 'count_tall', 'gap_f0', 'gap_f1', 'gap_f2', 'gap_f3', 'gap_f4'):
        entry, files, _ = staged.check_config('bundle-001', 'segmenter', f'segmenter/{name}')
        assert entry['name'] == name and set(files) == {'model_ema.safetensors', 'config.json'}


@pytest.mark.parametrize('module', ['models.segmenter.predict', 'models.convnext.predict', 'models.kraken.predict'])
def test_steps_refuse_ids(module, tmp_path, capsys):
    pytest.importorskip('yaml')
    import importlib

    ids = tmp_path / 'ids.txt'
    ids.write_text('x\n')
    with pytest.raises(SystemExit) as stopped:
        importlib.import_module(module).main(['--release', 'bundle-001', '--rows', 'test', '--ids', str(ids)])
    assert stopped.value.code not in (0, None)
    assert '--ids' in f'{stopped.value.code} {capsys.readouterr().err}'


def test_alignment_loader_refuses_in_fold_or_shared_readers(tmp_path, monkeypatch):
    """Training reads only alignments whose fold readers were held out on their folds."""
    import pytest as _pytest
    from common import data
    from preprocessing import cuts as contract
    monkeypatch.setenv('ROAD_RUN_DIR', str(tmp_path / 'run'))
    membership = data.folds()
    ids = [i for f in data.FOLDS for i in data.fold_ids(f)[:2]]
    records = [dict(ID=i, width=400, height=60, band_px=[0, 60], cuts=[100.0], fold=membership[i],
                    abstain=False, cut_accepted=[True], cut_evidence=[0.9], usable=True) for i in ids]
    models = {f'f{k}': dict(weights_sha256=str(k) * 64, config_sha256='c' * 64) for k in data.FOLDS}
    base = dict(kind='alignment', release='unit', limit=None, folds=list(data.FOLDS),
                recipe_sha256=contract.align_recipe_sha256(), reader_dir=None)

    def write(stamp, rows=records):
        contract.write_cuts(contract.align_dir('unit'), 'oof', rows, stamp)

    write(dict(base, models=models, readers={f'f{k}': dict(held_out_fold=k) for k in data.FOLDS}))
    assert len(contract.load_alignment('unit')) == len(ids)
    write(dict(base, models=dict(models, f1=models['f0'])))                     # two folds, one reader
    with _pytest.raises(contract.CutsError, match='one distinct reader'):
        contract.load_alignment('unit')
    write(dict(base, models=models, readers={f'f{k}': dict(held_out_fold=(k + 1) % 5) for k in data.FOLDS}))
    with _pytest.raises(contract.CutsError, match='not held out'):
        contract.load_alignment('unit')
    moved = [dict(r, fold=(r['fold'] + 1) % 5) if n == 0 else r for n, r in enumerate(records)]
    write(dict(base, models=models), moved)                                       # a row labelled with another fold
    with _pytest.raises(contract.CutsError, match='another fold'):
        contract.load_alignment('unit')
