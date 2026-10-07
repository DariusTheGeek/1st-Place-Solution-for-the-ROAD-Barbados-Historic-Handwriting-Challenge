"""Window geometry (preprocessing/views.py): fixed expectations, edge cases and the step's file contract.

The expected windows below are fixed values for invented widths and cuts; the code must reproduce
them exactly.
"""
import json
import os
import subprocess

import pytest

from common import paths
from common.io import sha256
from preprocessing import cuts as cut_files
from preprocessing import views

FIXTURES = {
    'no_cuts': dict(width=1000, cuts=[], edges=[0, 1000],
                    balanced=[[0, 1000]] * 6, snapped=[[0, 1000]] * 6),
    'one_cut': dict(width=300, cuts=[150.0], edges=[0, 150, 300],
                    balanced=[[0, 150], [0, 150], [0, 150], [150, 300], [150, 300], [150, 300]],
                    snapped=[[0, 150], [0, 150], [0, 300], [0, 300], [150, 300], [150, 300]]),
    'left_cuts': dict(width=1386, cuts=[50.0, 140.0, 290.0], edges=[0, 50, 140, 290, 1386],
                      balanced=[[0, 50], [0, 140], [0, 290], [50, 290], [140, 290], [290, 1386]],
                      snapped=[[0, 1386], [140, 1386], [290, 1386], [290, 1386], [290, 1386], [290, 1386]]),
    'regular': dict(width=1200, cuts=[100.4, 230.5, 360.5, 500.0, 610.2, 777.7, 900.1, 1050.9],
                    edges=[0, 100, 230, 360, 500, 610, 778, 900, 1051, 1200],
                    balanced=[[0, 360], [230, 500], [360, 610], [500, 900], [778, 1051], [900, 1200]],
                    snapped=[[0, 360], [100, 500], [360, 778], [500, 900], [610, 1051], [900, 1200]]),
    'many': dict(width=4000,
                 cuts=[154.6, 190.9, 236.4, 242.8, 255.5, 283.7, 294.0, 366.9, 475.0, 499.0, 580.6, 606.9, 726.1,
                       826.8, 895.7, 1160.5, 1235.8, 1258.4, 1297.1, 1464.1, 1490.9, 1587.8, 1698.8, 1711.1,
                       1735.2, 2029.7, 2143.2, 2190.5, 2307.6, 2325.6, 2341.4, 2508.5, 2554.3, 2602.2, 2719.8,
                       3261.3, 3304.1, 3430.3, 3786.4, 3900.3],
                 edges=[0, 155, 191, 236, 243, 256, 284, 294, 367, 475, 499, 581, 607, 726, 827, 896, 1160, 1236,
                        1258, 1297, 1464, 1491, 1588, 1699, 1711, 1735, 2030, 2143, 2190, 2308, 2326, 2341, 2508,
                        2554, 2602, 2720, 3261, 3304, 3430, 3786, 3900, 4000],
                 balanced=[[0, 896], [581, 1464], [1160, 2030], [1735, 2720], [2341, 3430], [3261, 4000]],
                 snapped=[[0, 1160], [607, 1588], [1160, 2190], [1735, 3261], [2341, 3430], [2720, 4000]]),
    'halves': dict(width=900, cuts=[100.5, 101.5, 450.5, 700.5], edges=[0, 100, 102, 450, 700, 900],
                   balanced=[[0, 100], [0, 102], [100, 450], [102, 450], [450, 700], [700, 900]],
                   snapped=[[0, 450], [102, 450], [102, 700], [102, 700], [450, 900], [450, 900]]),
}


@pytest.mark.parametrize('name', sorted(FIXTURES))
def test_reference_windows(name):
    f = FIXTURES[name]
    edges, dropped = views.edges_from_cuts(f['width'], f['cuts'])
    assert (edges, dropped) == (f['edges'], 0)
    assert views.balanced_windows(f['width'], edges) == f['balanced']
    assert views.snapped_windows(f['width'], edges) == f['snapped']


def test_round_half_to_even():
    edges, _ = views.edges_from_cuts(900, [100.5, 101.5, 450.5, 700.5])
    assert edges == [0, 100, 102, 450, 700, 900]


def test_image_edges_and_duplicates_are_dropped():
    edges, dropped = views.edges_from_cuts(1000, [0.3, 10.2, 10.4, 999.8])
    assert (edges, dropped) == ([0, 10, 1000], 3)
    windows = views.balanced_windows(1000, edges)
    views.check_coverage(windows, 1000)
    assert len(windows) == 6


def test_no_cuts_use_the_whole_line():
    record = views.row_views(dict(ID='x', width=640, height=50, cuts=[]))
    assert record['windows'] == [[0, 640]] * 6 and record['edges'] == [0, 640]


@pytest.mark.parametrize('count', [0, 1, 2, 5, 13, 60])
def test_window_properties(count):
    width = 3000
    cuts = [round((i + 1) * width / (count + 1) + (7 if i % 2 else -5), 1) for i in range(count)]
    edges, dropped = views.edges_from_cuts(width, cuts)
    assert dropped == 0
    windows = views.balanced_windows(width, edges)
    assert len(windows) == 6
    assert windows[0][0] == 0 and windows[-1][1] == width
    assert all(left in edges and right in edges for left, right in windows)
    assert all(a[1] >= b[0] and a[0] <= b[0] and a[1] <= b[1] for a, b in zip(windows, windows[1:]))


def test_invalid_edges_rejected():
    with pytest.raises(ValueError):
        views.balanced_windows(100, [0, 50, 50, 100])
    with pytest.raises(ValueError):
        views.balanced_windows(100, [0, 50, 90])


def _cut_records():
    return [dict(ID=f'row{i}', width=1000 + 100 * i, height=60 + i, band_px=[0, 60],
                 cuts=[round(150.0 + 97.3 * j + i, 1) for j in range(6)]) for i in range(5)]


# The cut-model files a cut stamp must name: placeholders for the files staged with a release.
UNIT_MODELS = {'gap_f0': {'weights_sha256': 'a' * 64, 'config_sha256': 'b' * 64}}
UNIT_STAMP = {'models': UNIT_MODELS}


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    monkeypatch.setenv('ROAD_RUN_DIR', str(tmp_path / 'run'))
    monkeypatch.setattr(cut_files, 'release_cut_models', lambda release: UNIT_MODELS)
    return paths.run_dir('unit')


def test_build_skips_verified_and_force_rebuilds(run_dir):
    cut_files.write_cuts(cut_files.cuts_dir('unit'), 'test', _cut_records(), UNIT_STAMP)
    stamp, built = views.build('unit', 'test')
    assert built and stamp['rows'] == 5 and stamp['method'] == 'balanced6' and stamp['limit'] is None
    path = run_dir / 'views' / 'test.jsonl'
    first = sha256(path)
    _, built = views.build('unit', 'test')
    assert not built and sha256(path) == first
    _, built = views.build('unit', 'test', force=True)
    assert built and sha256(path) == first
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r['ID'] for r in rows] == [f'row{i}' for i in range(5)]
    assert all(len(r['windows']) == 6 for r in rows)


def test_changed_cuts_rebuild(run_dir):
    records = _cut_records()
    cut_files.write_cuts(cut_files.cuts_dir('unit'), 'test', records, UNIT_STAMP)
    views.build('unit', 'test')
    records[0]['cuts'] = [300.0, 600.0]
    cut_files.write_cuts(cut_files.cuts_dir('unit'), 'test', records, UNIT_STAMP)
    stamp, built = views.build('unit', 'test')
    assert built
    _, loaded = views.load_views('unit', 'test')
    assert loaded['row0']['edges'] == [0, 300, 600, 1000]


def test_tampered_views_rejected(run_dir):
    cut_files.write_cuts(cut_files.cuts_dir('unit'), 'test', _cut_records(), UNIT_STAMP)
    views.build('unit', 'test')
    path = run_dir / 'views' / 'test.jsonl'
    path.write_text(path.read_text().replace('"row1"', '"rowX"'))
    with pytest.raises(views.ViewsError):
        views.load_views('unit', 'test')
    _, built = views.build('unit', 'test')
    assert built
    views.load_views('unit', 'test')


def test_missing_cut_stamp_refused(run_dir):
    directory = cut_files.cuts_dir('unit')
    directory.mkdir(parents=True)
    (directory / 'test.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in _cut_records()))
    with pytest.raises(ValueError):
        views.build('unit', 'test')


def test_limit_is_a_smoke_file(run_dir):
    cut_files.write_cuts(cut_files.cuts_dir('unit'), 'test', _cut_records(), UNIT_STAMP)
    stamp, _ = views.build('unit', 'test', limit=2)
    assert stamp['rows'] == 2 and stamp['limit'] == 2
    with pytest.raises(views.ViewsError):
        views.load_views('unit', 'test')
    _, rows = views.load_views('unit', 'test', allow_smoke=True)
    assert list(rows) == ['row0', 'row1']
    _, built = views.build('unit', 'test')
    assert built


def test_cuts_from_other_models_refused(run_dir):
    cut_files.write_cuts(cut_files.cuts_dir('unit'), 'test', _cut_records(), {'models': {'other': {}}})
    with pytest.raises(views.ViewsError, match='staged'):
        views.build('unit', 'test')


def test_views_from_older_cuts_refused(run_dir):
    records = _cut_records()
    cut_files.write_cuts(cut_files.cuts_dir('unit'), 'test', records, UNIT_STAMP)
    views.build('unit', 'test')
    records[0]['cuts'] = records[0]['cuts'][:-1]
    cut_files.write_cuts(cut_files.cuts_dir('unit'), 'test', records, UNIT_STAMP)
    with pytest.raises(views.ViewsError, match='current cuts'):
        views.load_views('unit', 'test')


def test_step_script_takes_no_other_cut_source(tmp_path):
    """Step 03 reads only step 02's stamped cut file: a cut file without the release's cut models is refused."""
    if not (paths.ROOT / '.venvs' / 'core' / 'bin' / 'python').exists():
        pytest.skip('core environment not installed')
    env = dict(os.environ, ROAD_RUN_DIR=str(tmp_path / 'run'))
    cut_files.write_cuts(tmp_path / 'run' / 'cuts', 'test', _cut_records(), UNIT_STAMP)
    cmd = ['bash', str(paths.ROOT / 'scripts' / '03_views.sh'), '--release', 'unit', '--rows', 'test']
    refused = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert refused.returncode != 0 and 'not made by the cut models staged' in refused.stdout + refused.stderr
    assert not (tmp_path / 'run' / 'views' / 'test.jsonl').exists()


def test_limit_takes_the_first_rows_of_each_fold():
    from common import data
    membership = data.folds()
    records = [dict(ID=k) for k, _ in data.train_rows()]
    picked = views.first_rows(records, 'oof', 3)
    assert [r['ID'] for r in picked] == [r['ID'] for r in records if r['ID'] in
                                         {i for f in data.FOLDS for i in data.fold_ids(f)[:3]}]
    assert sorted(membership[r['ID']] for r in picked) == sorted(list(data.FOLDS) * 3)
    assert views.first_rows(records, 'test', 3) == records[:3]


def test_edited_views_file_refused(run_dir):
    cut_files.write_cuts(cut_files.cuts_dir('unit'), 'test', _cut_records(), UNIT_STAMP)
    stamp, _ = views.build('unit', 'test')
    path = views.views_dir('unit') / 'test.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[1]['windows'][0] = [0, rows[1]['windows'][0][1] + 1]          # one window moved by hand
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    stamp_path = views.views_dir('unit') / 'test.json'
    fixed = json.loads(stamp_path.read_text())
    fixed['jsonl_sha256'] = sha256(path)                                  # and its stamp made to match
    stamp_path.write_text(json.dumps(fixed))
    with pytest.raises(views.ViewsError, match='differs from the windows'):
        views.load_views('unit', 'test')
