"""GPU smoke for the Qwen3.5-9B readers: every fold of both roles, two test rows each, through the step module.

    flock -w 14400 outputs/runs/.gpu0.lock env CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. PYTHONHASHSEED=20260811 \
        OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 .venvs/qwen35/bin/python -m pytest tests/gpu/test_qwen35_smoke.py -m gpu

Each case runs `python -m models.qwen35.predict --limit 2` into a temporary run folder (ROAD_RUN_DIR), so the
release's own outputs are never touched. It checks the CSV (header, rows in Test.csv order), the sidecar (smoke
flag, CSV SHA-256, reader-code hash, no "no answer" rows, load time, peak GPU memory) and that both texts equal the
saved reference texts of those rows (outputs/reference/predictions/test/<role>/f<k>.csv). The nine-view role gets
its windows exactly as a pipeline run does: the release's stamped step-02 cut file (outputs/runs/<release>/cuts/
test.jsonl + test.json) is copied into the temporary run folder and step 03's code (preprocessing.views.build)
builds views/test.jsonl from it; without that cut file the nine-view cases are skipped. test_reuse_needs_same_code
checks that a saved output and finished work rows are reused only by the same reader code, and that --force redoes
the output with identical bytes. ROAD_RELEASE selects the release.
"""
import contextlib
import csv
import json
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')]

RELEASE = os.environ.get('ROAD_RELEASE', 'bundle-001')
CASES = [(role, fold) for role in ('qwen35_strip', 'qwen35_nine') for fold in range(5)]
ENV = {'PYTHONHASHSEED': '20260811', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'OMP_NUM_THREADS': '1',
       'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1', 'NVIDIA_TF32_OVERRIDE': '0',
       'TOKENIZERS_PARALLELISM': 'false', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}


def _paths():
    from common import paths
    return paths


@contextlib.contextmanager
def _run_dir(path):
    """ROAD_RUN_DIR for shared code called inside this process."""
    previous = os.environ.get('ROAD_RUN_DIR')
    os.environ['ROAD_RUN_DIR'] = str(path)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop('ROAD_RUN_DIR', None)
        else:
            os.environ['ROAD_RUN_DIR'] = previous


@pytest.fixture(scope='module')
def windows_test(tmp_path_factory):
    """A run folder holding the release's step-02 cut file of the test rows and the views step 03 builds from it."""
    source = _paths().RUNS / RELEASE / 'cuts'
    if not ((source / 'test.jsonl').is_file() and (source / 'test.json').is_file()):
        pytest.skip(f'nine-view needs the step-02 cut file of {RELEASE} (outputs/runs/{RELEASE}/cuts/test.jsonl '
                    '+ test.json): run scripts/02_cuts.sh')
    folder = tmp_path_factory.mktemp('windows')
    (folder / 'cuts').mkdir()
    for name in ('test.jsonl', 'test.json'):
        shutil.copyfile(source / name, folder / 'cuts' / name)
    from common.data import test_ids
    from preprocessing import views
    with _run_dir(folder):
        stamp, built = views.build(RELEASE, 'test')
        records = views.load_views(RELEASE, 'test', list(test_ids()))[1]   # the reader's own check
    assert built and stamp['rows'] == len(records) == len(test_ids()) and stamp['limit'] is None
    return folder


def _add_windows(windows, run_dir):
    for name in ('cuts', 'views'):
        shutil.copytree(windows / name, run_dir / name)


def _run(role, fold, run_dir, extra=()):
    paths = _paths()
    env = {**os.environ, **ENV, 'ROAD_RUN_DIR': str(run_dir), 'PYTHONPATH': str(paths.ROOT)}
    argv = [sys.executable, '-m', 'models.qwen35.predict', '--role', role, '--release', RELEASE,
            '--folds', str(fold), '--rows', 'test', '--limit', '2', *extra]
    done = subprocess.run(argv, cwd=paths.ROOT, env=env, capture_output=True, text=True, timeout=3600)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return done.stdout


def _read(path):
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


@pytest.mark.parametrize('role,fold', CASES)
def test_two_test_rows(role, fold, tmp_path, request):
    paths = _paths()
    if not (paths.release_dir(RELEASE) / role / f'f{fold}').is_dir():
        pytest.skip(f'{role} f{fold} is not staged in {RELEASE}')
    if role == 'qwen35_nine':
        _add_windows(request.getfixturevalue('windows_test'), tmp_path)
    _run(role, fold, tmp_path)
    csv_path = tmp_path / 'predictions' / role / 'test' / f'f{fold}.csv'
    side = json.loads(csv_path.with_suffix('.json').read_text())
    header, rows = _read(csv_path)
    from common.data import test_ids
    from common.io import read_csv, sha256
    from models.qwen35 import predict
    assert header == ['ID', 'text']
    assert [r[0] for r in rows] == list(test_ids())[:2]
    assert all(isinstance(r[1], str) for r in rows)
    assert side['role'] == role and side['fold'] == fold and side['part'] == 'test' and side['rows'] == 2
    assert side['smoke'] is True and side['status'] == 'complete' and side['no_answer'] == []
    assert side['development'] is False and side['code_sha256'] == predict.code_sha256()
    assert side['csv_sha256'] == sha256(csv_path)
    assert side['adapter_state_sha256'] and side['timing']['load_seconds'] > 0
    assert side['peak_gpu_memory_bytes'] > 0 and side['decode']['unresolved_cap_rows'] == []
    if role == 'qwen35_nine':
        assert side['inputs']['kind'] == 'views'
        assert side['inputs']['sha256'] == sha256(tmp_path / 'views' / 'test.jsonl')
    reference = {r['ID']: r['text'] for r in read_csv(paths.reference_predictions_file(role, 'test', fold))}
    same = sum(text == reference[i] for i, text in rows)
    print(f'{role} f{fold}: {same}/2 rows equal the reference; load {side["timing"]["load_seconds"]} s, '
          f'{side["timing"]["seconds_per_row"]} s/row, peak {side["peak_gpu_memory_bytes"] / 2 ** 30:.1f} GiB')
    assert same == 2, (rows, [reference[i] for i, _ in rows])


def _work_rows(path, job, texts, code):
    """Finished beam rows for the work file, bound as models.qwen35.predict binds them (with `code` as the
    reader-code hash)."""
    job.code_hash = code
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for row_id, text in texts.items():
            result = {'text': text, 'raw': text, 'token_ids': [], 'generated_tokens': 1, 'sum_logprob': 0.0,
                      'mean_logprob': 0.0, 'capped': False, 'guard_changed': False, 'needs_fallback': False,
                      'num_beams': 4, 'seconds': 0.0}
            f.write(json.dumps({'binding': job.row_binding(row_id), 'stage': 'beam', 'ID': row_id,
                                'result': result}) + '\n')


def test_reuse_needs_same_code(tmp_path):
    role, fold = 'qwen35_strip', 0
    if not (_paths().release_dir(RELEASE) / role / f'f{fold}').is_dir():
        pytest.skip(f'{role} f{fold} is not staged in {RELEASE}')
    from common.data import test_ids
    from models.qwen35 import predict
    code = predict.code_sha256()
    csv_path = tmp_path / 'predictions' / role / 'test' / f'f{fold}.csv'
    side_path = csv_path.with_suffix('.json')
    _run(role, fold, tmp_path)
    first, side = csv_path.read_bytes(), json.loads(side_path.read_text())
    assert side['code_sha256'] == code
    out = _run(role, fold, tmp_path)
    assert 'verified output present' in out and 'skipped' in out

    # an output written by other reader code is decoded again
    side_path.write_text(json.dumps({**side, 'code_sha256': '0' * 64}))
    out = _run(role, fold, tmp_path)
    assert '2 decoded now, 0 reused' in out and csv_path.read_bytes() == first

    # finished work rows are reused only when they were made by the same reader code
    args = SimpleNamespace(role=role, release=RELEASE, wanted=None, limit=2)
    job = predict.Job(args, side['recipe_sha256'], side['weights_digest'], code, fold, 'test', 'strip', smoke_ok=True)
    work = predict.work_dir(RELEASE, role, 'test', output_dir=tmp_path) / f'f{fold}.jsonl'
    texts = {i: f'row {n} from the work file' for n, i in enumerate(list(test_ids())[:2])}
    csv_path.unlink()
    side_path.unlink()
    _work_rows(work, job, texts, '0' * 64)      # rows finished by other reader code: decoded again
    out = _run(role, fold, tmp_path)
    assert '2 decoded now, 0 reused' in out, out[-2000:]
    assert csv_path.read_bytes() == first and not work.exists()
    csv_path.unlink()
    side_path.unlink()
    _work_rows(work, job, texts, code)          # rows finished by this reader code: reused
    out = _run(role, fold, tmp_path)
    assert '0 decoded now, 2 reused' in out, out[-2000:]
    assert [r[1] for r in _read(csv_path)[1]] == list(texts.values()) and not work.exists()

    out = _run(role, fold, tmp_path, ['--force'])
    assert '2 decoded now' in out
    assert csv_path.read_bytes() == first
