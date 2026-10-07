"""GPU smoke for the LightOnOCR-2 readers: every fold of both roles, two test rows each, through the step module.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venvs/lighton/bin/python -m pytest tests/gpu/test_lighton_smoke.py -m gpu

Each case runs `python -m models.lighton.predict --limit 2` into a temporary run folder (ROAD_RUN_DIR), so the
release's own outputs are never touched. It checks the CSV (header, rows, Test.csv order), the sidecar
(smoke flag, CSV SHA-256, weights state check, input source) and exact equality with the saved reference
texts of those rows (outputs/reference/predictions/test/<role>/f<k>.csv). The nine-view role reads the
release's step-02 word cuts (outputs/runs/<release>/cuts/test.jsonl and its stamp, copied into the temporary
folder, where the shared loader re-checks the stamp and the cut-model files); every test row of the
reference was read with the windows of these cuts. Without that file the nine-view cases are skipped.
One case also checks that a work file whose last line was cut short does not block the run, that a second
run skips the verified output and that --force redoes it; the last test checks the work file's resume
rules directly. Outside the lighton stack (install/locks/lighton.lock) the module is skipped.
ROAD_RELEASE selects the release.
"""
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

torch = pytest.importorskip('torch')
READER_PACKAGES = ('torch', 'torchvision', 'transformers', 'tokenizers', 'safetensors', 'pillow', 'numpy')


def _stack_mismatch():
    """Reader packages whose installed version differs from install/locks/lighton.lock (none in that stack)."""
    from importlib.metadata import PackageNotFoundError, version
    lock = (Path(__file__).resolve().parents[2] / 'install' / 'locks' / 'lighton.lock').read_text(encoding='utf-8')
    pins = dict(re.findall(r'^([A-Za-z0-9_.-]+)==([^\s\\]+)', lock, flags=re.M))
    out = []
    for name in READER_PACKAGES:
        try:
            found = version(name)
        except PackageNotFoundError:
            found = None
        if found != pins.get(name):
            out.append(f'{name} {found} (lock {pins.get(name)})')
    return out


MISMATCH = _stack_mismatch()
pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(bool(MISMATCH), reason=f'needs the lighton stack: {", ".join(MISMATCH)}'),
              pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')]

RELEASE = os.environ.get('ROAD_RELEASE', 'bundle-001')
CASES = [(role, fold) for role in ('lighton_strip', 'lighton_nine') for fold in range(5)]


def _paths():
    from common import paths
    return paths


def _copy_cuts(role, run_dir):
    """Nine-view input: the release's step-02 cut file of the test rows and its stamp, copied into the temporary
    run folder (the reader verifies them there through the shared loader). Returns the cut file's SHA-256."""
    if role != 'lighton_nine':
        return None
    from common.io import sha256
    source = _paths().RUNS / RELEASE / 'cuts'
    if not ((source / 'test.jsonl').is_file() and (source / 'test.json').is_file()):
        pytest.skip(f"nine-view needs step 02's word cuts: bash scripts/02_cuts.sh --release {RELEASE} --gpus <id> "
                    '--rows test')
    target = run_dir / 'cuts'
    target.mkdir(parents=True, exist_ok=True)
    for name in ('test.jsonl', 'test.json'):
        shutil.copyfile(source / name, target / name)
    return sha256(target / 'test.jsonl')


def _run(role, fold, run_dir, extra=()):
    paths = _paths()
    env = {k: v for k, v in os.environ.items() if k not in ('STEP_LOG_DIR', 'STEP_ATTEMPT')}
    env.update({'ROAD_RUN_DIR': str(run_dir), 'PYTHONPATH': str(paths.ROOT), 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
                'NVIDIA_TF32_OVERRIDE': '0', 'HF_HUB_OFFLINE': '1'})
    argv = [sys.executable, '-m', 'models.lighton.predict', '--role', role, '--release', RELEASE,
            '--folds', str(fold), '--rows', 'test', '--limit', '2', *extra]
    done = subprocess.run(argv, cwd=paths.ROOT, env=env, capture_output=True, text=True, timeout=1800)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return done.stdout


def _read(path):
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def _plant_cut_short_work_file(run_dir, role, fold):
    """A work file as a killed run can leave it: one complete line (of another binding, so it must not be reused)
    and a last line cut short inside a multi-byte character."""
    path = run_dir / 'work' / role / 'test' / f'f{fold}.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    whole = json.dumps({'binding': 'not-this-run', 'stage': 'beam', 'ID': 'unrelated',
                        'result': {'text': 'planted'}}, ensure_ascii=False) + '\n'
    cut = json.dumps({'binding': 'not-this-run', 'stage': 'beam', 'ID': 'unrelated-2',
                      'result': {'text': 'planted — text'}}, ensure_ascii=False).encode('utf-8')
    path.write_bytes(whole.encode('utf-8') + cut[:cut.index('—'.encode('utf-8')) + 2])
    return path


@pytest.mark.parametrize('role,fold', CASES)
def test_two_test_rows(role, fold, tmp_path):
    paths = _paths()
    if not (paths.release_dir(RELEASE) / role / f'f{fold}').is_dir():
        pytest.skip(f'{role} f{fold} is not staged in {RELEASE}')
    cuts_sha256 = _copy_cuts(role, tmp_path)
    work = _plant_cut_short_work_file(tmp_path, role, fold) if (role, fold) == ('lighton_strip', 0) else None
    out = _run(role, fold, tmp_path)
    csv_path = tmp_path / 'predictions' / role / 'test' / f'f{fold}.csv'
    side = json.loads(csv_path.with_suffix('.json').read_text())
    header, rows = _read(csv_path)
    from common.data import test_ids
    from common.io import sha256
    assert header == ['ID', 'text']
    assert [r[0] for r in rows] == list(test_ids())[:2]
    assert all(r[1].strip() for r in rows)
    assert side['smoke'] is True and side['rows'] == 2 and side['limit'] == 2
    assert side['csv_sha256'] == sha256(csv_path)
    assert side['weights_state_checked'] is True and side['no_answer'] == []
    if role == 'lighton_nine':
        assert side['inputs']['kind'] == 'cuts' and side['inputs']['jsonl_sha256'] == cuts_sha256, side['inputs']
    else:
        assert side['inputs'] == {'kind': 'images only'}, side['inputs']
    _, reference = _read(paths.reference_predictions_file(role, 'test', fold))
    same = [r == ref for r, ref in zip(rows, reference[:2])]
    print(f'{role} f{fold}: load {side["timing"]["load_seconds"]}s, {side["timing"]["seconds_per_row"]} s/row, '
          f'peak {side["peak_gpu_memory_bytes"] / 2**30:.1f} GiB, equal to reference {same}')
    assert len(same) == 2 and all(same), (rows, reference[:2])
    if work is not None:
        assert 'dropped a last line cut short' in out and side['timing']['rows_decoded_now'] == 2, out[-2000:]
        assert not work.exists(), 'the work file stays after the part was written'
        again = _run(role, fold, tmp_path)
        assert 'verified output present' in again
        assert json.loads(csv_path.with_suffix('.json').read_text()) == side
        forced = _run(role, fold, tmp_path, ['--force'])
        assert 'verified output present' not in forced
        side2 = json.loads(csv_path.with_suffix('.json').read_text())
        assert side2['csv_sha256'] == side['csv_sha256'] and side2['finished'] >= side['finished']


def test_work_file_resume_rules(tmp_path):
    """Finished rows survive a last line cut short (also inside a multi-byte character); the file is rewritten to
    end on a complete line; a complete last line without its newline is kept; a damaged earlier line stops."""
    from models.lighton.predict import WorkFile
    path = tmp_path / 'work' / 'f0.jsonl'
    first = WorkFile(path, force=False)
    first.add('beam', 'row-1', 'binding-a', {'text': 'one £ two'})
    first.add('beam', 'row-2', 'binding-a', {'text': 'three'})
    whole = path.read_bytes()
    cut = json.dumps({'binding': 'binding-a', 'stage': 'beam', 'ID': 'row-3', 'result': {'text': 'x — y'}},
                     ensure_ascii=False).encode('utf-8')
    path.write_bytes(whole + cut[:cut.index('—'.encode('utf-8')) + 1])
    resumed = WorkFile(path, force=False)
    assert resumed.get('beam', 'row-1', 'binding-a') == {'text': 'one £ two'}
    assert resumed.get('beam', 'row-2', 'binding-a') == {'text': 'three'}
    assert resumed.get('beam', 'row-3', 'binding-a') is None
    assert path.read_bytes() == whole
    resumed.add('beam', 'row-3', 'binding-a', {'text': 'x — y'})
    assert WorkFile(path, force=False).get('beam', 'row-3', 'binding-a') == {'text': 'x — y'}
    complete = path.read_bytes()
    path.write_bytes(complete[:-1])                      # a complete last line that lacks only its newline
    kept = WorkFile(path, force=False)
    assert kept.get('beam', 'row-3', 'binding-a') == {'text': 'x — y'} and path.read_bytes() == complete
    lines = complete.split(b'\n')
    path.write_bytes(lines[0] + b'\n' + lines[1][:20] + b'\n' + b'\n'.join(lines[2:]))
    with pytest.raises(ValueError, match='line 2 is damaged'):
        WorkFile(path, force=False)
    assert WorkFile(path, force=True).done == {} and not path.exists()
