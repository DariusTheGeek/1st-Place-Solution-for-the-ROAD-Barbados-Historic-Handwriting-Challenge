"""Per-row work files of the Qwen3.5 and LightOn readers survive an append cut short by a stop.

Run in the reader's own stack (the modules import torch):
    .venvs/qwen35/bin/python -m pytest tests/test_work_files.py
    .venvs/lighton/bin/python -m pytest tests/test_work_files.py
"""
import importlib
import json

import pytest

pytest.importorskip('torch')


def _module(name):
    try:
        return importlib.import_module(name)
    except ImportError as error:   # the other reader's stack
        pytest.skip(f'{name} needs its own stack: {error}')


@pytest.fixture(params=['models.qwen35.predict', 'models.lighton.predict'])
def work_file(request):
    return _module(request.param).WorkFile


def _line(row_id, text):
    return json.dumps({'binding': 'b', 'stage': 'beam', 'ID': row_id, 'result': {'text': text}},
                      ensure_ascii=False) + '\n'


def test_cut_inside_a_multibyte_character(work_file, tmp_path):
    path = tmp_path / 'f0.jsonl'
    full = _line('a', 'first') + _line('b', 'naïve ſtrange')
    path.write_bytes(full.encode('utf-8')[:-8])          # the cut splits a two-byte character
    work = work_file(path, force=False)
    assert work.get('beam', 'a', 'b') == {'text': 'first'} and work.get('beam', 'b', 'b') is None
    work.add('beam', 'b', 'b', {'text': 'again'})
    again = work_file(path, force=False)
    assert again.get('beam', 'b', 'b') == {'text': 'again'}


def test_complete_last_line_without_newline(work_file, tmp_path):
    path = tmp_path / 'f0.jsonl'
    path.write_text(_line('a', 'first') + _line('b', 'second').rstrip('\n'), encoding='utf-8')
    work = work_file(path, force=False)
    assert work.get('beam', 'b', 'b') == {'text': 'second'}
    work.add('beam', 'c', 'b', {'text': 'third'})                 # must start on a fresh line
    again = work_file(path, force=False)
    assert [again.get('beam', k, 'b') for k in 'abc'] == [{'text': 'first'}, {'text': 'second'}, {'text': 'third'}]


def test_damaged_line_in_the_middle_stops(work_file, tmp_path):
    path = tmp_path / 'f0.jsonl'
    path.write_text(_line('a', 'first') + '{"broken\n' + _line('b', 'second'), encoding='utf-8')
    with pytest.raises(ValueError, match='damaged'):
        work_file(path, force=False)


@pytest.mark.parametrize('family', ['lighton', 'qwen35'])
def test_finished_output_is_invalidated_by_image_change(family, tmp_path, monkeypatch):
    import importlib
    try:
        module = importlib.import_module(f'models.{family}.predict')
    except ImportError:
        pytest.skip(f'needs {family} environment')
    from common import paths, provenance
    from common.io import sha256, write_csv, write_json
    monkeypatch.setenv('ROAD_RUN_DIR', str(tmp_path))
    monkeypatch.setattr(paths, 'IMAGES', tmp_path / 'images')
    paths.IMAGES.mkdir()
    image = paths.IMAGES / 'a.jpg'
    image.write_bytes(b'first')
    release, role = 'bundle-001', f'{family}_strip'
    file, side = module.output_paths(release, role, 'test', 0)
    write_csv(file, ('ID', 'text'), [('a', 'result')])
    binding = dict(role=role, fold=0, part='test', recipe_sha256='recipe', weights_digest='weights', code_sha256='code')
    inputs = lambda i: module.row_input('strip', i, {})
    write_json(side, dict(binding, release=release, release_signature=provenance.release_signature(release, role),
                         status='complete', rows=1, csv_sha256=sha256(file),
                         inputs_sha256=module.canonical_hash([['a', inputs('a')]])))
    assert module.existing_satisfies(release, role, 'test', 0, ['a'], ['a'], binding, inputs)
    image.write_bytes(b'other')
    assert not module.existing_satisfies(release, role, 'test', 0, ['a'], ['a'], binding, inputs)
