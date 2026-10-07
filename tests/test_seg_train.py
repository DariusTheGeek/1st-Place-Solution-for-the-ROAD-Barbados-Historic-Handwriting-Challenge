"""CPU checks for the shared training loop (models/convnext/train.py) and the cut-model tasks.

Small timm networks without starting weights run on generated fixture images, so the loop's
contracts can be tested exactly on a CPU: a run stopped and resumed equals an uninterrupted run
bit for bit (weights, EMA, optimizer, data order, losses), checkpoints that do not verify are
skipped, endpoints reload with identical outputs, and the gap-finder targets follow their definition.
"""
import json

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('timm')
pytest.importorskip('cv2')

from common import paths  # noqa: E402
from models.convnext import train as T  # noqa: E402
from models.convnext.codec import Codec  # noqa: E402
from models.segmenter import train as S  # noqa: E402

LOOP = dict(seed=3, epochs=4, base_lr=0.001, backbone_lr_scale=0.1, weight_decay=0.0001,
            warmup_rule='max(50, total_steps // 20)', ema_decay=0.9, grad_clip_norm=5.0, width_budget=1200,
            max_batch=4, batch_quantum=4, bf16=False, checkpoint_every=2, keep_checkpoints=2,
            divergence_abort=dict(after_epoch=5, ratio=1.5))
TINY_READER = dict(backbone='convnext_atto', in_chans=1, out_indices=[1, 3], fused_dim=16, lstm_hidden=8,
                   lstm_layers=2, lstm_dropout=0.1, count_head=True, count_classes=41)
GEOMETRY = dict(target_height=32, width_cap=512, width_multiple=224)
AUGMENT = dict(first_epoch_unaugmented=False, stretch=dict(probability=1.0, minimum=0.94, maximum=1.06),
               contrast=dict(probability=1.0, minimum=0.85, maximum=1.15),
               brightness=dict(probability=1.0, minimum=0.88, maximum=1.12),
               gaussian_noise_std=dict(probability=1.0, maximum=4.0))


@pytest.fixture
def images(tmp_path, monkeypatch):
    """Ten generated grayscale strips (fixtures only) served in place of data/images."""
    from PIL import Image

    rng = np.random.default_rng(0)
    folder = tmp_path / 'images'
    folder.mkdir()
    ids = [f'img{n:02d}' for n in range(10)]
    for n, row_id in enumerate(ids):
        array = rng.integers(150, 255, size=(40, 120 + 30 * n), dtype=np.uint8)
        array[15:25, 10:-10] = rng.integers(0, 80, size=(10, array.shape[1] - 20))
        Image.fromarray(array).save(folder / f'{row_id}.jpg', quality=95)
    monkeypatch.setattr(paths, 'image_path', lambda row_id: folder / f'{row_id}.jpg')
    return ids


def reader_task(ids):
    texts = ['ab ba', 'a b', 'ba a b', 'b', 'ab', 'a ab b', 'ba', 'b a', 'aa b', 'ab b']
    rows = list(zip(ids[:8], texts[:8]))
    validation = list(zip(ids[8:], texts[8:]))
    return T.ReaderTask(rows=rows, validation=validation, codec=Codec(tuple(' ab')), architecture=TINY_READER,
                        geometry=GEOMETRY, augmentation=AUGMENT, seed=3, base_file=None, count_loss_weight=1.0,
                        infinite_row_fraction_max=1.0, workers=2)


def run(task, folder, end_step, resume=False):
    settings = T.LoopSettings.from_recipe(LOOP)
    return T.run_training(task, settings, folder, bindings=dict(name='tiny', **task.identity()), end_step=end_step,
                          resume=resume, device='cpu')


def tensors(path):
    from safetensors.torch import load_file

    return load_file(str(path))


def same_tensors(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_plan_and_schedule_helpers():
    widths = [100, 300, 200, 100, 500, 50, 400]
    batches = T.build_width_batches(widths, 900, 4)
    assert sorted(i for b in batches for i in b) == list(range(len(widths)))
    assert all(max(widths[i] for i in b) * len(b) <= 900 or len(b) == 1 for b in batches)
    a, digest_a = T.plan_epoch(widths, seed=1, epoch=0, width_budget=900, max_batch=4)
    b, digest_b = T.plan_epoch(widths, seed=1, epoch=0, width_budget=900, max_batch=4)
    c, digest_c = T.plan_epoch(widths, seed=1, epoch=1, width_budget=900, max_batch=4)
    assert a == b and digest_a == digest_b and sorted(map(tuple, a)) == sorted(map(tuple, c))
    assert T.warmup_steps(4110, 'max(50, total_steps // 20)') == 205
    assert T.cosine_lr(0, 100, 1.0, 10) == pytest.approx(0.1) and T.cosine_lr(9, 100, 1.0, 10) == 1.0
    assert T.cosine_lr(100, 100, 1.0, 10) == pytest.approx(0.0, abs=1e-12)
    assert T.deterministic_key(1, 'a', 2) == T.deterministic_key('1', 'a', '2')


def test_augmentation_is_keyed_and_bounded():
    strip = np.full((32, 100), 200, dtype=np.uint8)
    a = T.augment_strip(strip, seed=1, row_id='x', epoch=2, recipe=AUGMENT)
    b = T.augment_strip(strip, seed=1, row_id='x', epoch=2, recipe=AUGMENT)
    c = T.augment_strip(strip, seed=1, row_id='x', epoch=3, recipe=AUGMENT)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert a.dtype == np.uint8 and a.shape[0] == 32 and 94 <= a.shape[1] <= 106
    assert np.array_equal(T.augment_strip(strip, seed=1, row_id='x', epoch=0,
                                          recipe=dict(AUGMENT, first_epoch_unaugmented=True)), strip)
    with pytest.raises(ValueError):
        T.augment_strip(strip, seed=1, row_id='x', epoch=1, recipe=dict(AUGMENT, shear_degrees={'probability': 1}))


def test_stop_and_resume_equal_an_uninterrupted_run(images, tmp_path):
    whole = run(reader_task(images), tmp_path / 'whole', 5)
    first = run(reader_task(images), tmp_path / 'split', 3)
    assert first['status'] == 'stopped' and first['step'] == 3 and first['health']['parameters_changed']
    (tmp_path / 'split' / 'checkpoint-4').mkdir()                 # a checkpoint without ready.json
    with pytest.raises(SystemExit):
        run(reader_task(images), tmp_path / 'split', 5, resume=False)   # refuses to mix runs
    second = run(reader_task(images), tmp_path / 'split', 5, resume=True)
    assert second['resumed']['step'] == 3 and second['resumed']['rejected_newer'][0]['checkpoint'] == 'checkpoint-4'
    assert all(second['resumed']['rng_checks'].values())
    a, b = tmp_path / 'whole' / 'checkpoint-5', tmp_path / 'split' / 'checkpoint-5'
    assert same_tensors(tensors(a / 'model_raw.safetensors'), tensors(b / 'model_raw.safetensors'))
    assert same_tensors(tensors(a / 'model_ema.safetensors'), tensors(b / 'model_ema.safetensors'))
    oa = torch.load(a / 'optimizer.pt', weights_only=True)
    ob = torch.load(b / 'optimizer.pt', weights_only=True)
    assert all(torch.equal(oa['state'][k][n], ob['state'][k][n]) for k in oa['state'] for n in ('exp_avg', 'exp_avg_sq'))
    sa, sb = json.loads((a / 'trainer_state.json').read_text()), json.loads((b / 'trainer_state.json').read_text())
    assert sa == sb
    ta = [json.loads(x) for x in (tmp_path / 'whole' / 'telemetry.jsonl').read_text().splitlines()]
    tb = [json.loads(x) for x in (tmp_path / 'split' / 'telemetry.jsonl').read_text().splitlines()]
    assert [(r['step'], r['batch_sha256'], r['loss']) for r in ta] == [(r['step'], r['batch_sha256'], r['loss']) for r in tb]
    assert second['endpoint']['reload_identical'] and whole['endpoint']['sha256'] == second['endpoint']['sha256']
    assert sorted(p.name for p in (tmp_path / 'split').glob('checkpoint-*')) == ['checkpoint-4', 'checkpoint-5']


def test_sigterm_saves_completed_update_and_resume_is_identical(images, tmp_path):
    import os
    import signal
    whole = run(reader_task(images), tmp_path / 'whole', 3)
    task = reader_task(images)
    loss = task.loss
    signalled = False

    def request_during_update(model, batch):
        nonlocal signalled
        result = loss(model, batch)
        if not signalled:
            signalled = True
            os.kill(os.getpid(), signal.SIGTERM)
        return result

    task.loss = request_during_update
    stopped = run(task, tmp_path / 'split', 3)
    assert stopped['status'] == 'interrupted' and stopped['step'] == 1
    assert (tmp_path / 'split/checkpoint-1/ready.json').is_file()
    assert not (tmp_path / 'split/endpoint').exists()
    resumed = run(reader_task(images), tmp_path / 'split', 3, resume=True)
    assert resumed['endpoint']['sha256'] == whole['endpoint']['sha256']
    for name in ('model_raw.safetensors', 'model_ema.safetensors'):
        assert same_tensors(tensors(tmp_path / 'whole/checkpoint-3' / name),
                            tensors(tmp_path / 'split/checkpoint-3' / name))


def test_complete_run_reports_diagnostics_and_endpoint_loads(images, tmp_path):
    from models.convnext.model import load_reader

    task = reader_task(images)
    total = len(T.plan_epoch(task.widths(), seed=3, epoch=0, width_budget=1200, max_batch=4)[0]) * LOOP['epochs']
    summary = run(task, tmp_path / 'full', total)
    assert summary['status'] == 'complete' and summary['step'] == total
    assert set(summary['diagnostics']) >= {'cer', 'wer', 'rows', 'head_word_count_exact'}
    reader = load_reader(tmp_path / 'full' / 'endpoint', 'cpu')
    assert reader.codec.symbols == (' ', 'a', 'b') and reader.weights_sha256 == summary['endpoint']['sha256']


def test_gap_finder_task_targets_and_steps(images, tmp_path):
    expected = S.bump_target(40, [10.0, 26.0], 1.5)
    columns = np.arange(10, dtype=np.float32)
    from_definition = np.maximum(np.exp(-0.5 * ((columns - 2.5) / 1.5) ** 2),
                                 np.exp(-0.5 * ((columns - 6.5) / 1.5) ** 2))
    assert np.allclose(expected, from_definition) and expected.dtype == np.float32
    records = [dict(ID=row_id, width=120 + 30 * n, height=40, band_px=[12, 28],
                    boundaries=[40.0 + 30 * n, 80.0 + 30 * n]) for n, row_id in enumerate(images)]
    task = S.GapFinderTask(rows=records[:8], validation=records[8:],
                           architecture=dict(backbone='convnext_atto', in_chans=2, out_indices=[1, 3], fused_dim=16),
                           geometry=dict(target_height=32, width_cap=512, width_multiple=224),
                           augmentation=dict(per_epoch=False, contrast=0.15, brightness=0.12, noise_std=4.0,
                                             band_jitter_fraction=0.15),
                           sigma_columns=1.5, pos_weight=8.0, seed=5, base_file=None, label_sha256='x', workers=2)
    image, target = task.sample(records[0], augment=False)
    assert image.shape[0] == 2 and set(np.unique(image[1])) == {0.0, 1.0} and target.shape[0] == -(-image.shape[2] // 4)
    a, _ = task.sample(records[0], augment=True, epoch=1)
    b, _ = task.sample(records[0], augment=True, epoch=2)
    assert np.array_equal(a, b)                       # per_epoch false: the same draw every epoch
    summary = run(task, tmp_path / 'gap', 2)
    assert summary['health']['parameters_changed'] and summary['endpoint']['reload_identical']
    rows = [json.loads(x) for x in (tmp_path / 'gap' / 'telemetry.jsonl').read_text().splitlines()]
    assert all(np.isfinite(r['loss']) for r in rows)
    metrics = S.pool_spans([S.evaluate_spans([(0, 10), (10, 20)], [(0, 10), (10, 20)])])
    assert metrics['span_f1'] == 1.0 and metrics['boundary_mae'] == 0.0


def test_gap_finder_diagnostics_and_force_keeps_old_folder(images, tmp_path):
    records = [dict(ID=row_id, width=120 + 30 * n, height=40, band_px=[12, 28],
                    boundaries=[40.0 + 30 * n, 80.0 + 30 * n]) for n, row_id in enumerate(images)]
    task = S.GapFinderTask(rows=records[:8], validation=records[8:],
                           architecture=dict(backbone='convnext_atto', in_chans=2, out_indices=[1, 3], fused_dim=16),
                           geometry=dict(target_height=32, width_cap=512, width_multiple=224),
                           augmentation=dict(per_epoch=False, contrast=0.15, brightness=0.12, noise_std=4.0,
                                             band_jitter_fraction=0.15),
                           sigma_columns=1.5, pos_weight=8.0, seed=5, base_file=None, label_sha256='x', workers=2)
    model = task.build_model('cpu').eval()
    metrics = task.diagnostics(model, 'cpu')
    assert metrics['rows'] == 2 and 0.0 <= metrics['span_f1'] <= 1.0 and metrics['threshold'] == 0.5
    task.close()
    folder = tmp_path / 'run' / 'gap_f0'
    (folder / 'checkpoint-2').mkdir(parents=True)
    with pytest.raises(SystemExit):
        T.prepare_run_dir(folder, resume=False, force=False)
    T.prepare_run_dir(folder, resume=False, force=True)
    kept = [p for p in folder.parent.iterdir() if p.name.startswith('gap_f0.replaced-')]
    assert len(kept) == 1 and (kept[0] / 'checkpoint-2').is_dir() and folder.is_dir() and not any(folder.iterdir())


@pytest.mark.parametrize('dtype', [torch.float64, torch.float32])
@pytest.mark.parametrize('sizes', [(7, 28), (56, 112), (13, 40), (30, 17), (1, 4), (150, 600)])
def test_resample_matches_interpolate(sizes, dtype):
    from models.convnext.model import resample_linear

    n_in, n_out = sizes
    x = torch.randn(3, 5, n_in, dtype=dtype, requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    a = resample_linear(x, n_out)
    b = torch.nn.functional.interpolate(y, size=n_out, mode='linear', align_corners=False)
    assert torch.equal(a, b)                                  # identical forward values
    g = torch.randn_like(a)
    a.backward(g)
    b.backward(g)
    assert torch.allclose(x.grad, y.grad, rtol=0, atol=1e-12 if dtype == torch.float64 else 1e-5)  # fixed order
    with torch.inference_mode():
        assert torch.equal(resample_linear(x.detach(), n_out), b.detach())


def test_stop_between_last_checkpoint_and_endpoint_is_finished_by_resume(images, tmp_path, monkeypatch):
    """A stop after the final checkpoint but before the endpoint: --resume redoes only the end, with the
    endpoint an uninterrupted run writes; a second --resume has nothing to do; a smaller end is refused."""
    whole = run(reader_task(images), tmp_path / 'whole', 3)
    original = T.export_endpoint

    def stop_before_export(*args, **kwargs):
        raise RuntimeError('stopped before the endpoint')

    monkeypatch.setattr(T, 'export_endpoint', stop_before_export)
    task = reader_task(images)
    with pytest.raises(RuntimeError, match='before the endpoint'):
        run(task, tmp_path / 'split', 3)
    task.close()
    monkeypatch.setattr(T, 'export_endpoint', original)
    split = tmp_path / 'split'
    assert (split / 'checkpoint-3' / 'ready.json').is_file() and not (split / 'endpoint').exists()
    with pytest.raises(SystemExit):
        run(reader_task(images), split, 3)                              # still needs --resume
    finished = run(reader_task(images), split, 3, resume=True)
    assert finished['resumed']['end_only'] and finished['step'] == 3 and finished['health'] is None
    assert finished['endpoint']['reload_identical'] and finished['endpoint']['sha256'] == whole['endpoint']['sha256']
    assert json.loads((split / 'summary-3.json').read_text())['endpoint'] == finished['endpoint']
    assert len((split / 'telemetry.jsonl').read_text().splitlines()) == 3   # no step was repeated
    record = json.loads((split / 'endpoint' / 'training.json').read_text())
    assert record['step'] == 3 and record['weights_sha256'] == finished['endpoint']['sha256']
    before = (split / 'summary-3.json').read_bytes()
    again = run(reader_task(images), split, 3, resume=True)             # nothing to do
    assert again['endpoint'] == finished['endpoint'] and (split / 'summary-3.json').read_bytes() == before
    run(reader_task(images), split, 5, resume=True)
    with pytest.raises(SystemExit, match='beyond'):
        run(reader_task(images), split, 4, resume=True)


def test_complete_run_stopped_before_its_summary_is_finished_by_resume(images, tmp_path, monkeypatch):
    task = reader_task(images)
    total = len(T.plan_epoch(task.widths(), seed=3, epoch=0, width_budget=1200, max_batch=4)[0]) * LOOP['epochs']
    original = T.ReaderTask.diagnostics
    calls = []

    def stopped_once(self, model, device):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError('stopped during the held-out scores')
        return original(self, model, device)

    monkeypatch.setattr(T.ReaderTask, 'diagnostics', stopped_once)
    with pytest.raises(RuntimeError, match='held-out scores'):
        run(task, tmp_path / 'full', total)
    task.close()
    assert (tmp_path / 'full' / 'endpoint' / 'model_ema.safetensors').is_file()
    assert not (tmp_path / 'full' / f'summary-{total}.json').exists()
    done = run(reader_task(images), tmp_path / 'full', total, resume=True)
    assert done['status'] == 'complete' and done['resumed']['end_only'] and 'cer' in done['diagnostics']
    assert json.loads((tmp_path / 'full' / f'summary-{total}.json').read_text())['diagnostics'] == done['diagnostics']


def test_deterministic_mode_raises_instead_of_warning():
    try:
        T.seed_everything(1, deterministic=True)
        assert torch.are_deterministic_algorithms_enabled()
        assert not torch.is_deterministic_algorithms_warn_only_enabled()
    finally:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False


@pytest.mark.parametrize('argv', [['-m', 'convnext', '--fold', '0'], ['-m', 'segmenter', '--model', 'count_short']])
def test_training_commands_refuse_ids(argv, tmp_path):
    main = T.main if argv[1] == 'convnext' else S.main
    with pytest.raises(SystemExit, match='--ids'):
        main(['--release', 'x', *argv[2:], '--ids', str(tmp_path / 'ids.txt')])


def test_aligner_recognises_reader_training_records():
    """The aligner's expected training record of fold k's reader equals what the trainer binds."""
    from types import SimpleNamespace

    from models.segmenter import align as A

    codec = T.global_codec()
    for fold in range(5):
        rows, validation = T.fold_rows(fold)
        identity = T.ReaderTask.identity(SimpleNamespace(rows=rows, validation=validation, codec=codec, geometry={},
                                                         architecture={}))
        expected = A.fold_bindings(fold)
        assert identity['rows_sha256'] == expected['rows_sha256']
        assert identity['validation_sha256'] == expected['validation_sha256']
