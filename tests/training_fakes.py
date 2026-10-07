"""Test fixtures: tiny trainer outputs in the record layouts of the real trainers (no model, no GPU).

``fake_repository(tmp_path, monkeypatch)`` points the repository's artifacts, run and release folders at
``tmp_path`` (the published fragments and fold membership are copied there) and returns a ``Fakes`` helper that
writes finished (or bounded) runs of every trainer under ``outputs/runs/<release>/train/``.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct

from common import data, paths

PUBLISHED_BASE = 'org--base@00000000'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_safetensors(path, tensors):
    """A safetensors file from {name: (dtype, shape, raw bytes)}."""
    header, offset, blobs = {}, 0, []
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = dict(dtype=dtype, shape=list(shape), data_offsets=[offset, offset + len(raw)])
        offset += len(raw)
        blobs.append(raw)
    text = json.dumps(header).encode()
    text += b' ' * (-len(text) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack('<Q', len(text)) + text + b''.join(blobs))


def tensors(seed, names=('a.weight', 'b.bias'), dtype='F32'):
    """Two small float32 tensors whose bytes depend on ``seed``."""
    out = {}
    for n, name in enumerate(names):
        raw = hashlib.sha256(f'{seed}-{name}'.encode()).digest()[:16]
        out[name] = (dtype, [4], raw)
    return out


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1))


def fake_repository(tmp_path, monkeypatch):
    """tmp_path becomes the repository root for artifacts/, outputs/runs/ and weights/ (configs/, install/ and data/
    are links to the real, read-only ones)."""
    for name in ('configs', 'install', 'data'):
        (tmp_path / name).symlink_to(paths.ROOT / name, target_is_directory=True)
    artifacts = tmp_path / 'artifacts'
    (artifacts / 'manifests').mkdir(parents=True)
    shutil.copytree(paths.ARTIFACTS / 'manifests' / 'parts', artifacts / 'manifests' / 'parts')
    shutil.copytree(paths.ARTIFACTS / 'folds', artifacts / 'folds')
    base_file = tmp_path / 'weights' / 'upstream' / PUBLISHED_BASE / 'config.json'
    base_file.parent.mkdir(parents=True)
    base_file.write_text('{}')
    published = dict(release='bundle-001', repository=dict(id='org/repo', revision='0' * 40), files=[],
                     upstream=[dict(name=PUBLISHED_BASE, repo='org/base', revision='1' * 40, licence='apache-2.0',
                                    files=[dict(path='config.json', bytes=2, sha256=sha(base_file))])],
                     training_bases=[], roles={}, configs={}, totals=dict(files=0, bytes=0))
    write_json(artifacts / 'manifests' / 'bundle-001.json', published)
    monkeypatch.setattr(paths, 'ROOT', tmp_path)
    monkeypatch.setattr(paths, 'ARTIFACTS', artifacts)
    monkeypatch.setattr(paths, 'RUNS', tmp_path / 'runs')
    monkeypatch.setattr(paths, 'RELEASES', tmp_path / 'weights' / 'releases')
    monkeypatch.delenv('ROAD_RUN_DIR', raising=False)
    return Fakes(tmp_path)


class Fakes:
    def __init__(self, root):
        self.root = root

    def recipe_binding(self, trainer, role=None):
        from scripts.train import stages
        return stages.recipe_binding(stages.Job('fixture', role or trainer, trainer))

    def marker(self, release, folds=(0,), max_steps=None, eval_limit=None):
        from scripts.train import stages
        settings = stages.Settings(release, max_steps, eval_limit)
        (paths.RUNS / release).mkdir(parents=True, exist_ok=True)
        return stages.write_marker(settings, folds, None), settings

    # -- trainers --------------------------------------------------------------------------------------------
    def ctc(self, release, name, fold=None, *, step=100, total=100, bindings=None, kind='ctc_reader', seed=None):
        run = paths.RUNS / release / 'train' / name
        endpoint = run / 'endpoint'
        weights = endpoint / 'model_ema.safetensors'
        write_safetensors(weights, tensors(seed or name))
        digest = sha(weights)
        write_json(endpoint / 'config.json', dict(schema=1, kind=kind, weights=dict(file='model_ema.safetensors',
                                                                                    bytes=weights.stat().st_size,
                                                                                    sha256=digest)))
        trainer = 'gap' if name.startswith('gap_') else 'convnext_large' if name.startswith('convnext_') else name
        role = 'convnext_large' if trainer == 'convnext_large' else 'segmenter'
        bound = dict(bindings or dict(name=name), **self.recipe_binding(trainer, role))
        write_json(endpoint / 'training.json', dict(step=step, complete=step == total, bindings=bound,
                                                    checkpoint=f'checkpoint-{step}', weights_sha256=digest))
        write_json(run / 'summary.json', dict(status='complete' if step == total else 'stopped', step=step,
                                              total_steps=total, endpoint=dict(sha256=digest, step=step)))
        return run

    def convnext(self, release, fold, **kw):
        from models.segmenter import align
        return self.ctc(release, f'convnext_large_f{fold}', fold, bindings=align.fold_bindings(fold), **kw)

    def alignment(self, release):
        """A verified alignment of every labelled row (every row usable except one in eight)."""
        from preprocessing import cuts
        membership = data.folds()
        records = [dict(ID=i, width=400, height=60, band_px=[0, 60], cuts=[], fold=membership[i], abstain=n % 16 == 0,
                        usable=n % 8 != 0, cut_accepted=[], cut_evidence=[]) for n, (i, _) in enumerate(data.train_rows())]
        stamp = dict(kind='alignment', release=release, limit=None, folds=list(data.FOLDS),
                     recipe_sha256=cuts.align_recipe_sha256(), reader_dir=None,
                     models={f'f{k}': dict(weights_sha256=str(k) * 64, config_sha256='c' * 64) for k in data.FOLDS},
                     readers={f'f{k}': dict(held_out_fold=k) for k in data.FOLDS})
        cuts.write_cuts(cuts.align_dir(release), 'oof', records, stamp)
        return {r['ID']: r for r in records}

    def gap(self, release, fold, records, **kw):
        from models.segmenter.align import canonical_sha256 as bind
        from preprocessing import cuts
        order, membership = [i for i, _ in data.train_rows()], data.folds()
        bindings = dict(name=f'gap_f{fold}', labels_sha256=sha(cuts.align_dir(release) / 'oof.jsonl'),
                        rows_sha256=bind([i for i in order if membership[i] != fold and records[i]['usable']]),
                        validation_sha256=bind([i for i in order if membership[i] == fold and not records[i]['abstain']]))
        return self.ctc(release, f'gap_f{fold}', fold, bindings=bindings, kind='gap_finder', **kw)

    def bank(self, fold):
        """A crop bank of ``fold`` as load_bank returns it, and its stamp."""
        parent = next(i for i, _ in data.train_rows() if data.folds()[i] != fold)
        rows = [dict(crop_id=f'g{fold}-0001', text='the', parent_id=parent, box=[0, 0, 20, 60])]
        return rows, dict(held_out_fold=fold, jsonl_sha256=f'{fold}' * 64, rows=1)

    def kraken(self, release, fold, *, step=50, total=50, eval_rows=None, crops_file=None):
        run = paths.RUNS / release / 'train' / f'kraken_medium_f{fold}'
        endpoint = run / 'endpoints' / f'step-{step:06d}'
        write_safetensors(endpoint / 'model.safetensors', tensors(f'kraken{fold}', ('recognition.a', 'recognition.b')))
        write_json(endpoint / 'codec.json', dict(classes=10))
        write_json(endpoint / 'config.json', dict(role='kraken_medium', fold=fold))
        (endpoint / 'probe.npz').write_bytes(b'probe')
        files = {n: sha(endpoint / n) for n in ('model.safetensors', 'codec.json', 'config.json', 'probe.npz')}
        rows, stamp = self.bank(fold)
        crops = dict(file=crops_file or os.path.relpath(paths.RUNS / release / 'crops' / f'f{fold}.jsonl', paths.ROOT),
                     jsonl_sha256=stamp['jsonl_sha256'])
        binding = dict(role='kraken_medium', fold=fold, train_csv_sha256=sha(paths.DATA / 'Train.csv'),
                       folds_sha256=sha(paths.ARTIFACTS / 'folds' / 'membership.csv'), crops=crops,
                       **self.recipe_binding('kraken_medium'))
        write_json(endpoint / 'training.json', dict(binding_sha256='b' * 64, binding=binding, fold=fold, step=step,
                                                    complete=step == total, files=files))
        write_json(run / 'summary.json', dict(status='completed' if step == total else 'stopped', step=step,
                                              updates=total, binding_sha256='b' * 64))
        n = len(data.fold_ids(fold))
        write_json(run / 'evaluation' / f'step-{step:06d}.json', dict(step=step, rows=min(eval_rows, n) if eval_rows else n))
        return run

    def lighton(self, release, role, fold, *, step=40, total=40, eval_rows=None, names=None):
        from scripts.train import make_release as M
        run = paths.RUNS / release / 'train' / f'{role}_f{fold}'
        endpoint = run / 'endpoints' / f'step-{step:08d}'
        template = json.loads((paths.ARTIFACTS / 'manifests' / 'parts' / f'{role}.json').read_text())
        names = names or list(template['folds']['0']['files'])
        table = {}
        for n, name in enumerate(names):
            if name.endswith('.safetensors'):
                write_safetensors(endpoint / name, tensors(f'{role}{fold}{n}', (f'model.p{n}.weight',)))
                table.update(M.tensor_table(endpoint / name))
            else:
                (endpoint / name).parent.mkdir(parents=True, exist_ok=True)
                (endpoint / name).write_text(f'{name} of {role} f{fold}')
        files = {name: dict(bytes=(endpoint / name).stat().st_size, sha256=sha(endpoint / name)) for name in names}
        write_json(endpoint / 'package.json', dict(files=files, bytes=sum(f['bytes'] for f in files.values()),
                                                   tensors=len(table), tensor_sha256=M.lighton_digest(table),
                                                   state_sha256='s' * 64, step=step, complete_schedule=step == total,
                                                   binding_sha256='l' * 64))
        rows_bank, stamp = self.bank(fold)
        targets = dict(data.train_rows())
        rows = [[i, targets[i], 'line', i, None] for i in data.training_ids(fold)]
        rows += [[c['crop_id'], c['text'], 'crop', c['parent_id'], list(c['box'])] for c in rows_bank]
        write_json(run / 'binding.json', dict(role=role, fold=fold, rows_sha256=M.canonical_sha256(rows),
                                              crops=dict(jsonl_sha256=stamp['jsonl_sha256']), binding_sha256='l' * 64,
                                              **self.recipe_binding(role)))
        n = len(data.fold_ids(fold))
        write_json(run / 'summary.json', dict(status='completed' if step == total else 'stopped_at_max_steps',
                                              step=step, total_updates=total, end_step=step,
                                              evaluation_rows_requested=eval_rows,
                                              evaluation=dict(rows=min(eval_rows, n) if eval_rows else n),
                                              endpoint=os.path.relpath(endpoint, paths.ROOT),
                                              package_state_sha256='s' * 64, binding_sha256='l' * 64))
        return run

    def qwen3vl(self, release, role, fold, *, step=30, total=30, eval_limit=None):
        run = paths.RUNS / release / 'train' / f'{role}_f{fold}'
        endpoint = run / 'endpoint'
        write_safetensors(endpoint / 'adapter_model.safetensors',
                          {**tensors(f'{role}{fold}', ('x.lora_A.weight', 'x.lora_B.weight')),
                           **tensors(f'{role}{fold}m', ('model.visual.merger.w',), 'BF16')})
        write_json(endpoint / 'adapter_config.json', dict(r=32, base_model_name_or_path='org/base'))
        (endpoint / 'README.md').write_text(f'# {role} fold {fold}\n')
        files = [dict(name=n, bytes=(endpoint / n).stat().st_size, sha256=sha(endpoint / n))
                 for n in ('adapter_model.safetensors', 'adapter_config.json', 'README.md')]
        rows, stamp = self.bank(fold)
        write_json(run / 'config.json', dict(role=role, fold=fold, release=release, recipes=self.recipe_binding(role), inputs=dict(
            train_csv_sha256=sha(paths.DATA / 'Train.csv'), membership_sha256=sha(paths.ARTIFACTS / 'folds' / 'membership.csv'),
            crop_bank_sha256=stamp['jsonl_sha256'])))
        write_json(run / 'data_order.json', dict(examples=[f'line:{i}' for i in data.training_ids(fold)]
                                                 + [f'crop:{r["crop_id"]}' for r in rows], orders=[]))
        n = len(data.fold_ids(fold))
        write_json(run / 'summary.json', dict(role=role, fold=fold, status='complete' if step == total else 'stopped',
                                              step=step, limit=step, horizon=total, endpoint=dict(files=files),
                                              heldout=dict(rows=min(eval_limit, n) if eval_limit else n)))
        return run

    def qwen35(self, release, role, fold, *, step=20, total=20, eval_limit=None):
        from scripts.train import make_release as M
        run = paths.RUNS / release / 'train' / f'{role}_f{fold}'
        endpoint = run / 'endpoint'
        write_safetensors(endpoint / 'adaptation.safetensors', tensors(f'{role}{fold}', ('m.lora_A.weight', 'm.lora_B.weight')))
        write_json(endpoint / 'adaptation.json', dict(schema='qwen35_adaptation_v1', weights=dict(
            file='adaptation.safetensors', state_sha256=M.qwen35_state_digest(endpoint / 'adaptation.safetensors'))))
        files = [dict(path=n, bytes=(endpoint / n).stat().st_size, sha256=sha(endpoint / n))
                 for n in ('adaptation.safetensors', 'adaptation.json')]
        rows = [[i, t] for i, t in data.train_rows() if data.folds()[i] != fold]
        n = len(data.fold_ids(fold))
        summary = dict(role=role, fold=fold, status='complete' if step == total else 'stopped', step=step, goal=step,
                       horizon=total, bindings=dict(role=role, fold=fold, rows_sha256=M.canonical_sha256(rows, newline=True),
                                                    **self.recipe_binding(role)),
                       endpoint=dict(files=files))
        if step == total or eval_limit:
            summary['heldout'] = dict(rows=min(eval_limit, n) if eval_limit else n)
        write_json(run / 'summary.json', summary)
        return run

    def whole_release(self, release, folds=(0,), *, bounded=None, eval_limit=None):
        """Finished runs of every model a release needs (bounded runs stop at update ``bounded``)."""
        def ends(total):
            return dict(step=min(bounded, total) if bounded else total, total=total)
        for k in data.FOLDS:
            self.convnext(release, k, **ends(100))
        records = self.alignment(release)
        self.ctc(release, 'count_short', **ends(100))
        self.ctc(release, 'count_tall', **ends(100))
        for k in data.FOLDS:
            self.gap(release, k, records, **ends(100))
        for k in folds:
            self.kraken(release, k, eval_rows=eval_limit, **ends(50))
            for role in ('lighton_strip', 'lighton_nine'):
                self.lighton(release, role, k, eval_rows=eval_limit, **ends(40))
            for role in ('qwen3vl_strip', 'qwen3vl_nine'):
                self.qwen3vl(release, role, k, eval_limit=eval_limit, **ends(30))
            for role in ('qwen35_strip', 'qwen35_nine'):
                self.qwen35(release, role, k, eval_limit=eval_limit, **ends(20))
