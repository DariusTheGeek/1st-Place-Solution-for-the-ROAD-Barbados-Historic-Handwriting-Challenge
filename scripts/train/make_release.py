"""Release builder: the trained endpoints of a run_training.sh release -> weights/releases/<release>/ + manifest.

    python -m scripts.train.make_release --release NAME [--roles segmenter,convnext_large] [--folds 0-4] [--force]
    (normally through: bash scripts/train/release.sh, which run_training.sh calls in its stages "cuts" and "release")

For every model (role) and fold it takes the endpoint the trainer wrote under outputs/runs/<release>/train/ and
checks, before anything is copied:
  * the run reached its end (its trainer's own record: the full schedule, or the --max-steps end of a bounded run)
    and every endpoint file matches the SHA-256 the trainer listed;
  * the run was held out on its fold: the trainer's record of its training rows equals the labelled rows outside
    that fold, recomputed here from data/Train.csv and the fold membership (the ConvNeXt models with the aligner's
    own check; the boundary finders against this release's alignment; the models that train on word-span crops
    also against the crop bank of their fold). The word counters train on every fold and say so.
Then it copies exactly the files that inference loads for the published release into
weights/releases/<release>/<role>/f<k>/ (segmenter/<name>/ for the word counters and boundary finders): real copies,
never links, each checked by SHA-256 after the copy. Files of the release folder that no fragment lists are removed.

Writes, per role, the fragment artifacts/manifests/<release>/<role>.json in the layout of the published fragment
artifacts/manifests/parts/<role>.json (loader settings, bases and recipe as there; files, sizes, SHA-256 and tensor
digests of the new weights; under "training" the trainer's record, its update and the held-out evidence), then the
manifest artifacts/manifests/<release>.json in the schema of the published manifest: every file with bytes and
SHA-256, the roles with their fragment hashes, the hashes of the configs, and "upstream" and "training_bases"
taken from the published manifest. "repository": {"kind": "local"} marks a release built on this machine:
download_weights.py verifies it and never downloads it. "smoke": true marks a release from bounded training (read
only by --limit runs, never a submission); "partial": true a build of some roles only (the word-boundary models
that step 02 needs while the other models train).
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

from common import data, paths
from common.io import atomic_write_text, read_json, write_json
from common.progress import StepLog, now
from scripts.train import stages
from scripts.train.stages import file_sha256, shown

MANIFEST_ROLES = ('qwen3vl_strip', 'qwen3vl_nine', 'qwen35_strip', 'qwen35_nine', 'lighton_strip', 'lighton_nine',
                  'convnext_large', 'kraken_medium', 'segmenter')
CONFIG_FILES = ('ensemble.yaml', 'kenlm.yaml', 'pipeline.yaml', 'data.yaml')
FORMATS = {'.safetensors': 'safetensors', '.json': 'json', '.md': 'markdown'}
TORCH_DTYPES = {'F64': 'torch.float64', 'F32': 'torch.float32', 'F16': 'torch.float16', 'BF16': 'torch.bfloat16',
                'I64': 'torch.int64', 'I32': 'torch.int32', 'I16': 'torch.int16', 'I8': 'torch.int8',
                'U8': 'torch.uint8', 'BOOL': 'torch.bool'}


class BuildError(Exception):
    """The release cannot be built as asked; the message says why."""


def require(ok, message):
    if not ok:
        raise BuildError(message)


# ----------------------------------------------------------------------------------------------
# hashes: canonical JSON (as the trainers bind their rows) and safetensors tensor digests (as in the
# published fragments)
# ----------------------------------------------------------------------------------------------


def canonical_sha256(value, newline=False):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256((raw + ('\n' if newline else '')).encode('utf-8')).hexdigest()


def _header(path):
    with open(path, 'rb') as f:
        size = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(size))
    header.pop('__metadata__', None)
    return 8 + size, header


def _tensor_bytes(f, base, spec, consume):
    start, end = spec['data_offsets']
    f.seek(base + start)
    remaining = end - start
    while remaining:
        block = f.read(min(8 << 20, remaining))
        if not block:
            raise BuildError(f'{f.name}: a tensor is truncated')
        consume(block)
        remaining -= len(block)


def tensor_table(path):
    """{tensor name: (dtype, shape list, SHA-256 of its raw bytes)} read straight from a safetensors file."""
    base, header = _header(path)
    out = {}
    with open(path, 'rb') as f:
        for name, spec in header.items():
            h = hashlib.sha256()
            _tensor_bytes(f, base, spec, h.update)
            out[name] = (spec['dtype'], list(spec['shape']), h.hexdigest())
    return out


def ctc_digest(table):
    """ConvNeXt and word-boundary models ("tensors_sha256"; models.convnext.model.tensor_digest): SHA-256 over the
    sorted lines name<TAB>dtype<TAB>[shape]<TAB>sha256."""
    lines = sorted(f'{name}\t{dtype}\t{shape}\t{digest}\n' for name, (dtype, shape, digest) in table.items())
    return len(lines), hashlib.sha256(''.join(lines).encode('utf-8')).hexdigest()


def kraken_digest(table):
    """Kraken ("tensor_digest"): SHA-256 of the canonical JSON of the sorted [name, dtype, shape, sha256] rows."""
    return canonical_sha256(sorted([name, *row] for name, row in table.items()))


def qwen3vl_digest(table):
    """Qwen3-VL adapters ("tensors_sha256"): SHA-256 over name|dtype|[shape]|sha256 lines in name order."""
    h = hashlib.sha256()
    for name in sorted(table):
        dtype, shape, digest = table[name]
        h.update(f'{name}|{dtype}|{shape}|{digest}\n'.encode())
    return h.hexdigest()


def lighton_digest(table):
    """LightOnOCR-2 ("tensor_sha256", every shard): SHA-256 of the JSON {name: [dtype, shape, sha256]}."""
    return hashlib.sha256(json.dumps({k: list(v) for k, v in table.items()}, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def qwen35_state_digest(path):
    """Qwen3.5 adapters ("tensors_sha256" = adaptation.json weights.state_sha256): the loaders' state digest over
    names, dtypes, shapes and raw values (models.qwen35.model.state_digest), computed from the file bytes."""
    base, header = _header(path)
    h = hashlib.sha256()
    h.update(b'dict{')
    with open(path, 'rb') as f:
        for name in sorted(header, key=lambda k: (type(k).__name__, repr(k))):
            spec = header[name]
            raw = (json.dumps(name, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + '\n').encode('utf-8')
            h.update(str(len(raw)).encode() + b':' + raw)
            h.update(f'tensor:{TORCH_DTYPES[spec["dtype"]]}:{tuple(spec["shape"])}:'.encode())
            _tensor_bytes(f, base, spec, h.update)
    h.update(b'}')
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------
# held out on its fold
# ----------------------------------------------------------------------------------------------


def _training_ids(fold):
    membership = data.folds()
    return [i for i, _ in data.train_rows() if membership[i] != fold]


def _crop_bank(release, fold):
    """(rows, stamp) of this release's crop bank of ``fold`` (stamp, fold safety and labels checked)."""
    from preprocessing import crops
    rows = crops.load_bank(release, fold)
    return rows, read_json(crops.bank_dir(release) / f'f{fold}.json')


def held_out(job, settings, found):
    """Evidence, from the trainer's own record, that the run never trained on the rows of its fold."""
    release, k = settings.release, job.fold
    run = job.run_dir(release)
    train_csv, membership = file_sha256(paths.csv_path('train')), file_sha256(paths.ROOT / paths.data_config()['folds']['file'])
    if job.trainer == 'convnext_large':
        from models.segmenter import align
        try:
            fold, _ = align.held_out_fold(found.folder)
        except align.OutOfFoldError as error:
            raise BuildError(f'{job.name}: {error}') from None
        require(fold == k, f'{job.name}: its record shows fold {fold} held out, not {k}')
        return dict(held_out_fold=k, held_out_check="training.json binds the labelled rows outside the fold and the "
                                                    "fold's rows (the aligner's check)")
    if job.trainer in ('count_short', 'count_tall'):
        bindings = read_json(found.record).get('bindings') or {}
        require(bindings.get('name') == job.name, f'{job.name}: {shown(found.record)} names another model')
        return dict(held_out_fold=None, held_out_check='a word counter: trained on the labelled rows of every fold')
    if job.trainer == 'gap':
        from models.segmenter.align import canonical_sha256 as bind
        from preprocessing import cuts
        bindings = read_json(found.record).get('bindings') or {}
        labels = cuts.align_dir(release) / 'oof.jsonl'
        records = cuts.load_alignment(release)
        order = [i for i, _ in data.train_rows()]
        folds = data.folds()
        require(all(i in records for i in order), f'{job.name}: the alignment of {release} lacks labelled rows')
        rows = [i for i in order if folds[i] != k and records[i]['usable']]
        validation = [i for i in order if folds[i] == k and not records[i]['abstain']]
        require(bindings.get('name') == job.name and bindings.get('labels_sha256') == file_sha256(labels)
                and bindings.get('rows_sha256') == bind(rows) and bindings.get('validation_sha256') == bind(validation),
                f'{job.name}: {shown(found.record)} does not bind the aligned rows outside fold {k} of this release')
        return dict(held_out_fold=k, held_out_check="training.json binds the usable aligned rows outside the fold and "
                                                    "the fold's aligned rows of this release's alignment")
    if job.spec.kind == 'qwen3vl':
        config = read_json(run / 'config.json')
        inputs = config.get('inputs') or {}
        require(config.get('role') == job.role and config.get('fold') == k, f'{job.name}: config.json names another run')
        require(inputs.get('train_csv_sha256') == train_csv and inputs.get('membership_sha256') == membership,
                f'{job.name}: trained on another Train.csv or fold membership')
        examples = read_json(run / 'data_order.json')['examples']
        lines = [e.split(':', 1)[1] for e in examples if e.startswith('line:')]
        crop_ids = {e.split(':', 1)[1] for e in examples if e.startswith('crop:')}
        require(lines == _training_ids(k), f'{job.name}: its training lines are not the labelled rows outside fold {k}')
        bank, stamp = _crop_bank(release, k)
        require(crop_ids <= {r['crop_id'] for r in bank} and inputs.get('crop_bank_sha256') == stamp['jsonl_sha256'],
                f'{job.name}: its crops are not the crop bank of fold {k} of this release')
        return dict(held_out_fold=k, held_out_check="config.json and data_order.json: training lines are the labelled "
                                                    "rows outside the fold, crops come from the fold's crop bank")
    if job.spec.kind == 'qwen35':
        bindings = read_json(run / 'summary.json').get('bindings') or {}
        rows = [[i, t] for i, t in data.train_rows() if data.folds()[i] != k]
        require(bindings.get('role') == job.role and bindings.get('fold') == k
                and bindings.get('rows_sha256') == canonical_sha256(rows, newline=True),
                f'{job.name}: summary.json does not bind the labelled rows outside fold {k}')
        return dict(held_out_fold=k, held_out_check='summary.json binds the labelled rows outside the fold')
    if job.spec.kind == 'lighton':
        binding = read_json(run / 'binding.json')
        package = read_json(found.record)
        require(binding.get('role') == job.role and binding.get('fold') == k
                and package.get('binding_sha256') == binding.get('binding_sha256'),
                f'{job.name}: binding.json names another run')
        targets = dict(data.train_rows())
        rows = [[i, targets[i], 'line', i, None] for i in _training_ids(k)]
        if binding.get('crops'):
            bank, stamp = _crop_bank(release, k)
            require(binding['crops'].get('jsonl_sha256') == stamp['jsonl_sha256'],
                    f'{job.name}: its crops are not the crop bank of fold {k} of this release')
            rows += [[c['crop_id'], c['text'], 'crop', c['parent_id'], list(c['box'])] for c in bank]
        require(binding.get('rows_sha256') == canonical_sha256(rows),
                f'{job.name}: binding.json does not bind the labelled rows outside fold {k} and their crops')
        return dict(held_out_fold=k, held_out_check="binding.json binds the labelled rows outside the fold and the "
                                                    "fold's crop bank")
    if job.spec.kind == 'kraken':
        info = read_json(found.record)
        binding = info.get('binding') or {}
        crops = binding.get('crops') or {}
        bank, stamp = _crop_bank(release, k)
        from preprocessing.crops import bank_dir
        require(info.get('fold') == k and binding.get('fold') == k and binding.get('train_csv_sha256') == train_csv
                and binding.get('folds_sha256') == membership, f'{job.name}: training.json names another fold or data')
        bank_file = bank_dir(release) / f'f{k}.jsonl'
        require(bool(crops.get('file')) and (paths.ROOT / crops['file']).resolve() == bank_file.resolve()
                and crops.get('jsonl_sha256') == stamp['jsonl_sha256'],
                f'{job.name}: its crops are not the crop bank of fold {k} of this release')
        return dict(held_out_fold=k, held_out_check="training.json: held-out fold, Train.csv and fold membership "
                                                    "hashes, and the fold's crop bank")
    raise BuildError(f'{job.name}: no held-out check for this model')


# ----------------------------------------------------------------------------------------------
# staging
# ----------------------------------------------------------------------------------------------


def copy_verified(source, dest, expected=None, force=False):
    """A real copy of ``source`` at ``dest`` (an existing copy with the same bytes is kept unless ``force``):
    ``(bytes, sha256)``, after checking the source against ``expected`` and the copy against the source."""
    if source.is_symlink() or not source.is_file():
        raise BuildError(f'{shown(source)} is missing or not a regular file')
    if dest.is_symlink():
        dest.unlink()
    size = source.stat().st_size
    if not force and dest.is_file() and dest.stat().st_nlink == 1 and dest.stat().st_size == size:
        digest = file_sha256(dest)
        if digest == (expected or file_sha256(source)):
            return size, digest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f'.{dest.name}.partial-{os.getpid()}')
    h = hashlib.sha256()
    with open(source, 'rb') as a, open(tmp, 'wb') as b:
        for chunk in iter(lambda: a.read(1 << 22), b''):
            h.update(chunk)
            b.write(chunk)
        b.flush()
        os.fsync(b.fileno())
    digest = h.hexdigest()
    if expected is not None and digest != expected:
        tmp.unlink()
        raise BuildError(f'{shown(source)} differs from the SHA-256 its trainer listed')
    os.replace(tmp, dest)
    stat = os.lstat(dest)
    if dest.is_symlink() or stat.st_nlink != 1 or stat.st_size != size or file_sha256(dest) != digest:
        raise BuildError(f'{shown(dest)}: the copy is not a single real file with the source bytes')
    return size, digest


def template_names(role, template):
    """The file names of one fold (or model) of the published fragment: exactly what inference loads."""
    group = template['models'] if role == 'segmenter' else template['folds']
    entry = group[0] if isinstance(group, list) else group[sorted(group)[0]]
    files = entry['files']
    if isinstance(files, dict):
        return list(files)
    return [f.get('name') or f['path'].rsplit('/', 1)[-1] for f in files]


def stage_job(job, found, names, release_dir, force):
    """Copy the endpoint files inference loads; [{name, bytes, sha256, path}] in the published order."""
    out = []
    for name in names:
        require(name in found.files or (found.folder / name).is_file(),
                f'{job.name}: the endpoint has no {name} (the published release loads one)')
        size, digest = copy_verified(found.folder / name, release_dir / job.folder() / name,
                                     found.files.get(name, (None, None))[1], force)
        listed = found.files.get(name, (None, None))[0]
        require(listed is None or int(listed) == size, f'{job.name}: {name} has another size than its record')
        out.append(dict(name=name, bytes=size, sha256=digest, path=release_dir / job.folder() / name))
    return out


# ----------------------------------------------------------------------------------------------
# fragments and manifest
# ----------------------------------------------------------------------------------------------


def fmt(name):
    return FORMATS.get(Path(name).suffix, 'text')


def fold_entry(role, job, staged, found, evidence, settings):
    release = settings.release
    folder = f'weights/releases/{release}/{job.folder()}'
    training = dict(run=shown(job.run_dir(release)), record=shown(found.record), record_sha256=file_sha256(found.record),
                    step=found.step, complete=found.complete, heldout_rows=found.heldout_rows, **evidence)
    weights = [f for f in staged if f['name'].endswith('.safetensors')]
    if role in ('convnext_large', 'segmenter', 'qwen35_strip', 'qwen35_nine'):
        files = []
        for f in staged:
            entry = dict(path=f'{job.folder()}/{f["name"]}', bytes=f['bytes'], sha256=f['sha256'], format=fmt(f['name']))
            if f in weights:
                table = tensor_table(f['path'])
                if role.startswith('qwen35'):
                    digest = qwen35_state_digest(f['path'])
                    descriptor = read_json(found.folder / 'adaptation.json')
                    require(descriptor['weights']['state_sha256'] == digest,
                            f'{job.name}: adaptation.json records another state digest than its weights')
                    entry.update(tensors=len(table), tensors_sha256=digest)
                else:
                    entry.update(zip(('tensors', 'tensors_sha256'), ctc_digest(table)))
            files.append(entry)
        if role == 'segmenter':
            return dict(name=job.name, kind='gap_finder' if job.trainer == 'gap' else 'ctc_reader', files=files,
                        training=training)
        return dict(fold=job.fold, files=files, training=training)
    if role.startswith('qwen3vl'):
        table = tensor_table(weights[0]['path'])
        lora = [n for n in table if 'lora_' in n]
        return dict(dir=folder, files=[dict(name=f['name'], bytes=f['bytes'], sha256=f['sha256']) for f in staged],
                    tensors=len(table), lora_tensors=len(lora), full_module_tensors=len(table) - len(lora),
                    dtypes=sorted({row[0] for row in table.values()}), tensors_sha256=qwen3vl_digest(table),
                    training=training)
    if role.startswith('lighton'):
        table = {}
        for f in weights:
            table.update(tensor_table(f['path']))
        package = read_json(found.record)
        digest = lighton_digest(table)
        require(package.get('tensor_sha256') in (None, digest), f'{job.name}: package.json records another tensor digest')
        return dict(path=folder, files={f['name']: dict(bytes=f['bytes'], sha256=f['sha256']) for f in staged},
                    bytes=sum(f['bytes'] for f in staged), tensors=len(table), tensor_sha256=digest,
                    state_sha256=package['state_sha256'], training=training)
    if role == 'kraken_medium':
        table = tensor_table(weights[0]['path'])
        return dict(path=folder, files=[dict(name=f['name'], bytes=f['bytes'], sha256=f['sha256'], format=fmt(f['name']))
                                        for f in staged],
                    tensors=len(table), tensor_digest=kraken_digest(table), training=training)
    raise BuildError(f'no fragment layout for role {role}')


def make_fragment(role, template, entries, settings):
    """The published fragment of the role with this release's files (same layout, same loader settings)."""
    fragment = copy.deepcopy(template)
    fragment['release'] = settings.release
    fragment.pop('smoke', None)
    if settings.smoke:
        fragment['smoke'] = True
    if role == 'segmenter':
        fragment['models'] = entries
    elif isinstance(template['folds'], list):
        fragment['folds'] = sorted(entries, key=lambda e: e['fold'])
    else:
        prefix = 'f' if role == 'kraken_medium' else ''
        fragment['folds'] = {f'{prefix}{fold}': entry for fold, entry in sorted(entries)}
    if role.startswith('lighton'):
        fragment['bytes'] = sum(e['bytes'] for e in fragment['folds'].values())
    if isinstance(fragment.get('recipe'), dict) and fragment['recipe'].get('path'):
        fragment['recipe']['sha256'] = file_sha256(paths.ROOT / fragment['recipe']['path'])
    environment = fragment.get('environment')
    if isinstance(environment, dict) and environment.get('lock'):
        environment['lock_sha256'] = file_sha256(paths.ROOT / environment['lock'])
    return fragment


def fragment_files(fragment):
    """[{path (release-relative), bytes, sha256, role, fold | model}] of one fragment, in fragment order."""
    role, release = fragment['role'], fragment['release']
    prefix = f'weights/releases/{release}/'
    out = []
    if role == 'segmenter':
        for model in fragment['models']:
            out += [dict(path=f['path'], bytes=f['bytes'], sha256=f['sha256'], role=role, model=model['name'])
                    for f in model['files']]
        return out
    folds = fragment['folds']
    items = [(e['fold'], e) for e in folds] if isinstance(folds, list) else \
        [(int(str(key).lstrip('f')), e) for key, e in folds.items()]
    for fold, entry in items:
        folder = (entry.get('path') or entry.get('dir') or '')[len(prefix):]
        files = entry['files']
        if isinstance(files, dict):
            files = [dict(name=n, **v) for n, v in files.items()]
        for f in files:
            path = f.get('path') or f'{folder}/{f["name"]}'
            out.append(dict(path=path, bytes=f['bytes'], sha256=f['sha256'], role=role, fold=fold))
    return out


def make_manifest(release, settings, folds, published):
    """The release manifest from every fragment the release has (schema of the published manifest)."""
    files, roles = [], {}
    for role in MANIFEST_ROLES:
        path = paths.ARTIFACTS / 'manifests' / release / f'{role}.json'
        if not path.is_file():
            continue
        fragment = read_json(path)
        require(fragment.get('release') == release and fragment.get('role') == role, f'{shown(path)} is not {role} of {release}')
        listed = fragment_files(fragment)
        files += listed
        roles[role] = dict(format=fragment.get('format'), fragment=shown(path), fragment_sha256=file_sha256(path),
                           files=len(listed), bytes=sum(f['bytes'] for f in listed))
    paths_listed = [f['path'] for f in files]
    require(len(paths_listed) == len(set(paths_listed)), 'two fragments list the same file')
    manifest = dict(release=release,
                    repository=dict(kind='local', built_by=stages.BUILT_BY, run=shown(paths.RUNS / release)),
                    files=sorted(files, key=lambda f: f['path']),
                    upstream=published.get('upstream', []), training_bases=published.get('training_bases', []),
                    roles=roles, configs={name: file_sha256(paths.CONFIGS / name) for name in CONFIG_FILES},
                    totals=dict(files=len(files), bytes=sum(f['bytes'] for f in files)),
                    smoke=settings.smoke, bounded=settings.bounded(), partial=sorted(roles) != sorted(MANIFEST_ROLES),
                    folds=sorted(folds), built=now())
    return manifest


def remove_unlisted(release_dir, listed):
    """Files of the release folder that no fragment lists (an older build's), and then empty folders."""
    removed = []
    if not release_dir.is_dir():
        return removed
    for path in sorted(release_dir.rglob('*'), reverse=True):
        relative = path.relative_to(release_dir).as_posix()
        if path.is_symlink() or path.is_file():
            if relative not in listed:
                path.unlink()
                removed.append(relative)
        elif path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    return removed


def build(release, roles=None, folds=None, force=False, log=None):
    marker = stages.read_marker(release)
    settings = stages.settings_from_marker(marker)
    folds = tuple(sorted(folds or marker.get('folds') or data.FOLDS))
    roles = list(roles or MANIFEST_ROLES)
    for role in roles:
        require(role in MANIFEST_ROLES, f'unknown role {role!r}; roles: {", ".join(MANIFEST_ROLES)}')
    published_name = stages.published_release()
    published = read_json(paths.ARTIFACTS / 'manifests' / f'{published_name}.json')
    release_dir = paths.release_dir(release)
    plan = {role: stages.role_jobs(role, folds) for role in roles}
    if log is not None:
        log.begin('check', sum(len(jobs) for jobs in plan.values()))
    found = {}
    for role, jobs in plan.items():
        for job in jobs:
            try:
                endpoint = stages.endpoint(job, settings, verify=False)
            except stages.NotFinished as reason:
                stage = 'models' if role in stages.OTHER_MODELS else ('convnext' if role == 'convnext_large'
                                                                      else 'boundaries')
                raise BuildError(f'{job.name} has not finished ({reason}); run: bash run_training.sh --release '
                                 f'{release} --from {stage}') from None
            found[job] = (endpoint, held_out(job, settings, endpoint))
            if log is not None:
                log.advance()
    if log is not None:
        log.begin('copy', len(found))
    written = []
    for role, jobs in plan.items():
        template = read_json(paths.ARTIFACTS / 'manifests' / 'parts' / f'{role}.json')
        names = template_names(role, template)
        entries = []
        for job in jobs:
            endpoint, evidence = found[job]
            staged = stage_job(job, endpoint, names, release_dir, force)
            entry = fold_entry(role, job, staged, endpoint, evidence, settings)
            entries.append(entry if role in ('segmenter',) or isinstance(template['folds'], list) else (job.fold, entry))
            print(f'{job.name}: {len(staged)} files staged in {shown(release_dir / job.folder())} '
                  f'(update {endpoint.step}{", complete" if endpoint.complete else ", bounded"})', flush=True)
            if log is not None:
                log.advance()
        fragment = make_fragment(role, template, entries, settings)
        path = paths.ARTIFACTS / 'manifests' / release / f'{role}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, fragment)
        written.append(shown(path))
    manifest = make_manifest(release, settings, folds, published)
    removed = remove_unlisted(release_dir, {f['path'] for f in manifest['files']})
    for f in manifest['files']:
        path = release_dir / f['path']
        require(not path.is_symlink() and path.is_file() and path.stat().st_size == f['bytes'],
                f'{shown(path)} is missing or has another size than its fragment')
    target = paths.ARTIFACTS / 'manifests' / f'{release}.json'
    atomic_write_text(target, json.dumps(manifest, indent=1, ensure_ascii=False) + '\n')
    print(f'release {release}: {manifest["totals"]["files"]} files, {manifest["totals"]["bytes"] / 1e9:.2f} GB, roles '
          f'{", ".join(manifest["roles"])}' + (' (partial)' if manifest['partial'] else '')
          + (' (smoke: bounded training)' if manifest['smoke'] else '') + f'; {len(removed)} stale files removed',
          flush=True)
    if log is not None:
        log.metric(files=manifest['totals']['files'], bytes=manifest['totals']['bytes'], roles=list(manifest['roles']),
                   partial=manifest['partial'], smoke=manifest['smoke'], fragments=written, removed=removed)
        log.output(target, file_sha256(target))
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description='Build a weight release from the endpoints of run_training.sh.')
    p.add_argument('--release', required=True)
    p.add_argument('--roles', default=None, help='comma-separated roles (default: all nine)')
    p.add_argument('--folds', default=None, type=data.parse_folds,
                   help='folds of the 7 other models (default: those run_training.sh trained for the release)')
    p.add_argument('--force', action='store_true', help='copy again even when a staged file already verifies')
    p.add_argument('--workers', type=int, default=None, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    roles = [r.strip() for r in args.roles.split(',') if r.strip()] if args.roles else None
    try:
        stages.read_marker(args.release)
    except stages.StageError as error:
        raise SystemExit(f'error: {error}') from None
    with StepLog(args.release, 'train_release', extra=dict(roles=roles, folds=args.folds)) as log:
        try:
            build(args.release, roles, args.folds, args.force, log)
        except (BuildError, stages.StageError) as error:
            raise SystemExit(f'error: {error}') from None
    return 0


if __name__ == '__main__':
    sys.exit(main())
