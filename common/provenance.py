"""CPU-only identities shared by readers and the ensemble verification gate."""
import hashlib
import json

import yaml

from common import data, paths
from common.io import sha256
from models.releases import read_fragment


def canonical_hash(value, *, ensure_ascii=False):
    return hashlib.sha256(json.dumps(value, ensure_ascii=ensure_ascii, sort_keys=True,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def reader_code(family):
    # Include shared preprocessing and data code: changes there invalidate decoded rows too.
    names = ['common/data.py', 'common/paths.py', 'common/provenance.py', 'common/io.py', 'common/cli.py',
             'models/releases.py', 'models/convnext/staged.py',
             'preprocessing/cuts.py', 'preprocessing/views.py']
    files = ('predict.py', 'model.py', 'codec.py') if family in ('convnext', 'kraken') else (
        'predict.py', 'model.py', 'prompts.py', 'render.py')
    names += [f'models/{family}/{name}' for name in files]
    if family == 'kraken':
        names += ['models/kenlm/fusion.py']
    h = hashlib.sha256()
    for name in names:
        h.update(name.encode() + b'\0' + (paths.ROOT / name).read_bytes() + b'\0')
    return h.hexdigest()


def recipe_hash(role):
    path = paths.CONFIGS / 'recipes' / f'{role}.yaml'
    if role.startswith('qwen3vl_'):
        return sha256(path)
    recipe = yaml.safe_load(path.read_text())
    excluded = {'qwen35': 'train', 'convnext': 'training'}.get(role.split('_')[0])
    return canonical_hash({k: v for k, v in recipe.items() if k != excluded},
                          ensure_ascii=role.startswith('convnext_'))


def release_signature(release, role):
    file, fragment = read_fragment(release, role)
    if not fragment or fragment.get('release') != release or fragment.get('role') != role:
        return None  # a training endpoint may be decoded before its release is built
    return sha256(file)


def expected_weights(release, role, fold):
    _, fragment = read_fragment(release, role)
    folds = fragment['folds']
    entry = (next(f for f in folds if f['fold'] == fold) if isinstance(folds, list)
             else folds.get(str(fold), folds.get(f'f{fold}')))
    files = entry['files']
    family = role.split('_')[0]
    if family == 'lighton':
        return {'weights_digest': canonical_hash(files)}
    if family == 'qwen35':
        return {'weights_digest': canonical_hash({'base': fragment['upstream'][0]['files'], 'package': files})}
    hashes = {f.get('name', f.get('path', '')).split('/')[-1]: f['sha256'] for f in files}
    if family == 'qwen3vl':
        return {'adapter_sha256': hashes['adapter_model.safetensors']}
    if family == 'convnext':
        return {'weights_sha256': hashes['model_ema.safetensors'], 'config_sha256': hashes['config.json']}
    return {'weights_sha256': hashes['model.safetensors']}


def language_model(part, fold):
    recipe = yaml.safe_load((paths.CONFIGS / 'recipes' / 'kraken_medium.yaml').read_text())
    name = recipe['decode']['language_models'][part].format(fold=fold)
    config = yaml.safe_load((paths.CONFIGS / 'kenlm.yaml').read_text())
    file = paths.ARTIFACTS / 'lm' / f'{name}.arpa'
    digest = config['models'][name]['sha256']
    if sha256(file) != digest:
        raise ValueError(f'{file}: language model differs from configs/kenlm.yaml')
    return dict(name=name, file=file.relative_to(paths.ROOT).as_posix(), sha256=digest)


def verify_reader(path, meta, release, role, fold, part, ids, bounded=False):
    if path.suffix == '.jsonl':
        records = [json.loads(line) for line in path.read_text().splitlines()]
    else:
        from common.io import read_csv
        records = read_csv(path)
    actual = [r['ID'] for r in records]
    full = data.test_ids() if part == 'test' else data.fold_ids(fold)
    # A full, valid reader output may supply a bounded ensemble run.
    if actual != ids and not (bounded and actual == full):
        raise ValueError(f'{path}: reader IDs/order do not match the requested rows')
    signature = release_signature(release, role)
    if signature is None:
        raise ValueError(f'{role}: missing or mismatched release fragment')
    expected = dict(release=release, part=part, rows=len(actual),
                    recipe_sha256=recipe_hash(role), code_sha256=reader_code(role.split('_')[0]),
                    release_signature=signature, images_sha256=data.images_sha256(actual),
                    **expected_weights(release, role, fold))
    if role == 'kraken_medium':
        expected['language_model'] = language_model(part, fold)
    bad = [k for k, v in expected.items() if meta.get(k) != v]
    if bad:
        raise ValueError(f'{path}: stale or mismatched {", ".join(bad)}; rerun its reader step')
