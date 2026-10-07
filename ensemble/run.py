"""Step 20: combine the predictions of the 8 models (5 folds each) into the submission (and the held-out ensemble).

A complete inference run also copies its submission to outputs/submission/final_submission.csv.

    python -m ensemble.run --release bundle-001 --rows all
    python -m ensemble.run --replay-reference --rows all   # saved reference predictions, CPU only

Workers see reader predictions and fixed weights only; reference texts are never read here.
``ensemble/stamp.json`` records the configuration and every reader file combined, with their SHA-256;
step 21 refuses to check outputs whose inputs changed afterwards.
"""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
import sys

import yaml

from common import data, paths
from common.cli import parts, step_parser
from common.io import csv_text, read_json, sha256, write_csv, write_json, write_jsonl, atomic_write_text
from common.progress import StepLog
from ensemble import submission
from ensemble.combine import combine
from ensemble.rewrite import rewrite
from ensemble.streams import load_reader, votes

CFG = None
READERS = None


def code_sha256():
    """Identity of the code/configuration that combines and validates reader outputs."""
    names = [f'ensemble/{name}.py' for name in ('run', 'check', 'combine', 'rewrite', 'streams', 'submission')]
    names += [f'common/{name}.py' for name in ('data', 'paths', 'io', 'metrics', 'provenance', 'cli')]
    names += ['configs/pipeline.yaml']
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode() + b'\0' + (paths.ROOT / name).read_bytes() + b'\0')
    return digest.hexdigest()


def load_config():
    cfg = yaml.safe_load((paths.CONFIGS / 'ensemble.yaml').read_text())
    roles = set(cfg['roles'])
    ordered = cfg['order']['per_fold'] + cfg['order']['after_folds']
    if sorted(ordered) != sorted(roles) or len(ordered) != len(set(ordered)):
        raise ValueError('configs/ensemble.yaml: order must list every role exactly once')
    if cfg.get('combine') != 'multi_anchor_char':
        raise ValueError('configs/ensemble.yaml: combine must be multi_anchor_char (the only implemented method)')
    pipeline = yaml.safe_load((paths.CONFIGS / 'pipeline.yaml').read_text())
    if roles != set(pipeline['readers']):
        raise ValueError('configs/ensemble.yaml roles differ from configs/pipeline.yaml readers')
    return cfg


def verify_reference_manifest():
    expected = {}
    for line in (paths.REFERENCE / 'MANIFEST.sha256').read_text().splitlines():
        digest, name = line.split('  ', 1)
        expected[name] = digest
    for name, digest in expected.items():
        if sha256(paths.REFERENCE / name) != digest:
            raise ValueError(f'outputs/reference/{name} does not match MANIFEST.sha256')
    return expected


def verify_sidecar(path, role, fold, bounded=False, release=None, release_files=None, window_files=None, part=None, ids=None):
    """The reader output must match its sidecar. Partial outputs (--ids) never feed the ensemble; smoke
    outputs (--limit) feed only a bounded run, whose result is itself a smoke file, never a submission."""
    side = path.with_suffix('.json')
    if not side.exists():
        raise FileNotFoundError(f'{path} has no sidecar {side.name}; rerun its reader step')
    meta = read_json(side)
    digest = meta.get('csv_sha256') or meta.get('sha256')
    if digest != sha256(path) or meta.get('role') != role or int(meta.get('fold')) != fold:
        raise ValueError(f'{path} does not match its sidecar')
    if meta.get('partial') or (meta.get('smoke') and not bounded):
        raise ValueError(f'{path} is a partial or smoke output; it cannot feed the ensemble'
                         + ('' if meta.get('partial') else ' outside a bounded (--limit) run'))
    if meta.get('development'):
        raise ValueError(f'{path} was decoded with weights outside the release (development); '
                         'it cannot feed the ensemble')
    if release is not None:
        own = f'weights/releases/{release}/{role}/f{fold}'
        weights = meta.get('weights')
        hashes = {meta.get(k) for k in ('weights_sha256', 'adapter_sha256')} - {None}
        if meta.get('weights_release', release) != release or (weights and weights != own
                                                                and not weights.startswith(own + '/')):
            raise ValueError(f'{path} was decoded with other weights than {own}; it cannot feed the ensemble')
        if not weights and not hashes:
            raise ValueError(f'{path}: its sidecar does not name the weights it was decoded with')
        if hashes and release_files is not None and not hashes <= release_files.get((role, fold), set()):
            raise ValueError(f'{path} was decoded with other weights than {own}; it cannot feed the ensemble')
    if window_files is not None and role.endswith('_nine'):
        inputs = meta.get('inputs') if isinstance(meta.get('inputs'), dict) else {}
        named_sources = {meta.get('views_sha256'), inputs.get('sha256'), inputs.get('jsonl_sha256')} - {None}
        if mentions_override(meta) or inputs.get('kind', 'views') not in ('views', 'cuts') or not named_sources \
                or not named_sources <= window_files:
            raise ValueError(f'{path}: its nine-view windows were not built from this run\'s step-02 cut file; '
                             'rerun its reader step')
    if part is not None:
        from common.provenance import verify_reader
        verify_reader(path, meta, release, role, fold, part, ids, bounded)
    return meta


def mentions_override(value):
    """True when any key of a sidecar declares an override of the reader's inputs."""
    if isinstance(value, dict):
        return any(('override' in str(k).lower() and v) or mentions_override(v) for k, v in value.items())
    if isinstance(value, list):
        return any(mentions_override(v) for v in value)
    return False


def manifest_files(release, bounded=False):
    """{(role, fold): SHA-256 of every file the release manifest lists for that reader}."""
    path = paths.ARTIFACTS / 'manifests' / f'{release}.json'
    if not path.exists():
        raise FileNotFoundError(f'{os.path.relpath(path, paths.ROOT)} is missing: the reader outputs cannot be '
                                'tied to the release')
    manifest = read_json(path)
    from download_weights import fragment_problems
    problems = fragment_problems(manifest)
    if problems:
        raise ValueError(f'release fragments do not match the manifest: {problems}')
    if manifest.get('smoke') and not bounded:
        raise ValueError('a smoke release cannot feed a complete submission')
    if manifest.get('partial'):
        raise ValueError('a partial release cannot feed the ensemble')
    out = {}
    for f in manifest['files']:
        if 'role' in f and 'fold' in f:
            out.setdefault((f['role'], f['fold']), set()).add(f['sha256'])
    return out


def run_window_files(release, part, bounded):
    """SHA-256 of the run's step-02 cut file (made by the release's cut models) and of the step-03 views built
    from it: the only window sources a nine-view output may name."""
    from preprocessing import views
    source, records = views.read_cut_records(release, part)
    from preprocessing import cuts
    from models.segmenter import predict as segmenter
    stamp = read_json(cuts.cuts_dir(release) / f'{part}.json')
    if (stamp.get('images_sha256') != data.images_sha256([r['ID'] for r in records])
            or stamp.get('code_sha256') != segmenter.code_sha256()
            or stamp.get('recipe_sha256') != segmenter.load_recipe()[1]):
        raise ValueError(f'cuts/{part}: images, code or recipe changed; rerun step 02')
    out = {source['jsonl_sha256']}
    views_file = views.views_dir(release) / f'{part}.jsonl'
    if views_file.exists():
        views.load_views(release, part, allow_smoke=bounded)
        out.add(sha256(views_file))
    return out


def init_worker(cfg, readers):
    global CFG, READERS
    CFG, READERS = cfg, readers


def one(task):
    row_id, part, voting_folds = task
    texts, weights, groups = votes(row_id, voting_folds, READERS, CFG)
    base = combine(texts, weights)
    r = CFG['rewrite']
    final = rewrite(base, texts, weights, groups, penalty=r['penalty'], min_groups=r['min_groups'],
                    risk=r['risk'], steps=r['steps'], max_word_edits=r['max_word_edits'],
                    min_support=r['min_support'], group_floor=r['group_floor'])
    return row_id, part, base, final


def main():
    p = step_parser(__doc__)
    p.add_argument('--replay-reference', action='store_true',
                   help='combine the saved reference predictions instead of this release\'s predictions')
    p.set_defaults(release=None)
    for action in p._actions:
        if action.dest == 'release':
            action.required = False
    args = p.parse_args()
    if args.ids:
        p.error('--ids is not supported by step 20: the combination reads every row of each part')
    if args.replay_reference:
        release, source = 'replay-reference', paths.REFERENCE / 'predictions'
    else:
        if not args.release:
            p.error('--release is required unless --replay-reference is given')
        release, source = args.release, paths.run_dir(args.release) / 'predictions'
    out = paths.run_dir(release)
    want = parts(args.rows)
    if 'test' in want and args.folds != data.FOLDS:
        p.error('test rows need all five folds (--folds 0-4)')
    if os.environ.get('CUDA_VISIBLE_DEVICES', '') != '':
        print('note: the ensemble is CPU-only; CUDA devices are ignored', flush=True)

    cfg = load_config()
    stamp_path = out / 'ensemble' / 'stamp.json'
    stamp_path.unlink(missing_ok=True)   # outputs of an earlier run must not pass as this run's
    with StepLog(release, '20_ensemble', packages=('numpy', 'rapidfuzz', 'PyYAML'),
                 extra=dict(source=os.path.relpath(source, paths.ROOT), rows=args.rows)) as log:
        reference_no_answer = {}
        inputs = {}
        if args.replay_reference:
            verify_reference_manifest()
            reference_no_answer = read_json(paths.REFERENCE / 'predictions' / 'no_answer.json')
            for name in ('MANIFEST.sha256', 'predictions/no_answer.json'):
                file = paths.REFERENCE / name
                inputs[os.path.relpath(file, paths.ROOT)] = sha256(file)
        test_ids = data.test_ids()
        tasks = []
        if 'test' in want:
            ids = test_ids[:args.limit] if args.limit else test_ids
            tasks += [(k, 'test', data.FOLDS) for k in ids]
        if 'oof' in want:
            for f in args.folds:
                ids = data.fold_ids(f)
                tasks += [(k, 'oof', (f,)) for k in (ids[:args.limit] if args.limit else ids)]

        log.begin('load', len(cfg['roles']) * len(data.FOLDS) * len(want))
        if not args.replay_reference:
            files = manifest_files(release, bounded=bool(args.limit))
            windows = {part: run_window_files(release, part, bool(args.limit)) for part in want}
        readers = {}
        for role, spec in cfg['roles'].items():
            for f in data.FOLDS:
                for part in want:
                    if part == 'oof' and f not in args.folds:
                        continue
                    suffix = '.jsonl' if 'nbest' in spec else '.csv'
                    if args.replay_reference:
                        path = paths.reference_predictions_file(role, part, f, suffix)
                        no_answer = reference_no_answer.get(f'{part}/{role}/f{f}', [])
                    else:
                        path = paths.predictions_file(release, role, part, f, suffix)
                        no_answer = verify_sidecar(path, role, f, bounded=bool(args.limit), release=release,
                                                   release_files=files,
                                                   window_files=windows[part], part=part,
                                                   ids=(test_ids if part == 'test' else data.fold_ids(f))[:args.limit or None]).get('no_answer', [])
                    inputs[os.path.relpath(path, paths.ROOT)] = sha256(path)
                    if not args.replay_reference:   # its no-answer list is part of what was combined
                        side = path.with_suffix('.json')
                        inputs[os.path.relpath(side, paths.ROOT)] = sha256(side)
                    m = load_reader(path, 'nbest' in spec, no_answer)
                    readers.setdefault((role, f), {}).update(m)
                    log.advance()

        log.begin('combine', len(tasks))
        results = {}
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                                 initargs=(cfg, readers)) as pool:
            for row_id, part, base, final in pool.map(one, tasks, chunksize=8):
                results[(row_id, part)] = (base, final)
                log.advance()

        trace = out / 'ensemble'
        written = {}
        final_copy = None
        for part in want:
            rows = [dict(ID=k, consensus=results[(k, pt)][0], final=results[(k, pt)][1])
                    for k, pt, _ in tasks if pt == part]
            write_jsonl(trace / f'{part}.jsonl', rows)
            written[f'ensemble/{part}.jsonl'] = sha256(trace / f'{part}.jsonl')
        smoke = bool(args.limit)
        if 'test' in want:
            final = {k: results[(k, 'test')][1] for k, pt, _ in tasks if pt == 'test'}
            if smoke:
                # A bounded smoke artifact is never a submission.
                rows = [(k, final[k]) for k in test_ids if k in final]
                atomic_write_text(out / 'smoke' / 'NOT_A_SUBMISSION.csv', csv_text(('ID', 'Target'), rows, crlf=True))
                written['smoke/NOT_A_SUBMISSION.csv'] = sha256(out / 'smoke' / 'NOT_A_SUBMISSION.csv')
            else:
                target = out / 'submission.csv'
                submission.write(target, test_ids, final)
                log.output(target, sha256(target))
                written['submission.csv'] = sha256(target)
                if not args.replay_reference:   # the replay is a test of saved predictions, not an answer
                    submission.write(submission.FINAL, test_ids, final)
                    log.output(submission.FINAL, sha256(submission.FINAL))
                    final_copy = dict(path=os.path.relpath(submission.FINAL, paths.ROOT),
                                      sha256=sha256(submission.FINAL))
        if 'oof' in want:
            held = {k: results[(k, 'oof')][1] for k, pt, _ in tasks if pt == 'oof'}
            name = 'smoke/oof_ensemble.csv' if smoke or args.folds != data.FOLDS else 'oof_ensemble.csv'
            target = out / name
            write_csv(target, ('ID', 'Target'), [(k, held[k]) for k in sorted(held)])
            log.output(target, sha256(target))
            written[name] = sha256(target)
        write_json(stamp_path, dict(release=release, replay_reference=args.replay_reference, rows=args.rows,
                                    folds=list(args.folds), limit=args.limit,
                                    code_sha256=code_sha256(),
                                    config_sha256=sha256(paths.CONFIGS / 'ensemble.yaml'),
                                    inputs=inputs, outputs=written, final_submission=final_copy))
        log.metric(rows_combined=len(tasks), smoke=smoke)
    print(f'ensemble done: {len(tasks)} rows -> {os.path.relpath(out, paths.ROOT)}', flush=True)


if __name__ == '__main__':
    sys.exit(main())
